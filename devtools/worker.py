"""Run selected source code against isolated memory; only the bootstrap owns VM leases."""

import argparse
import dataclasses
import json
import os
import time
import uuid
from datetime import timedelta
from functools import partial
from pathlib import Path
from types import SimpleNamespace

from devtools.cache import (
    CachedConnection,
    CachedModels,
    CacheMiss,
    RequestCache,
    Usage,
)
from devtools.files import fingerprint, locked, private_dir, read_json, save_json
from devtools.inputs import (
    inference_questions,
    reference_time,
    timestamp,
    validate_history,
    validate_questions,
)
from recall.config import RecallConfig
from shared.llm import DEFAULT_MODEL


def serial(value):
    if dataclasses.is_dataclass(value):
        return serial(dataclasses.asdict(value))
    if isinstance(value, dict):
        return {k: serial(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [serial(v) for v in value]
    if hasattr(value, "isoformat"):
        return value.isoformat()
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return str(value)


RETRIEVAL_QUERY_CHARS = 300


def answer_query(question):
    """What the answer prompt asks: the question, then its answer instructions, then any tool
    schemas and the tool-call output rule, each part after one blank line."""
    prompt = question["question"]
    if question.get("instructions"):
        prompt += "\n\n" + question["instructions"].strip()
    if question.get("tools"):
        prompt += "\n\nAvailable tool schemas:\n" + json.dumps(
            question["tools"], ensure_ascii=False
        )
        prompt += (
            "\nReturn only one JSON object with keys name and arguments describing the tool call. "
            "Do not execute the tool. Fill arguments from stored history and the schemas."
        )
    return prompt


def retrieval_query(question):
    """What Recall searches with: the question, plus a short hint naming each tool.

    The answer prompt gets the full tool schemas, output rules and answer instructions; in a
    search they would outweigh the question itself. Returns None when the prompt is the
    question alone.
    """
    if not question.get("tools"):
        return question["question"] if question.get("instructions") else None
    hints = "; ".join(f"{t['name']}: {t.get('description', '')}" for t in question["tools"])
    return (question["question"] + "\nTools: " + hints)[:RETRIEVAL_QUERY_CHARS]


def preparation_source(source):
    """Conservative invalidation; Recall-only files do not invalidate prepared memory."""
    paths = [
        p
        for folder in ("retain", "reflect", "shared", "sql", "devtools", "bench")
        for p in (source / folder).glob("**/*")
        if p.is_file() and p.suffix in {".py", ".sql"}
    ]
    paths += [source / "tiered_memory.py", source / "valkey_buffer.py"]
    import hashlib

    return {
        p.relative_to(source).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(paths)
    }


_THINKING_LEVELS = frozenset({"minimal", "low", "medium", "high"})


def validate_retain_options(options):
    """A run's Retain overrides (dev.py run flags); unknown keys or values fail the job."""
    if not isinstance(options, dict):
        raise ValueError("retain options must be an object")
    known = {"extract_thinking", "observation_thinking", "max_request_chars", "observations"}
    if set(options) - known:
        raise ValueError(f"Unknown retain options: {sorted(set(options) - known)}")
    for key in ("extract_thinking", "observation_thinking"):
        if key in options and options[key] not in _THINKING_LEVELS:
            raise ValueError(f"{key} must be one of {sorted(_THINKING_LEVELS)}")
    chars = options.get("max_request_chars", 1)
    if isinstance(chars, bool) or not isinstance(chars, int) or chars <= 0:
        raise ValueError("max_request_chars must be a positive integer")
    if options.get("observations", False) is not False:
        raise ValueError("observations can only be turned off")
    return dict(options)


def apply_retain_options(retainer, options):
    if "extract_thinking" in options:
        retainer.extractor.thinking_level = options["extract_thinking"]
    if "max_request_chars" in options:
        retainer.extractor.max_request_chars = options["max_request_chars"]
    if "observation_thinking" in options and retainer.observation_builder:
        retainer.observation_builder.thinking_level = options["observation_thinking"]
    if options.get("observations") is False:
        retainer.observation_builder = None  # consolidate() is then a no-op


def ingest(system, history, logical, clock, usage, output):
    from bench.mem2act import HistoryVisibility, exchanges
    from retain import Scope

    # A fixture is one user's cross-session history, exactly as in the Mem2Act harness.
    # Session-only extraction must not make earlier sessions invisible to the question.
    extractor = system.retainer.extractor
    system.retainer.extractor = HistoryVisibility(extractor)
    # A two-person history says so explicitly; names alone never make the assistant a person.
    system.retainer.config = dataclasses.replace(
        system.retainer.config, assistant_is_human=history.get("assistant_is_human", False)
    )
    mapping = []
    ordinal = 0
    total = sum(len(s["messages"]) for s in history["sessions"])
    # Loaded sessions are retained together (record_sessions): extraction requests may cover
    # several sessions. Sessions are grouped while they agree on whether dates are known.
    groups = []
    for session in history["sessions"]:
        scope = Scope(logical, logical, f"{logical}:{session['id']}")
        rounds = []
        known = all(m.get("timestamp") for m in session["messages"])
        for index, (user, events, indices) in enumerate(exchanges(session["messages"])):
            selected = [session["messages"][i] for i in indices]
            at = (
                timestamp(selected[0]["timestamp"])
                if known
                else clock - timedelta(seconds=total - ordinal)
            )
            # An optional "name" on a user message names that person. Assistant event names
            # travel inside the serialized events and count only with "assistant_is_human".
            first = session["messages"][indices[0]] if indices else {}
            name = first.get("name") if first.get("role") == "user" else None
            rounds.append(
                (user, events, at, name if isinstance(name, str) and name.strip() else None)
            )
            mapping.append({"session": session["id"], "round": index, "messages": indices})
            ordinal += 1
        entry = (session, scope, rounds)
        if groups and groups[-1][0] == known:
            groups[-1][1].append(entry)
        else:
            groups.append((known, [entry]))
    for known, entries in groups:
        extractor.source_dates_known = known
        usage.context = {"stage": "retain", "sessions": [e[0]["id"] for e in entries]}
        receipts = system.record_sessions(
            [(scope, rounds, f"{logical}:{session['id']}") for session, scope, rounds in entries]
        )
        for (session, scope, _), receipt in zip(entries, receipts, strict=True):
            save_json(output / "retention" / f"{session['id']}.json", serial(receipt))
            usage.context = {"stage": "reflect", "session": session["id"]}
            save_json(
                output / f"reflect-{session['id']}.json", serial(system.finish_session(scope))
            )
    save_json(output / "message-mapping.json", mapping)


class CloudBackend:
    def __init__(self, config, cache, models, source, clock, run_id, *, local=False):
        from google.auth import compute_engine

        from db_clients import get_db_connection, get_valkey_client
        from devtools.state import PrefixedValkey

        self.connect = (
            get_db_connection
            if local
            else partial(get_db_connection, credentials=compute_engine.Credentials())
        )
        self.recall_config = RecallConfig.from_env() if local else RecallConfig()
        provider = os.getenv("LLM_PROVIDER", "gemini").strip().lower() or "gemini"
        if local and provider != "gemini":
            # The request cache and metering understand Gemini calls only.
            raise ValueError("The dev runner supports LLM_PROVIDER=gemini only")
        self.valkey = PrefixedValkey(get_valkey_client(), run_id)
        self.valkey.client.ping()
        self.cache, self.models, self.source, self.clock = cache, models, source, clock
        self.model = config.get("model", DEFAULT_MODEL)
        self.retain = config.get("retain", {})

    def schema(self):
        from devtools.state import RunSchema

        return RunSchema(self.connect, uuid.uuid4().hex, self.source)

    def system(self, schema):
        from tiered_memory import build_memory_system

        client = SimpleNamespace(models=self.models)
        system = build_memory_system(
            lambda: CachedConnection(schema.connection(), self.cache),
            self.valkey,
            client,
            client,
            model=self.model,
            recall_config=self.recall_config,
        )
        for component in (system.retainer, system.reflector, system.recaller):
            component.clock = lambda: self.clock
        apply_retain_options(system.retainer, self.retain)
        return system

    def close(self):
        self.valkey.close()


def run_job(
    job, source, cache_folder, output, generation, embedding, *, backend_factory=CloudBackend
):
    """Usage receipts persist on failures and replay misses. Fresh schemas start each question."""
    source, output = Path(source), private_dir(output)
    history = validate_history(job["history"])
    questions = validate_questions({"questions": job["questions"]})
    if questions != inference_questions(questions):
        raise ValueError("Scoring labels must not be sent to the worker")
    save_json(output / "job.json", job)
    usage = Usage(output)
    retain = validate_retain_options(job.get("retain", {}))
    config = {**job["config"], "model": job.get("model", DEFAULT_MODEL), "retain": retain}
    cache = RequestCache(
        Path(cache_folder) / "requests",
        usage,
        mode=job["mode"],
        provider={
            "project": config["project"],
            "generation_location": config["generation_location"],
            "embedding_location": config["region"],
        },
        epoch=job.get("cache_epoch", "1"),
    )
    models = CachedModels(generation, embedding, cache, max_output_tokens=job["max_output_tokens"])
    clock = reference_time(history) + timedelta(
        seconds=sum(len(s["messages"]) for s in history["sessions"]) + 1
    )
    logical = "fixture:" + fingerprint(history)[:32]
    backend = None
    status = {
        "status": "running",
        "started_at": time.time(),
        "logical_clock": clock.isoformat(),
        "source_dates": "Only supplied source timestamps are treated as known.",
        "answers": [],
    }
    save_json(output / "status.json", status)
    try:
        backend = backend_factory(config, cache, models, source, clock, job["run_id"])
        prep_key = fingerprint(
            {
                "source": preparation_source(source),
                "history": history,
                "provider": cache.provider,
                "epoch": cache.epoch,
                "max_output_tokens": job["max_output_tokens"],
                "format": 3,
                # Empty for production settings, so earlier prepared memory stays valid.
                **({"retain": retain} if retain else {}),
            }
        )
        prepared = Path(cache_folder) / "prepared" / f"{prep_key}.json"
        started = time.perf_counter()
        with locked(prepared.with_suffix(".lock")):
            if job["mode"] != "fresh" and prepared.exists():
                entry = read_json(prepared)
                if entry["hash"] != fingerprint(entry["snapshot"]):
                    raise ValueError("Prepared memory cache failed integrity validation")
                snapshot = entry["snapshot"]
                # Entries written before the tally existed report null (unknown), not zero.
                status["blocked_fact_requests"] = entry.get("blocked_fact_requests")
                status["prepared_cache_hit"] = True
            else:
                schema = backend.schema()
                system = None
                try:
                    schema.create()
                    system = backend.system(schema)
                    ingest(system, history, logical, clock, usage, output)
                    snapshot = schema.snapshot()
                    blocked = dict(getattr(system.retainer.extractor, "blocked", {}))
                    if not prepared.exists():
                        save_json(
                            prepared,
                            {
                                "hash": fingerprint(snapshot),
                                "snapshot": snapshot,
                                "blocked_fact_requests": blocked,
                            },
                        )
                    status["blocked_fact_requests"] = blocked
                    status["prepared_cache_hit"] = False
                finally:
                    try:
                        if system:
                            system.close()
                        if schema.created:
                            save_json(output / "prepared-state.json", schema.snapshot())
                    finally:
                        schema.close()
        status["preparation_seconds"] = time.perf_counter() - started
        status["prepared_key"] = prep_key
        save_json(output / "prepared-state.json", snapshot)
        from retain import Scope

        for question in questions:
            usage.context = {"stage": "question", "question_id": question["id"]}
            schema = backend.schema()
            system = None
            try:
                schema.create()
                schema.restore(snapshot)  # Includes tiers, access counts and Reflect state.
                system = backend.system(schema)
                answer = system.answer(
                    Scope(logical, logical, logical + ":query:" + question["id"]),
                    answer_query(question),
                    record=False,
                    query_time=clock,
                    retrieval_query=retrieval_query(question),
                )
                result = {
                    "id": question["id"],
                    "answer": answer.text,
                    "answer_seconds": answer.answer_seconds,
                    "context": answer.context.to_dict(),
                    "prompt": answer.prompt,
                }
                save_json(output / "answers" / f"{question['id']}.json", result)
                status["answers"].append(question["id"])
                save_json(output / "status.json", status)
            finally:
                try:
                    if system:
                        system.close()
                finally:
                    schema.close()
        status["status"] = "completed"
    except CacheMiss as error:
        status.update(status="cache_miss", error=str(error))
    except BaseException as error:
        # Error class only: SDK exception strings can contain credentials/request headers.
        import traceback

        status.update(
            status="failed",
            error_type=type(error).__name__,
            error_frames=[
                {"file": Path(frame.filename).name, "line": frame.lineno, "function": frame.name}
                for frame in traceback.extract_tb(error.__traceback__)
            ],
        )
    finally:
        if backend:
            try:
                backend.close()
            except Exception as error:
                status.update(status="failed", cleanup_error_type=type(error).__name__)
        status.update(finished_at=time.time())
        save_json(output / "status.json", status)
        usage.write()
    return status


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--job", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--vm-config", type=Path, default=Path("/etc/tiered-dev/config.json"))
    parser.add_argument("--local", action="store_true", help="Use local services and host ADC")
    args = parser.parse_args(argv)
    job = read_json(args.job)
    from google import genai
    from google.auth import compute_engine

    # Connection settings come from the local shell or trusted VM config, never job input.
    if args.local:
        project = os.getenv("PROJECT_ID")
        if not project:
            parser.error("--local requires PROJECT_ID")
        job["config"] = {
            "project": project,
            "region": os.getenv("REGION", "us-east1"),
            "generation_location": os.getenv("GENAI_LOCATION", "global"),
        }
        credentials = None
        backend_factory = partial(CloudBackend, local=True)
    else:
        vm = read_json(args.vm_config)
        if job["config"]["project"] != vm["project"]:
            parser.error("Job project differs from this VM's configured development project")
        job["config"] = {k: vm[k] for k in ("project", "region", "generation_location")}
        for key in ("DB_HOST", "DB_PORT", "DB_NAME", "DB_USER", "VALKEY_HOST", "VALKEY_PORT"):
            os.environ[key] = str(vm[key])
        credentials = compute_engine.Credentials()
        backend_factory = CloudBackend
    config = job["config"]
    # One SDK attempt per recorded call; adapter retries get separate usage receipts.
    options = {"timeout": 90000, "retry_options": {"attempts": 1}}
    generation = genai.Client(
        vertexai=True,
        project=config["project"],
        location=config["generation_location"],
        credentials=credentials,
        http_options=options,
    )
    embedding = genai.Client(
        vertexai=True,
        project=config["project"],
        location=config["region"],
        credentials=credentials,
        http_options=options,
    )
    try:
        result = run_job(
            job,
            Path.cwd(),
            args.cache,
            args.output,
            generation,
            embedding,
            backend_factory=backend_factory,
        )
        print(json.dumps(result), flush=True)
        return 0 if result["status"] == "completed" else 2
    finally:
        generation.close()
        embedding.close()


if __name__ == "__main__":
    raise SystemExit(main())
