"""Developer runner: cache, CLI, changed preparation, and optional real SQL integration."""

import base64
import hashlib
import io
import json
import os
import pickle
import tarfile
import uuid
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import psycopg2
import pytest
from google.genai import types
from test_offline import MemoryValkey

from devtools import bootstrap, files, worker
from devtools.bootstrap import extract_bundle
from devtools.cache import (
    CachedConnection,
    CachedModels,
    CacheMiss,
    RequestCache,
    Usage,
)
from devtools.cli import collect_archive
from devtools.files import read_json, save_json
from devtools.state import PrefixedValkey, RunSchema
from devtools.worker import apply_retain_options, run_job, validate_retain_options
from recall import InMemoryRecallStore, Recaller
from reflect import Reflector
from reflect.consolidation import LLMConflictJudge
from reflect.macros import LLMMacroWriter
from reflect.store import InMemoryReflectStore
from retain import RetainConfig
from retain.embeddings import GeminiEmbedder
from retain.entities import FuzzyEntityResolver
from retain.extraction import GeminiFactExtractor
from retain.linking import GeminiSupersedeClassifier, StoreLinker
from retain.observations import GeminiObservationBuilder
from retain.pipeline import Retainer
from retain.store import InMemoryRetainStore
from shared.llm import GeminiGenerator, GeminiStructuredGenerator
from tests.extraction_requests import sent_chunks
from tiered_memory import TieredMemory, build_memory_system
from valkey_buffer import SessionBuffer

SOURCE = Path(__file__).resolve().parents[1]
DSN = os.environ.get("DEV_TEST_DSN")


def test_worker_local_uses_environment_and_adc(tmp_path, monkeypatch):
    from google import genai

    job_file = tmp_path / "local-job.json"
    save_json(job_file, {"config": {"project": "ignored-job-project"}})
    monkeypatch.setenv("PROJECT_ID", "local-vertex-project")
    monkeypatch.setenv("REGION", "us-east1")
    monkeypatch.setenv("GENAI_LOCATION", "global")
    client = Mock()
    run = Mock(return_value={"status": "completed"})
    monkeypatch.setattr(genai, "Client", client)
    monkeypatch.setattr(worker, "run_job", run)

    assert (
        worker.main(
            [
                "--local",
                "--job",
                str(job_file),
                "--cache",
                str(tmp_path / "cache"),
                "--output",
                str(tmp_path / "output"),
            ]
        )
        == 0
    )

    assert run.call_args.args[0]["config"]["project"] == "local-vertex-project"
    factory = run.call_args.kwargs["backend_factory"]
    assert factory.func is worker.CloudBackend and factory.keywords == {"local": True}
    assert [call.kwargs["location"] for call in client.call_args_list] == ["global", "us-east1"]
    assert all(call.kwargs["credentials"] is None for call in client.call_args_list)


def test_replay_uses_the_legacy_gemini_observation_correction_after_max_tokens(tmp_path):
    correction = (
        "The previous response failed validation: Gemini returned malformed observation JSON. "
        "Return a corrected response; do not drop any input IDs for a nonempty summary.\n"
    )
    upstream = Mock()
    call = upstream.models.generate_content
    call.side_effect = [
        types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    finish_reason="MAX_TOKENS",
                    content=types.Content(parts=[types.Part(text='{"summary":')]),
                )
            ]
        ),
        types.GenerateContentResponse(
            candidates=[
                types.Candidate(
                    finish_reason="STOP",
                    content=types.Content(parts=[types.Part(text='{"summary":"","fact_ids":[]}')]),
                )
            ]
        ),
    ]
    cache = RequestCache(tmp_path / "cache", Usage(tmp_path / "receipts"))
    client = SimpleNamespace(models=CachedModels(upstream, None, cache))
    builder = GeminiObservationBuilder(client, Mock(), Mock())
    assert builder._summarize([]) is None
    first, second = [request.kwargs["contents"] for request in call.call_args_list]
    assert second == correction + first

    cache.mode = "replay"
    assert builder._summarize([]) is None
    assert call.call_count == 2
    assert len(cache.usage.hits) == 2


class FixtureModels:
    def __init__(self):
        self.requests = []

    def generate_content(self, **request):
        self.requests.append(request)
        prompt = request["contents"]
        schema = request.get("config", {}).get("response_json_schema", {})
        if prompt.startswith("Extract memories"):
            chunks = sent_chunks(prompt)
            chunk = chunks[0]
            rows = []
            for text in (
                "The club picked Inception.",
                "Inception's movie ID is tt1375666.",
                "The club will watch Inception on Saturday.",
            ):
                rows.append(
                    {
                        "chunk": chunk["chunk"],
                        "text": text,
                        "evidence": chunk["text"],
                        "fact_type": "world",
                        "category": "attribute",
                        "claim_type": "asserted",
                        "visibility": "session",
                        "occurred_at": None,
                        "valid_from": None,
                        "when": None,
                        "entities": [{"name": "Inception", "type": "other", "role": "subject"}],
                        "updates": False,
                        "caused_by": [],
                    }
                )
            text = json.dumps(rows)
        elif "judgments" in schema.get("properties", {}):
            text = '{"judgments": []}'
        elif "title" in schema.get("properties", {}):
            text = '{"title": "Film club", "summary": "The club picked Inception, movie tt1375666, for Saturday."}'
        elif "fact_ids" in schema.get("properties", {}):
            text = '{"summary": "", "fact_ids": []}'
        elif prompt.startswith("You prepare questions"):
            text = '{"sub_queries": [], "time_window": null}'
        elif "one JSON object with keys name and arguments" in prompt:
            text = '{"name": "Get Movie Reviews", "arguments": {"movie_id": 1375666}}'
        else:
            text = "Inception"
        return types.GenerateContentResponse(
            candidates=[types.Candidate(content=types.Content(parts=[types.Part(text=text)]))],
            usage_metadata=types.GenerateContentResponseUsageMetadata(
                prompt_token_count=80, candidates_token_count=20, thoughts_token_count=10
            ),
            model_version="fixture-not-a-live-model",
        )

    def embed_content(self, **request):
        self.requests.append(request)
        contents = request["contents"]
        if isinstance(contents, str):
            contents = [contents]
        return types.EmbedContentResponse(
            embeddings=[types.ContentEmbedding(values=[0.1] * 768) for _ in contents]
        )


RETAIN_ATTRS = (
    "documents",
    "retained",
    "facts",
    "entities",
    "fact_entities",
    "entity_relations",
    "links",
    "observations",
)


class MemorySchema:
    def __init__(self):
        self.created = False
        self.retain = InMemoryRetainStore()
        self.reflect = InMemoryReflectStore(self.retain)

    def create(self):
        self.created = True

    def snapshot(self):
        # Test double only: production snapshots are typed PostgreSQL JSON rows, never pickle.
        value = (
            [getattr(self.retain, k) for k in RETAIN_ATTRS],
            self.reflect.states,
            self.reflect.macros,
            self.reflect.reviews,
        )
        return {"fixture": base64.b64encode(pickle.dumps(value)).decode()}

    def restore(self, snapshot):
        values, states, macros, reviews = pickle.loads(base64.b64decode(snapshot["fixture"]))
        for key, value in zip(RETAIN_ATTRS, values):
            setattr(self.retain, key, value)
        self.reflect.states, self.reflect.macros, self.reflect.reviews = states, macros, reviews

    def close(self):
        self.created = False


class MemoryBackend:
    def __init__(self, config, cache, models, source, clock, run_id):
        self.cache, self.models, self.clock = cache, models, clock
        self.retain = config.get("retain", {})
        self.schemas = []
        storage = MemoryValkey()
        storage.close = lambda: None
        self.valkey = PrefixedValkey(storage, run_id)

    def schema(self):
        schema = MemorySchema()
        self.schemas.append(schema)
        return schema

    def system(self, schema):
        client = SimpleNamespace(models=self.models)
        embedder = GeminiEmbedder(client)
        structured = GeminiStructuredGenerator(client)
        generate = GeminiGenerator(client)
        retainer = Retainer(
            store=schema.retain,
            extractor=GeminiFactExtractor(client),
            entity_resolver=FuzzyEntityResolver(schema.retain),
            embedder=embedder,
            linker=StoreLinker(schema.retain),
            classifier=GeminiSupersedeClassifier(client, schema.retain),
            observation_builder=GeminiObservationBuilder(client, schema.retain, embedder),
            config=RetainConfig(maintenance_every=0),
            clock=lambda: self.clock,
        )
        apply_retain_options(retainer, self.retain)
        reflector = Reflector(
            store=schema.reflect,
            embedder=embedder,
            judge=LLMConflictJudge(structured),
            macro_writer=LLMMacroWriter(structured),
            clock=lambda: self.clock,
        )

        def ranking(query, texts):
            result = self.cache.call(
                "ranking",
                {"query": query, "documents": list(texts)},
                lambda key: {"scores": [0.8] * len(texts)},
            )
            return result["scores"]

        recaller = Recaller(
            store=InMemoryRecallStore(schema.retain, schema.reflect),
            reflect_store=schema.reflect,
            embedder=embedder,
            generate=generate,
            reranker=ranking,
            clock=lambda: self.clock,
            strict=True,
        )
        return TieredMemory(
            retainer=retainer,
            reflector=reflector,
            recaller=recaller,
            buffer=SessionBuffer(self.valkey, generate, strict=True),
            generate=generate,
        )

    def close(self):
        self.valkey.close()
        assert not self.valkey.client.values
        assert not any(s.created for s in self.schemas)


def model(tmp_path, mode="cached", run="run"):
    usage = Usage(tmp_path / run)
    cache = RequestCache(tmp_path / "cache", usage, mode=mode)
    provider = Mock()
    provider.models.generate_content.return_value = types.GenerateContentResponse(
        candidates=[types.Candidate(content=types.Content(parts=[types.Part(text="hello")]))],
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=12, candidates_token_count=4, thoughts_token_count=7
        ),
    )
    provider.models.embed_content.return_value = types.EmbedContentResponse(
        embeddings=[types.ContentEmbedding(values=[0.1] * 768)]
    )
    return CachedModels(provider, provider, cache), usage, provider


def test_history_flag_makes_the_assistant_a_person_only_when_set(tmp_path):
    from datetime import datetime, timezone

    from devtools.inputs import validate_history
    from devtools.worker import ingest

    class Recording:
        def __init__(self):
            self.retainer = SimpleNamespace(extractor=Mock(), config=RetainConfig())
            self.seen = []

        def record_sessions(self, sessions):
            self.seen.append(self.retainer.config.assistant_is_human)
            return [{} for _ in sessions]

        def finish_session(self, scope):
            return {}

    base = read_json(SOURCE / "fixtures/dev/history.json")
    clock = datetime(2026, 1, 1, tzinfo=timezone.utc)
    for flag in (None, True):
        history = dict(base) if flag is None else {**base, "assistant_is_human": flag}
        system = Recording()
        ingest(system, validate_history(history), "x", clock, SimpleNamespace(), tmp_path)
        assert set(system.seen) == {bool(flag)}
    with pytest.raises(ValueError, match="assistant_is_human"):
        validate_history({**base, "assistant_is_human": "yes"})


def test_provider_cache_replay_preserves_responses_and_reports_usage(tmp_path):
    first, usage, provider = model(tmp_path)
    provider.models.generate_content.return_value.parsed = [{"fact": "array response"}]
    # Cache keys contain model names; the cache imposes no pricing/model allowlist.
    request = dict(model="developer-selected-model", contents="hello")
    response = first.generate_content(**request)
    assert response.text == "hello" and response.parsed == [{"fact": "array response"}]
    first.embed_content(model="developer-selected-embedding", contents=["hello"])
    assert usage.calls[0]["usage_metadata"]["thoughts_token_count"] == 7
    assert all(c["status"] == "completed" and c["seconds"] >= 0 for c in usage.calls)
    replay, recorded, untouched = model(tmp_path, "replay", "second")
    response = replay.generate_content(**request)
    assert response.text == "hello" and response.parsed == [{"fact": "array response"}]
    assert (
        replay.embed_content(model="developer-selected-embedding", contents=["hello"])
        .embeddings[0]
        .values
        == [0.1] * 768
    )
    assert not recorded.calls and len(recorded.hits) == 2
    untouched.models.generate_content.assert_not_called()
    untouched.models.embed_content.assert_not_called()
    assert provider.models.generate_content.call_count == 1
    with pytest.raises(CacheMiss):
        replay.generate_content(**request, config={"temperature": 0.1})


def test_archive_traversal_rejected(tmp_path):
    name = "../escape"
    archive = tmp_path / "source.tar.gz"
    with tarfile.open(archive, "w:gz") as stream:
        member = tarfile.TarInfo(name)
        member.size = 1
        stream.addfile(member, io.BytesIO(b"x"))
    with pytest.raises(ValueError):
        extract_bundle(archive, tmp_path / "destination")
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    with pytest.raises(ValueError):
        collect_archive(archive, digest, tmp_path / "results", "a" * 32)


@pytest.mark.skipif(os.name == "nt", reason="POSIX permissions")
def test_cache_is_shared_only_when_installed_and_requested(tmp_path, monkeypatch):
    team = tmp_path / "team"
    monkeypatch.setattr(bootstrap, "SHARED_CACHE", team)
    monkeypatch.setattr(files, "SHARED_CACHE", team)
    previous = os.umask(0o022)
    try:
        # Older checkouts and VMs without the team folder keep the private per-user cache.
        assert bootstrap.cache_folder(tmp_path, {"shared_cache": True}) == tmp_path / "cache"
        team.mkdir()
        assert bootstrap.cache_folder(tmp_path, {}) == tmp_path / "cache"
        assert bootstrap.cache_folder(tmp_path, {"shared_cache": True}) == team
        assert os.umask(0) == 0

        save_json(team / "requests" / "generation" / "key.json", {})
        with files.locked(team / "prepared" / "key.lock"):
            pass
        save_json(tmp_path / "private" / "run.json", {})
    finally:
        os.umask(previous)
    mode = lambda path: path.stat().st_mode & 0o777  # noqa: E731
    assert mode(team / "requests") == mode(team / "requests" / "generation") == 0o777
    assert mode(team / "requests" / "generation" / "key.json") == 0o666
    assert mode(team / "prepared" / "key.lock") == 0o666
    assert mode(tmp_path / "private") == 0o700
    assert mode(tmp_path / "private" / "run.json") == 0o600


def test_collect_worker_pipeline_and_local_scoring_protocol(tmp_path, capsys):
    from types import SimpleNamespace

    from devtools.cli import run_remote
    from devtools.worker import run_job

    class FakeCloud:
        config = dict(
            project="fixture",
            vm="fixture-vm",
            zone="us-east1-b",
            region="us-east1",
            db_cluster="cluster",
            db_instance="db",
            generation_location="global",
            max_hours=4,
        )

        def status(self):
            return {"vm": "RUNNING", "database": {"state": "READY"}}

        def control(self, action):
            assert action == "touch"

        def gcloud(self, args, **kwargs):
            if args[3].startswith("fixture-vm:"):
                self.upload = Path(args[2])
            else:
                Path(args[3]).write_bytes(self.export.read_bytes())

        def ssh(self, command, **kwargs):
            source = tmp_path / "uploaded"
            extract_bundle(self.upload, source)
            job = read_json(source / "job.json")
            assert "budget" not in job
            assert not any(
                n.endswith(".json") or ".env" in n
                for n in read_json(source / "manifest.json")["files"]
            )
            assert all(
                "expected_answer" not in q and "expected_tool_call" not in q
                for q in job["questions"]
            )
            output = tmp_path / "remote" / job["run_id"]
            client = SimpleNamespace(models=FixtureModels())
            result = run_job(
                job,
                SOURCE,
                tmp_path / "cache",
                output,
                client,
                client,
                backend_factory=MemoryBackend,
            )
            assert result["status"] == "completed", result
            self.export = tmp_path / "remote.tar.gz"
            with tarfile.open(self.export, "w:gz") as stream:
                stream.add(output, arcname=job["run_id"])
            return (
                "DEV_RESULT /home/fixture/.tiered-dev/runs/"
                + job["run_id"]
                + ".tar.gz "
                + hashlib.sha256(self.export.read_bytes()).hexdigest()
            )

    questions = tmp_path / "questions.json"
    save_json(
        questions,
        {
            "questions": [
                {"id": "movie", "question": "Which movie?", "expected_answer": "Inception"}
            ]
        },
    )
    args = SimpleNamespace(
        history=SOURCE / "fixtures/dev/history.json",
        question=None,
        questions=questions,
        question_id="movie",
        name="protocol",
        output=tmp_path / "results",
        mode="cached",
        max_output_tokens=1024,
        model="gemini-4-hydrogen",
        cache_epoch="1",
        assistant_is_human=True,
    )
    assert run_remote(FakeCloud(), args, SOURCE) == 0
    report = read_json(next((tmp_path / "results").glob("*/report.json")))
    # --assistant-is-human travels in the job's history, so it is part of the prepared key.
    assert read_json(next((tmp_path / "results").glob("*/history.json")))["assistant_is_human"]
    assert report["questions"][0]["score"]["correct"]
    console = capsys.readouterr().out
    assert "Reported new tokens:" in console and "Full results:" in console
    assert report["api_usage"]["calls"]
    assert any(
        c.get("usage_metadata", {}).get("thoughts_token_count")
        for c in report["api_usage"]["calls"]
        if c["kind"] == "generate"
    )


def job():
    return {
        "run_id": "a" * 32,
        "mode": "cached",
        "max_output_tokens": 1024,
        "config": {
            "project": "test-project",
            "region": "us-east1",
            "generation_location": "global",
        },
        "history": read_json(SOURCE / "fixtures/dev/history.json"),
        "questions": [{"id": "movie", "question": "Which movie did we pick?"}],
    }


def execute(tmp_path, request, output="run", fixture=None, source=SOURCE):
    fixture = fixture or FixtureModels()
    client = SimpleNamespace(models=fixture)
    result = run_job(
        request,
        source,
        tmp_path / "cache",
        tmp_path / output,
        client,
        client,
        backend_factory=MemoryBackend,
    )
    return result, fixture


def test_changed_retain_source_reexecutes_pipeline_but_reuses_identical_provider_requests(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    for name in ("tiered_memory.py", "valkey_buffer.py"):
        (source / name).write_text("source version 1")
    first, fixture = execute(tmp_path, job(), source=source)
    assert first["status"] == "completed"
    count = len(fixture.requests)
    (source / "tiered_memory.py").write_text("source version 2")
    second, _ = execute(tmp_path, job(), "changed", fixture, source)
    assert second["status"] == "completed", second
    assert not second["prepared_cache_hit"]
    assert not read_json(tmp_path / "changed/usage.json")["calls"]
    assert (tmp_path / "changed/retention/planning.json").exists()
    assert len(fixture.requests) == count


def connect():
    return psycopg2.connect(DSN)


@pytest.fixture
def extensions():
    connection = connect()
    try:
        with connection.cursor() as cur:
            cur.execute(
                "CREATE EXTENSION IF NOT EXISTS vector; CREATE EXTENSION IF NOT EXISTS pg_trgm"
            )
            cur.execute("CREATE SCHEMA IF NOT EXISTS ai")
            cur.execute("""CREATE OR REPLACE FUNCTION ai.rank(model_id text, search_string text, documents text[])
                RETURNS TABLE(index int, score real) LANGUAGE SQL AS
                $$ SELECT (n-1)::int, 0.8::real FROM generate_subscripts(documents,1) AS n $$""")
        connection.commit()
    finally:
        connection.close()


class PostgresBackend:
    def __init__(self, config, cache, models, source, clock, run_id):
        self.cache, self.models, self.source, self.clock = cache, models, source, clock

    def schema(self):
        return RunSchema(connect, uuid.uuid4().hex, self.source)

    def system(self, schema):
        client = SimpleNamespace(models=self.models)
        system = build_memory_system(
            lambda: CachedConnection(schema.connection(), self.cache),
            MemoryValkey(),
            client,
            client,
        )
        for component in (system.retainer, system.reflector, system.recaller):
            component.clock = lambda: self.clock
        return system

    def close(self):
        pass


@pytest.mark.skipif(not DSN, reason="Set DEV_TEST_DSN to a disposable pgvector database")
def test_real_sql_pipeline_preparation_restore_answer_replay(tmp_path, extensions):
    fixture = FixtureModels()
    client = SimpleNamespace(models=fixture)
    job = {
        "run_id": "a" * 32,
        "mode": "cached",
        "max_output_tokens": 1024,
        "config": {
            "project": "test-project",
            "region": "us-east1",
            "generation_location": "global",
        },
        "history": read_json(SOURCE / "fixtures/dev/history.json"),
        "questions": [{"id": "movie", "question": "Which movie did we pick?"}],
    }
    first = run_job(
        job,
        SOURCE,
        tmp_path / "cache",
        tmp_path / "first",
        client,
        client,
        backend_factory=PostgresBackend,
    )
    assert first["status"] == "completed", first
    assert read_json(tmp_path / "first/answers/movie.json")["answer"] == "Inception"
    assert read_json(tmp_path / "first/answers/movie.json")["context"]["recall"]["items"]
    count = len(fixture.requests)
    job["mode"] = "replay"
    second = run_job(
        job,
        SOURCE,
        tmp_path / "cache",
        tmp_path / "second",
        client,
        client,
        backend_factory=PostgresBackend,
    )
    assert second["status"] == "completed", second
    assert not read_json(tmp_path / "second/usage.json")["calls"]
    assert len(fixture.requests) == count


def test_schema_ddl_applies_the_document_embedding_migration_in_one_transaction():
    from devtools.state import schema_ddl

    root = Path(__file__).resolve().parents[1]
    original = (root / "sql" / "004_retain_schema.sql").read_text(encoding="utf8")
    documents = original.split("CREATE TABLE IF NOT EXISTS documents", 1)[1].split(");", 1)[0]
    assert "embedding" not in documents  # 004 is unchanged for databases that already ran it
    ddl = list(schema_ddl(root))
    assert len(ddl) == 3
    assert "ADD COLUMN IF NOT EXISTS embedding VECTOR(768)" in ddl[2]
    assert "documents_embedding_idx" in ddl[2]
    assert not any("CONCURRENTLY" in part for part in ddl)
    assert not any("CREATE EXTENSION" in part for part in ddl)


def _prompts(fixture, prefix):
    return [r for r in fixture.requests if str(r.get("contents", "")).startswith(prefix)]


def test_blocked_fact_requests_are_reported_also_from_the_prepared_cache(tmp_path):
    first, fixture = execute(tmp_path, job())
    assert first["status"] == "completed", first
    assert first["blocked_fact_requests"] == {}
    second, _ = execute(tmp_path, job(), "again", fixture)
    assert second["prepared_cache_hit"]
    assert second["blocked_fact_requests"] == {}


def test_retain_options_change_extraction_and_skip_observations(tmp_path):
    first, fixture = execute(tmp_path, job())
    assert first["status"] == "completed"
    assert _prompts(fixture, "Write a concise observation")
    assert all(
        r["config"]["thinking_config"]["thinking_level"] == "medium"
        for r in _prompts(fixture, "Extract memories")
    )
    options = {"extract_thinking": "minimal", "observations": False, "max_request_chars": 9000}
    second, other = execute(tmp_path, {**job(), "retain": options}, "lean")
    assert second["status"] == "completed", second
    assert not second["prepared_cache_hit"]
    assert not _prompts(other, "Write a concise observation")
    extraction = _prompts(other, "Extract memories")
    assert extraction
    assert all(r["config"]["thinking_config"]["thinking_level"] == "minimal" for r in extraction)
    assert read_json(tmp_path / "lean/job.json")["retain"] == options


@pytest.mark.parametrize(
    "options",
    [
        {"extract_thinking": "none"},
        {"max_request_chars": 0},
        {"max_request_chars": True},
        {"observations": True},
        {"reflect": False},
        [],
    ],
)
def test_retain_options_are_validated(options):
    with pytest.raises(ValueError):
        validate_retain_options(options)
