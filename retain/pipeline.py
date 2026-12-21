"""Retain pipeline: documents -> chunks -> facts -> entities -> embeddings -> updates -> links."""

import json
import logging
from collections import deque
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import datetime, timedelta, timezone

from retain.code_facts import json_list
from retain.embeddings import Embedder, embed_each
from retain.entities import EntityResolver, mention_key, normalize_name
from retain.extraction import FactExtractor, chunk_documents
from retain.linking import Linker, SupersedeClassifier, causal_links
from retain.models import (
    Category,
    ClaimType,
    Document,
    EntityRelation,
    EntityResolution,
    ExtractedFact,
    FactEntity,
    MemoryFact,
    MemoryLink,
    Message,
    Observation,
    Relation,
    RetainResult,
    Scope,
    Speaker,
    Supersession,
    UpdateAction,
    UpdateDecision,
    WriteBatch,
    is_broader,
    resolve_visibility,
    stable_id,
)
from retain.observations import ObservationBuilder
from retain.store import RetainStore
from shared.llm import DEFAULT_MODEL, LLMProvider

logger = logging.getLogger(__name__)


# Long serialized tool events are cut; the start of a message carries what it is about.
MESSAGE_EMBED_CHARS = 4000


@dataclass(frozen=True)
class RetainConfig:
    max_chunk_chars: int = 700
    document_ttl: timedelta | None = timedelta(days=90)  # None keeps documents forever
    # Every N retained rounds per scope: consolidate observations, purge expired documents.
    maintenance_every: int = 20  # 0 disables
    # Store a vector per user/assistant message, so Recall can quote the exact words a fact
    # summarised away ("the worst was self-doubt"). One small embedding call per round.
    embed_messages: bool = True
    # A conversation between two people (LoCoMo): the assistant role is a second human, so a
    # named assistant's statements are asserted world facts about them. Off for agent traffic,
    # where a `name` on an assistant event (often set by agent frameworks) never makes its
    # proposals world facts. Must be set explicitly; it is never inferred from names.
    assistant_is_human: bool = False
    # Extraction requests in flight at once when several episodes are retained together
    # (many sessions finishing, a bulk import). Extraction reads only the episode's own
    # chunks, so it can run ahead; commits stay in order, since each compares new facts with
    # what earlier episodes stored. 1 extracts one episode at a time.
    extract_workers: int = 8


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Retainer:
    """Runs Retain for one conversation round. Stages are injected; see build_retainer."""

    def __init__(
        self,
        *,
        store: RetainStore,
        extractor: FactExtractor,
        entity_resolver: EntityResolver,
        embedder: Embedder,
        linker: Linker,
        classifier: SupersedeClassifier | None = None,
        observation_builder: ObservationBuilder | None = None,
        config: RetainConfig = RetainConfig(),
        clock: Callable[[], datetime] = _utcnow,
    ):
        self.store = store
        self.extractor = extractor
        self.entity_resolver = entity_resolver
        self.embedder = embedder
        self.linker = linker
        self.classifier = classifier
        self.observation_builder = observation_builder
        self.config = config
        self.clock = clock
        self._rounds_since_maintenance: dict[Scope, int] = {}
        # Names of the people talking, per user; their own entities get no observation.
        self._speaker_names: dict[str, set[str]] = {}
        # Per session: (last episode, the turn before it, its last turn), for Document.context.
        self._last_turn: dict[tuple, tuple] = {}

    def retain_turn(
        self,
        scope: Scope,
        user_msg: str,
        ai_msg: str,
        *,
        timestamp: datetime | None = None,
        episode_id: str | None = None,
        user_name: str | None = None,
        assistant_name: str | None = None,
    ) -> RetainResult:
        at = timestamp or self.clock()
        messages = [
            Message(Speaker.USER, user_msg, at, user_name),
            Message(Speaker.ASSISTANT, ai_msg, at, assistant_name),
        ]
        # A reply to a background task has no user text: store one message, not a blank one.
        spoken = [message for message in messages if message.text.strip()]
        return self.retain(scope, spoken or messages, episode_id=episode_id)

    def retain(
        self, scope: Scope, messages: Sequence[Message], *, episode_id: str | None = None
    ) -> RetainResult:
        """Store the round and its facts. Idempotent: a committed episode is skipped.

        Model or store errors propagate and leave the episode unretained, so a retry
        reprocesses it.
        """
        return self.retain_many([(scope, messages, episode_id)])[0]

    def retain_many(
        self, episodes: Sequence[tuple[Scope, Sequence[Message], str | None]]
    ) -> list[RetainResult]:
        """Retain several episodes of one user, committed oldest first.

        `episodes` holds (scope, messages, episode_id) tuples of one user. Up to
        `config.extract_workers` episodes are extracted at once, ahead of the commits; each
        commit still compares its facts with the earlier episodes already stored. An error
        keeps the episodes committed before it, so a retry skips them; extractions already
        running finish, but nothing after the failed episode is committed.
        """
        now = self.clock()
        pending, results = [], {}
        for index, (scope, messages, episode_id) in enumerate(episodes):
            if not messages:
                raise ValueError("retain needs at least one message")
            episode_id = episode_id or _episode_id(scope, messages)
            documents = self._documents(scope, messages, episode_id, now)
            document_ids = [document.document_id for document in documents]
            self.store.validate_documents(documents)
            if self.store.retained_document_ids(document_ids) == set(document_ids):
                results[index] = RetainResult(episode_id, None)
                continue
            chunks = chunk_documents(documents, self.config.max_chunk_chars)
            pending.append((index, scope, episode_id, documents, chunks))
        if len({scope.user_id for _, scope, *_ in pending}) > 1:
            raise ValueError("retain_many takes episodes of one user")

        workers = min(max(1, self.config.extract_workers), len(pending))
        if workers <= 1:
            for index, scope, episode_id, documents, chunks in pending:
                extracted = self._extract(chunks)
                results[index] = self._commit(scope, episode_id, documents, chunks, extracted, now)
        else:
            with ThreadPoolExecutor(workers, thread_name_prefix="retain-extract") as pool:
                queued = iter(pending)
                running = deque()

                def submit():  # start the next queued extraction, if any
                    item = next(queued, None)
                    if item is not None:
                        running.append((item, pool.submit(self._extract, item[4])))

                for _ in range(workers):
                    submit()
                try:
                    while running:
                        (index, scope, episode_id, documents, chunks), future = running.popleft()
                        extracted = future.result()
                        submit()
                        results[index] = self._commit(
                            scope, episode_id, documents, chunks, extracted, now
                        )
                except BaseException:
                    for _, future in running:
                        future.cancel()
                    raise
        return [results[index] for index in range(len(episodes))]

    def _extract(self, chunks):
        ids = {chunk.chunk_id for chunk in chunks}
        return [f for f in self.extractor.extract(chunks) if f.chunk_id in ids]

    def _commit(self, scope, episode_id, documents, chunks, extracted, now) -> RetainResult:
        documents_by_chunk = {chunk.chunk_id: chunk.document for chunk in chunks}
        mentions = [mention for fact in extracted for mention in fact.entities]
        resolution = (
            self.entity_resolver.resolve(scope.user_id, mentions)
            if mentions
            else EntityResolution({})
        )

        built = {
            fact.key: _build_fact(fact, documents_by_chunk[fact.chunk_id], resolution, now)
            for fact in extracted
        }  # key -> (fact, entity rows, relation rows)
        by_key = {fact.key: fact for fact in extracted}
        new_facts = list({fact.fact_id: fact for fact, _, _ in built.values()}.values())
        vectors = embed_each(self.embedder, [fact.text for fact in new_facts])
        new_facts = [replace(f, embedding=v) for f, v in zip(new_facts, vectors, strict=True)]

        # The extractor marks facts that change something said before; only those may
        # supersede, so only those can need the classifier's model call.
        updating = frozenset(f.fact_id for k, (f, _, _) in built.items() if by_key[k].updates)
        kept, reinforced, supersessions, redirect = _apply_decisions(
            new_facts, self._decide(new_facts, updating)
        )
        stored_id = {key: redirect.get(f.fact_id, f.fact_id) for key, (f, _, _) in built.items()}
        kept_ids = {fact.fact_id for fact in kept}
        entity_rows = [r for f, rows, _ in built.values() if f.fact_id in kept_ids for r in rows]
        relation_rows = [r for f, _, rows in built.values() if f.fact_id in kept_ids for r in rows]

        # Supersession, extractor-stated (causal, round) and similarity/time links; one per
        # (from, to, relation) below.
        links = [
            MemoryLink(change.new_fact_id, change.old_fact_id, Relation.SUPERSEDES)
            for change in supersessions
        ]
        links += causal_links(extracted, stored_id)
        links += self.linker.link(kept) if kept else []

        documents = self._embed_messages(documents)
        batch = WriteBatch(
            documents=tuple(documents),
            facts=tuple(kept),
            entities=resolution.upserts,
            fact_entities=tuple(dict.fromkeys(entity_rows)),
            entity_relations=tuple(dict.fromkeys(relation_rows)),
            links=tuple({(x.from_fact_id, x.to_fact_id, x.relation): x for x in links}.values()),
            supersessions=tuple(supersessions),
            reinforced_fact_ids=tuple(reinforced),
        )
        self.store.write(batch)
        self._maybe_maintain(scope, now)
        return RetainResult(episode_id, batch, extracted=len(extracted))

    def _embed_messages(self, documents: list[Document]) -> list[Document]:
        if not self.config.embed_messages:
            return documents
        index = [
            i
            for i, d in enumerate(documents)
            if d.speaker in (Speaker.USER, Speaker.ASSISTANT) and d.text.strip()
        ]
        vectors = embed_each(
            self.embedder, [documents[i].text[:MESSAGE_EMBED_CHARS] for i in index]
        )
        out = list(documents)
        for i, vector in zip(index, vectors, strict=True):
            out[i] = replace(out[i], embedding=vector)
        return out

    def _maybe_maintain(self, scope: Scope, now: datetime) -> None:
        """Every `maintenance_every` rounds of a scope: observations, then document retention.
        Runs after the round is committed, so a failure here never loses the round."""
        every = self.config.maintenance_every
        if every <= 0:
            return
        count = self._rounds_since_maintenance.get(scope, 0) + 1
        self._rounds_since_maintenance[scope] = count % every
        if count < every:
            return
        try:
            self.consolidate(scope)
            self.store.purge_expired_documents(now)
        except Exception:
            # The round is already stored; maintenance retries after the next N rounds.
            logger.warning("Retain maintenance failed for %s", scope, exc_info=True)

    def rounds_since_maintenance(self, scope: Scope) -> int:
        """Rounds retained for `scope` since its last maintenance run (in this process)."""
        return self._rounds_since_maintenance.get(scope, 0)

    def flush_maintenance(self, scope: Scope) -> list[Observation]:
        """Run the pending maintenance for `scope` now (e.g. when its session went idle before
        reaching maintenance_every rounds) and restart its count."""
        self._rounds_since_maintenance.pop(scope, None)
        return self.consolidate(scope)

    def consolidate(self, reader: Scope) -> list[Observation]:
        """Build or refresh the observations `reader` can see; a no-op without a builder.

        The people talking get no observation of their own: theirs would summarize almost every
        fact, lose detail and be rebuilt every session. Their pets, places and events still do.
        """
        if not self.observation_builder:
            return []
        names = sorted(self._speaker_names.get(reader.user_id, ()))
        if not names:
            return self.observation_builder.consolidate(reader)
        canonical = {normalize_name(name) for name in names}
        speakers = frozenset(
            entity.entity_id
            for entity in self.store.find_entities(reader.user_id, sorted(canonical))
            # find_entities also returns fuzzy candidates; only exact names are the speakers.
            if entity.canonical_name in canonical
            or canonical.intersection(normalize_name(a) for a in entity.aliases)
        )
        return self.observation_builder.consolidate(reader, skip_entity_ids=speakers)

    def _documents(self, scope, messages, episode_id, now) -> list[Document]:
        ttl = self.config.document_ttl
        split = [part for message in messages for part in _split_events(message)]
        # Only a person keeps a name for extraction: a named agent is still an agent.
        split = [
            message if self._is_person(message) else replace(message, name=None)
            for message in split
        ]
        for message in split:
            if message.name:
                self._speaker_names.setdefault(scope.user_id, set()).add(message.name)
        # The previous round's last turn, so "we just did it yesterday" can name what "it" is.
        session = (scope.user_id, scope.project_id, scope.session_id)
        seen_episode, before, last = self._last_turn.get(session, (None, None, None))
        earlier = before if seen_episode == episode_id else last  # a retry reads the same turn
        self._last_turn[session] = (episode_id, earlier, split[-1].text if split else None)
        return [
            Document(
                document_id=stable_id(episode_id, position),
                episode_id=episode_id,
                position=position,
                scope=scope,
                speaker=message.speaker,
                text=message.text,
                occurred_at=message.timestamp,
                recorded_at=now,
                expires_at=now + ttl if ttl else None,
                name=message.name,
                context=earlier if position == 0 else None,
            )
            for position, message in enumerate(split)
        ]

    def _is_person(self, message: Message) -> bool:
        if message.speaker == Speaker.USER:
            return True
        return message.speaker == Speaker.ASSISTANT and self.config.assistant_is_human

    def _decide(
        self, facts: list[MemoryFact], updating: frozenset[str] = frozenset()
    ) -> list[UpdateDecision]:
        """Classify new facts, then enforce the trust boundary on the model's targets.

        One decision per new fact. A missing, repeated or invalid decision becomes ADD
        (see _target_problem), so one bad model answer never loses the rest of the turn.
        `updating` names the facts the extractor marked as changing an earlier statement.
        """
        if self.classifier is None or not facts:
            return [UpdateDecision(fact.fact_id) for fact in facts]
        by_id = {fact.fact_id: fact for fact in facts}
        proposed = {}
        for decision in self.classifier.classify(facts, updating=updating):
            if decision.fact_id not in by_id or decision.fact_id in proposed:
                logger.warning("Ignoring classifier decision for unknown or repeated fact")
                continue
            proposed[decision.fact_id] = decision
        target_ids = sorted({target for d in proposed.values() for target in d.target_ids})
        stored = {fact.fact_id: fact for fact in self.store.get_facts(target_ids)}
        decisions, superseded = [], set()
        for fact in facts:
            decision = proposed.get(fact.fact_id, UpdateDecision(fact.fact_id))
            problem = _target_problem(decision, fact, stored)
            is_supersede = decision.action == UpdateAction.SUPERSEDE
            if not problem and is_supersede and superseded & set(decision.target_ids):
                # A stored fact can be closed only once per round.
                problem = "target already superseded by another fact in this round"
            if problem:
                # Model output is untrusted: keep the fact as new rather than lose the turn.
                logger.warning("Treating fact %s as new: %s", fact.fact_id, problem)
                decision = UpdateDecision(fact.fact_id)
            if decision.action == UpdateAction.SUPERSEDE:
                superseded |= set(decision.target_ids)
            decisions.append(decision)
        return decisions


def _target_problem(decision: UpdateDecision, new: MemoryFact, stored) -> str | None:
    """Why `decision` cannot be applied, or None.

    Targets must be stored, current, same speaker, visible from the new fact's scope (so same
    user) and not narrower than it; a supersede target must also be no broader than it.
    """
    for target_id in decision.target_ids:
        old = stored.get(target_id)
        if (
            old is None
            or not old.is_current
            or not old.visible_to(new.scope)
            or old.speaker != new.speaker
        ):
            return f"invalid {decision.action} target {target_id}"
        if is_broader(new.visibility, old.visibility):
            return f"{new.visibility} fact cannot use narrower {old.visibility} target"
        if decision.action == UpdateAction.SUPERSEDE and is_broader(old.visibility, new.visibility):
            return f"{new.visibility} fact cannot supersede {old.visibility}"
    return None


def _split_events(message: Message) -> list[Message]:
    """One message per event when the text is a serialized event list.

    Plain replies become clean text with their own speaker name, so each is extracted and
    quoted on its own. Consecutive tool calls and results stay together as JSON, which the
    tool-fact builders read.
    """
    events = _event_list(message.text) if message.speaker != Speaker.USER else None
    if events is None:
        return [message]
    parts, tools = [], []

    def flush():
        if tools:
            parts.append(replace(message, text=json.dumps(tools, ensure_ascii=False), name=None))
            tools.clear()

    for event in events:
        content = event.get("content")
        if (
            event.get("role") == "assistant"
            and isinstance(content, str)
            and content.strip()
            and not event.get("tool_calls")
        ):
            flush()
            name = event.get("name")
            parts.append(
                replace(
                    message,
                    text=content,
                    name=name.strip() if isinstance(name, str) and name.strip() else message.name,
                )
            )
        else:
            tools.append(event)
    flush()
    return parts or [message]


def _event_list(text):
    """`text` as a nonempty list of {"role": ...} events, else None."""
    events = json_list(text)
    if events and all(isinstance(e, dict) and isinstance(e.get("role"), str) for e in events):
        return events
    return None


def _episode_id(scope: Scope, messages: Sequence[Message]) -> str:
    parts = [(m.speaker, m.timestamp.isoformat(), m.text) for m in messages]
    return stable_id(scope.user_id, scope.project_id, scope.session_id, *parts)


def _build_fact(
    fact: ExtractedFact, document: Document, resolution: EntityResolution, now: datetime
) -> tuple[MemoryFact, list[FactEntity], list[EntityRelation]]:
    """Stored fact plus its memory_entities and entity_relations rows."""
    claim_type = fact.claim_type
    # Trust boundary: an agent (an unnamed non-user speaker) can propose a preference, never
    # assert the user's.
    if (
        document.speaker != Speaker.USER
        and document.name is None
        and fact.category == Category.PREFERENCE
        and claim_type == ClaimType.ASSERTED
    ):
        claim_type = ClaimType.PROPOSED
    fact_id = stable_id(document.document_id, normalize_name(fact.text), claim_type)
    by_name = {normalize_name(m.name): resolution.entity_ids[mention_key(m)] for m in fact.entities}
    entity_rows = [
        FactEntity(fact_id, resolution.entity_ids[mention_key(m)], m.role) for m in fact.entities
    ]
    relation_rows = [
        EntityRelation(subject, r.predicate, obj, fact_id)
        for r in fact.relations
        if (subject := by_name.get(normalize_name(r.subject)))
        and (obj := by_name.get(normalize_name(r.object)))
        and subject != obj
    ]
    memory = MemoryFact(
        fact_id=fact_id,
        scope=document.scope,
        visibility=resolve_visibility(fact.visibility, document.scope),
        fact_type=fact.fact_type,
        category=fact.category,
        speaker=document.speaker,
        claim_type=claim_type,
        text=fact.text,
        evidence=fact.evidence,
        details=fact.details,
        source_document_id=document.document_id,
        source_episode_id=document.episode_id,
        recorded_at=now,
        occurred_at=fact.occurred_at,
        valid_from=fact.valid_from or fact.occurred_at or document.occurred_at,
        entity_ids=tuple(sorted(set(by_name.values()))),
    )
    return memory, entity_rows, relation_rows


def _apply_decisions(facts, decisions):
    """Split decisions into rows to insert, facts to reinforce and intervals to close."""
    by_id = {fact.fact_id: fact for fact in facts}
    kept, reinforced, supersessions, redirect = [], [], [], {}
    for decision in decisions:
        fact = by_id[decision.fact_id]
        if decision.action == UpdateAction.DUPLICATE:
            (target,) = decision.target_ids
            reinforced.append(target)
            redirect[fact.fact_id] = target
            continue
        kept.append(fact)
        if decision.action == UpdateAction.SUPERSEDE:
            supersessions += [
                Supersession(old, fact.fact_id, fact.valid_from) for old in decision.target_ids
            ]
    return kept, reinforced, supersessions, redirect


def build_retainer(
    conn_factory,
    genai_client=None,
    *,
    embedding_client=None,
    config: RetainConfig = RetainConfig(),
    model: str = DEFAULT_MODEL,
    provider: LLMProvider | None = None,
    conversation_only: bool = False,
    maintenance_provider: LLMProvider | None = None,
    maintenance_thinking: str | None = "low",
    max_observation_groups: int | None = None,
):
    """Wire AlloyDB, Google embeddings, and the selected generation provider.

    conversation_only is for chat clients that send only user and assistant text (Claude
    Code, Hermes): no tool-result facts or round links. maintenance_provider (a cheaper model)
    builds observations, with `maintenance_thinking` and at most `max_observation_groups`
    model calls per run."""
    from retain.alloydb_store import AlloyDBRetainStore
    from retain.embeddings import GeminiEmbedder
    from retain.entities import FuzzyEntityResolver
    from retain.extraction import GeminiFactExtractor
    from retain.linking import GeminiSupersedeClassifier, StoreLinker
    from retain.observations import GeminiObservationBuilder

    if embedding_client is None:
        embedding_client = genai_client
    if embedding_client is None:
        raise ValueError("Retain requires a Google embedding client")
    if provider is None and genai_client is None:
        raise ValueError("Retain requires a generation provider or a Gemini client")
    store = AlloyDBRetainStore(conn_factory)
    embedder = GeminiEmbedder(embedding_client)
    return Retainer(
        store=store,
        # Low thinking; tool results are recorded by code, since low thinking tends to skip
        # them. Round links join each request, tool call, tool result and answer exactly.
        extractor=GeminiFactExtractor(
            genai_client,
            model=model,
            provider=provider,
            thinking_level="low",
            tool_result_facts=not conversation_only,
            link_rounds=not conversation_only,
        ),
        entity_resolver=FuzzyEntityResolver(store),
        embedder=embedder,
        linker=StoreLinker(store),
        classifier=GeminiSupersedeClassifier(genai_client, store, model=model, provider=provider),
        observation_builder=GeminiObservationBuilder(
            genai_client,
            store,
            embedder,
            model=getattr(maintenance_provider, "model", model),
            provider=maintenance_provider or provider,
            thinking_level=maintenance_thinking,
            max_groups=max_observation_groups,
        ),
        config=config,
    )
