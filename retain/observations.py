"""Consolidate scoped fact groups into observations."""

import json
from collections import defaultdict
from datetime import datetime, timezone
from typing import Protocol

from retain.models import ClaimType, Observation, Scope, Visibility, stable_id
from shared.llm import (
    DEFAULT_MODEL,
    RETRY_ATTEMPTS,
    GeminiGenerator,
    InvalidResponse,
    LLMProvider,
    RefusedResponse,
    generate_json_with_retry,
)


class ObservationBuilder(Protocol):
    def consolidate(
        self, reader: Scope, skip_entity_ids: frozenset[str] = frozenset()
    ) -> list[Observation]:
        """Create, refresh or close observations visible to `reader`; return those written.

        Entities in `skip_entity_ids` (the people talking) get no observation.
        """
        ...


class GeminiObservationBuilder:
    """Summarize current asserted facts that share an entity and visibility domain."""

    def __init__(
        self,
        client,
        store,
        embedder,
        *,
        model=DEFAULT_MODEL,
        min_facts=3,
        thinking_level="low",
        provider: LLMProvider | None = None,
        max_groups: int | None = None,
    ):
        if min_facts < 2:
            raise ValueError("Observations require at least two supporting facts")
        self.client = client
        self.store = store
        self.embedder = embedder
        self.model = model
        self._provider = provider
        # The validation messages are part of the existing Gemini correction prompt.
        self._response_label = (
            "Gemini" if provider is None or isinstance(provider, GeminiGenerator) else "Model"
        )
        self.min_facts = min_facts
        self.thinking_level = thinking_level
        # Model calls per consolidate run. Groups with the most new facts go first; the rest
        # keep their current observation and wait for the next run. None is unbounded.
        self.max_groups = max_groups

    def consolidate(
        self, reader: Scope, skip_entity_ids: frozenset[str] = frozenset()
    ) -> list[Observation]:
        fact_reader = getattr(self.store, "facts_for_observations", None)
        observation_reader = getattr(self.store, "observations_for", None)
        if fact_reader is None or observation_reader is None:
            raise RuntimeError("Observation store read methods are unavailable")

        groups = defaultdict(list)
        for fact in fact_reader(reader):
            if (
                fact.is_current
                and fact.visible_to(reader)
                and fact.claim_type == ClaimType.ASSERTED
                and fact.entity_ids
            ):
                for entity_id in set(fact.entity_ids) - skip_entity_ids:
                    groups[_group_key(fact.scope, fact.visibility, entity_id)].append(fact)

        now = datetime.now(timezone.utc)
        history = defaultdict(list)
        for observation in observation_reader(reader):
            if observation.entity_id:
                history[
                    _group_key(observation.scope, observation.visibility, observation.entity_id)
                ].append(observation)

        def unseen(item):
            key, group = item
            current = [o for o in history.get(key, []) if o.valid_to is None]
            known = set(current[0].fact_ids) if current else set()
            return len({fact.fact_id for fact in group} - known)

        ordered = sorted(groups.items(), key=lambda row: row[0][2])
        if self.max_groups is not None:
            ordered.sort(key=unseen, reverse=True)  # stable: ties keep entity order
        pending = []
        closing = {}
        active_ids = set()
        summaries = 0
        for (scope, visibility, entity_id), group in ordered:
            facts = list({fact.fact_id: fact for fact in group}.values())
            if len(facts) < self.min_facts:
                continue
            if self.max_groups is not None and summaries >= self.max_groups:
                # Over budget: keep this group's current observation for the next run.
                active_ids.add((scope, visibility, entity_id))
                continue
            facts.sort(key=lambda fact: fact.fact_id)
            fact_ids = tuple(fact.fact_id for fact in facts)
            group_key = (scope, visibility, entity_id)
            versions = history.get(group_key, [])
            current = [observation for observation in versions if observation.valid_to is None]
            if len(current) > 1:
                raise ValueError("Observation group has multiple current versions")
            previous = current[0] if current else None
            if previous is not None and previous.fact_ids == fact_ids:
                active_ids.add(group_key)
                continue
            added = (
                [] if previous is None else [f for f in facts if f.fact_id not in previous.fact_ids]
            )
            summaries += 1
            if added and set(previous.fact_ids) <= set(fact_ids):
                # Only new facts: update the previous summary instead of re-reading every fact.
                summary = self._summarize(added, previous=previous.text)
            else:
                summary = self._summarize(facts)
            if summary is None:
                if previous is not None:
                    closing[previous.observation_id] = _close_version(previous, now)
                continue

            valid_from = _version_start(facts, previous)
            observation_id = _next_observation_id(
                scope, visibility, entity_id, versions, previous, fact_ids
            )
            if previous is not None:
                closing[previous.observation_id] = _close_version(previous, valid_from)
            active_ids.add(group_key)
            pending.append(
                (
                    observation_id,
                    scope,
                    visibility,
                    entity_id,
                    facts,
                    fact_ids,
                    summary,
                    valid_from,
                )
            )

        for group_key, versions in history.items():
            if group_key in active_ids:
                continue
            for observation in versions:
                if observation.valid_to is None:
                    closing[observation.observation_id] = _close_version(observation, now)

        vectors = self.embedder([row[-2] for row in pending]) if pending else []
        if len(vectors) != len(pending):
            raise ValueError("Embedder must return one vector per observation")
        written = []
        for row, vector in zip(pending, vectors, strict=True):
            (
                observation_id,
                scope,
                visibility,
                entity_id,
                facts,
                fact_ids,
                summary,
                valid_from,
            ) = row
            written.append(
                Observation(
                    observation_id=observation_id,
                    scope=scope,
                    visibility=visibility,
                    text=summary,
                    fact_ids=fact_ids,
                    valid_from=valid_from,
                    entity_id=entity_id,
                    embedding=tuple(vector),
                )
            )

        written.extend(closing.values())

        if written:
            self.store.write_observations(written)
        return written

    def _summarize(self, facts, previous=None):
        source = [
            {
                "fact_id": fact.fact_id,
                "text": fact.text,
                "evidence": fact.evidence,
                "category": fact.category.value,
                "speaker": fact.speaker.value,
                "occurred_at": fact.occurred_at.isoformat() if fact.occurred_at else None,
                "valid_from": fact.valid_from.isoformat(),
            }
            for fact in facts
        ]
        update = (
            "Update this current observation with the new facts below; keep what they don't "
            "change. Current observation: " + json.dumps(previous, ensure_ascii=False) + "\n"
            if previous
            else ""
        )
        prompt = (
            update + "Write a concise observation supported only by these asserted facts. Preserve "
            "qualifiers, dates, and contradictions; do not infer unstated causes or attributes. "
            "Cover ALL provided facts, including separate topics; do not select a subset. "
            "When facts change over time, state the latest and keep its date. Name every "
            "distinct person, pet and item (never merge or drop one), and attribute each fact "
            "to the person it is about. "
            "If a useful complete synthesis is impossible, return an empty summary and an "
            "empty fact_ids array. Otherwise fact_ids MUST contain EVERY input fact_id "
            "exactly once. Return only the requested JSON object.\n"
            + json.dumps(source, ensure_ascii=False)
        )
        original_prompt = prompt
        for attempt in range(2):
            try:
                row = self._generate(prompt)
                if not isinstance(row, dict) or set(row) != {"summary", "fact_ids"}:
                    raise ValueError(f"{self._response_label} returned invalid observation fields")
                summary, fact_ids = row["summary"], row["fact_ids"]
                expected_ids = {fact.fact_id for fact in facts}
                if (
                    not isinstance(summary, str)
                    or not isinstance(fact_ids, list)
                    or any(not isinstance(fact_id, str) for fact_id in fact_ids)
                ):
                    raise ValueError(f"{self._response_label} returned invalid observation values")
                summary = summary.strip()
                if not summary and not fact_ids:
                    return None
                if not summary:
                    raise ValueError("Observation summary cannot be empty")
                if len(fact_ids) != len(set(fact_ids)) or set(fact_ids) != expected_ids:
                    raise ValueError("Observation provenance must match its supporting facts")
                if any(
                    summary == fact.text.strip() or summary == fact.evidence.strip()
                    for fact in facts
                ):
                    return None
                return summary
            except ValueError as error:
                if attempt:
                    raise
                prompt = (
                    "The previous response failed validation: " + str(error) + ". "
                    "Return a corrected response; do not drop any input IDs for a nonempty summary.\n"
                    + original_prompt
                )
        raise AssertionError("unreachable")

    def _generate(self, prompt):
        provider = self._provider
        if provider is None:
            provider = GeminiGenerator(self.client, model=self.model)
        try:
            return generate_json_with_retry(
                provider,
                prompt,
                _summary_schema(),
                attempts=RETRY_ATTEMPTS,
                thinking_level=self.thinking_level,
            )
        except RefusedResponse as error:
            if not isinstance(provider, GeminiGenerator):
                raise
            # Gemini historically corrected a blocked observation as a missing response.
            raise ValueError("Gemini returned no observation") from error
        except InvalidResponse as error:
            descriptions = {
                "empty": "no observation",
                "malformed": "malformed observation JSON",
                "shape": "invalid observation fields",
            }
            description = descriptions.get(error.kind, "invalid observation output")
            raise ValueError(f"{self._response_label} returned {description}") from error


def _group_key(scope, visibility, entity_id):
    if visibility == Visibility.GLOBAL:
        scope = Scope(scope.user_id)
    elif visibility == Visibility.PROJECT:
        scope = Scope(scope.user_id, project_id=scope.project_id)
    else:
        scope = Scope(scope.user_id, session_id=scope.session_id)
    return scope, visibility, entity_id


def _observation_id(scope, visibility, entity_id):
    domain = (
        scope.project_id if visibility == Visibility.PROJECT else None,
        scope.session_id if visibility == Visibility.SESSION else None,
    )
    return stable_id(scope.user_id, visibility.value, *domain, entity_id)


def _next_observation_id(scope, visibility, entity_id, history, previous, fact_ids):
    base_id = _observation_id(scope, visibility, entity_id)
    if not history:
        return base_id
    predecessor = (
        previous.observation_id
        if previous
        else tuple(sorted(observation.observation_id for observation in history))
    )
    return stable_id(base_id, "version", predecessor, *fact_ids)


def _version_start(facts, previous):
    if previous is None:
        return min(fact.valid_from for fact in facts)
    added = [fact.valid_from for fact in facts if fact.fact_id not in previous.fact_ids]
    if added:
        return max(previous.valid_from, min(added))
    # Facts only left the group. Date it from the facts, not the wall clock, so a replayed
    # history doesn't make the summary look newer than everything it covers.
    return max(previous.valid_from, max(fact.valid_from for fact in facts))


def _close_version(observation, at):
    return Observation(
        observation_id=observation.observation_id,
        scope=observation.scope,
        visibility=observation.visibility,
        text=observation.text,
        fact_ids=observation.fact_ids,
        valid_from=observation.valid_from,
        entity_id=observation.entity_id,
        valid_to=max(at, observation.valid_from),
        embedding=observation.embedding,
    )


def _summary_schema():
    return {
        "type": "object",
        "properties": {
            "summary": {"type": "string"},
            "fact_ids": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["summary", "fact_ids"],
        "additionalProperties": False,
    }
