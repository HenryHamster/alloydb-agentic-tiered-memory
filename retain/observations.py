"""Consolidate scoped fact groups into observations."""

import json
import logging
from collections import defaultdict
from dataclasses import replace
from datetime import datetime, timezone
from typing import Protocol

from retain.embeddings import embed_each
from retain.models import ClaimType, Observation, Scope, Visibility, stable_id
from shared.llm import (
    DEFAULT_MODEL,
    RETRY_ATTEMPTS,
    GeminiGenerator,
    IncompleteResponse,
    InvalidResponse,
    LLMProvider,
    RefusedResponse,
    generate_json_with_retry,
)

logger = logging.getLogger(__name__)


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
        # With a budget: groups whose summary the model declined or got wrong twice, and the
        # facts it saw. They wait for new facts instead of using up every run's budget.
        self._unsummarized = {}

    def consolidate(
        self, reader: Scope, skip_entity_ids: frozenset[str] = frozenset()
    ) -> list[Observation]:
        groups = defaultdict(list)
        for fact in self.store.facts_for_observations(reader):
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
        for observation in self.store.observations_for(reader):
            if observation.entity_id:
                history[
                    _group_key(observation.scope, observation.visibility, observation.entity_id)
                ].append(observation)

        created = []  # new versions, embedded below in one call
        closing = {}
        active = set()
        summaries = 0
        for group_key, group in self._by_priority(groups, history):
            scope, visibility, entity_id = group_key
            facts = sorted(
                {fact.fact_id: fact for fact in group}.values(), key=lambda fact: fact.fact_id
            )
            if len(facts) < self.min_facts:
                continue
            fact_ids = tuple(fact.fact_id for fact in facts)
            if self._unsummarized.get(group_key) == fact_ids:
                active.add(group_key)
                continue
            if self.max_groups is not None and summaries >= self.max_groups:
                # Over budget: keep this group's current observation for the next run.
                active.add(group_key)
                continue
            versions = history.get(group_key, [])
            current = [observation for observation in versions if observation.valid_to is None]
            if len(current) > 1:
                raise ValueError("Observation group has multiple current versions")
            previous = current[0] if current else None
            if previous is not None and previous.fact_ids == fact_ids:
                active.add(group_key)
                continue
            added = (
                [] if previous is None else [f for f in facts if f.fact_id not in previous.fact_ids]
            )
            summaries += 1
            try:
                if added and set(previous.fact_ids) <= set(fact_ids):
                    # Only new facts: update the previous summary instead of re-reading all.
                    summary = self._summarize(added, previous=previous.text)
                else:
                    summary = self._summarize(facts)
            except (ValueError, RefusedResponse, IncompleteResponse) as error:
                if self.max_groups is None:
                    raise
                # One bad summary must not discard the others in this run.
                logger.warning("Skipping the observation for %s: %s", entity_id, error)
                self._unsummarized[group_key] = fact_ids
                active.add(group_key)
                continue
            if summary is None:
                if self.max_groups is not None:
                    self._unsummarized[group_key] = fact_ids
                if previous is not None:
                    closing[previous.observation_id] = _close_version(previous, now)
                continue

            valid_from = _version_start(facts, previous)
            if previous is not None:
                closing[previous.observation_id] = _close_version(previous, valid_from)
            active.add(group_key)
            created.append(
                Observation(
                    observation_id=_next_observation_id(
                        scope, visibility, entity_id, versions, previous, fact_ids
                    ),
                    scope=scope,
                    visibility=visibility,
                    text=summary,
                    fact_ids=fact_ids,
                    valid_from=valid_from,
                    entity_id=entity_id,
                )
            )

        # A group that no longer qualifies (too few facts, or all skipped) closes its summary.
        for group_key, versions in history.items():
            if group_key in active:
                continue
            for observation in versions:
                if observation.valid_to is None:
                    closing[observation.observation_id] = _close_version(observation, now)

        vectors = embed_each(self.embedder, [observation.text for observation in created])
        written = [
            replace(observation, embedding=vector)
            for observation, vector in zip(created, vectors, strict=True)
        ]
        written.extend(closing.values())
        if written:
            self.store.write_observations(written)
        return written

    def _by_priority(self, groups, history):
        """Fact groups in entity order; with a call budget, those with the most new facts first."""
        ordered = sorted(groups.items(), key=lambda row: row[0][2])
        if self.max_groups is None:
            return ordered

        def unseen(item):
            key, group = item
            current = [o for o in history.get(key, []) if o.valid_to is None]
            known = set(current[0].fact_ids) if current else set()
            return len({fact.fact_id for fact in group} - known)

        return sorted(ordered, key=unseen, reverse=True)  # stable: ties keep entity order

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
        retry_prompt = prompt
        for attempt in range(2):
            try:
                return _parse_summary(self._generate(retry_prompt), facts, self._response_label)
            except ValueError as error:
                if attempt:
                    raise
                # One corrective retry: the model gets its own validation error.
                retry_prompt = (
                    "The previous response failed validation: " + str(error) + ". "
                    "Return a corrected response; "
                    "do not drop any input IDs for a nonempty summary.\n" + prompt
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
                _SUMMARY_SCHEMA,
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


def _parse_summary(row, facts, label):
    """The validated summary text, or None when the model declined or only restated a fact."""
    if not isinstance(row, dict) or set(row) != {"summary", "fact_ids"}:
        raise ValueError(f"{label} returned invalid observation fields")
    summary, fact_ids = row["summary"], row["fact_ids"]
    if (
        not isinstance(summary, str)
        or not isinstance(fact_ids, list)
        or any(not isinstance(fact_id, str) for fact_id in fact_ids)
    ):
        raise ValueError(f"{label} returned invalid observation values")
    summary = summary.strip()
    if not summary and not fact_ids:
        return None
    if not summary:
        raise ValueError("Observation summary cannot be empty")
    if len(fact_ids) != len(set(fact_ids)) or set(fact_ids) != {fact.fact_id for fact in facts}:
        raise ValueError("Observation provenance must match its supporting facts")
    if any(summary in (fact.text.strip(), fact.evidence.strip()) for fact in facts):
        return None
    return summary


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
    return replace(observation, valid_to=max(at, observation.valid_from))


_SUMMARY_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "fact_ids": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["summary", "fact_ids"],
    "additionalProperties": False,
}
