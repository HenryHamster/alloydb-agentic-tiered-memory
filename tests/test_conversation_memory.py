"""Conversation-only settings: capped turns, agent-supplied query analysis, bounded observations."""

from datetime import datetime, timezone
from unittest.mock import Mock

from recall.query import agent_plan
from retain.models import ClaimType, Observation, Scope, Visibility
from retain.observations import GeminiObservationBuilder
from tiered_memory import TieredMemory, cap_text

NOW = datetime(2026, 12, 7, 12, tzinfo=timezone.utc)
SCOPE = Scope("alex", "alex", "s1")


def test_cap_text_keeps_head_and_tail():
    text = "A" * 3000 + "B" * 5000 + "C" * 2000
    capped = cap_text(text, 4000)
    assert len(capped) < 4100
    assert capped.startswith("A" * 2400) and capped.endswith("C" * 1600)
    assert "characters omitted" in capped
    assert cap_text("short", 4000) == "short"
    assert cap_text(text, 0) == text


def test_record_turn_caps_long_turns_and_passes_the_client_episode_id():
    retainer = Mock()
    system = TieredMemory(
        retainer=retainer, recaller=Mock(), reflector=Mock(), generate=Mock(),
        assistant_chars=4000, user_chars=8000,
    )  # fmt: skip
    system.record_turn(SCOPE, "u" * 20000, "a" * 50000, timestamp=NOW, episode_id="cc:1")
    args = retainer.retain_turn.call_args
    assert len(args.args[1]) < 8100 and len(args.args[2]) < 4100
    assert args.kwargs["episode_id"] == "cc:1"


def test_agent_plan_uses_the_agents_queries_window_and_list_flag():
    plan, warnings = agent_plan(
        "what did we decide about the db?",
        NOW,
        queries=["database choice for memory-bench", "what did we decide about the db?"],
        time_range="2026-11-01/2026-11-30",
        entities=["AlloyDB Omni"],
        wants_list=True,
    )
    assert plan.sub_queries == [
        "what did we decide about the db?",
        "database choice for memory-bench",
        "AlloyDB Omni",
    ]
    assert plan.window.start.date().isoformat() == "2026-11-01"
    assert plan.window.end.date().isoformat() == "2026-12-01"  # end date inclusive
    assert plan.wants_list and plan.window_source == "explicit" and not plan.llm_used
    assert warnings == []


def test_agent_plan_falls_back_to_the_rule_parser_and_reports_bad_ranges():
    plan, warnings = agent_plan("what did I do last week", NOW, time_range="sometime")
    assert plan.window is not None and plan.window_source == "rules"
    assert warnings and "time_range ignored" in warnings[0]


def test_agent_plan_survives_dates_outside_the_calendar():
    plan, warnings = agent_plan("q", NOW, time_range="2026-12-01/9999-12-31")
    assert plan.window.start.date().isoformat() == "2026-12-01" and plan.window.end > NOW
    assert warnings == []
    assert agent_plan("the last 3000 years of history", NOW)[0].window is None


class _Fact:
    def __init__(self, fact_id, entity):
        self.fact_id = fact_id
        self.entity_ids = (entity,)
        self.is_current = True
        self.claim_type = ClaimType.ASSERTED
        self.scope = SCOPE
        self.visibility = Visibility.GLOBAL
        self.text = f"fact {fact_id}"
        self.evidence = ""
        self.category = Mock(value="other")
        self.speaker = Mock(value="user")
        self.occurred_at = NOW
        self.valid_from = NOW

    def visible_to(self, reader):
        return True


def test_observation_runs_are_bounded_and_skipped_groups_keep_their_observation():
    facts = [_Fact(f"{entity}{i}", entity) for entity in "abc" for i in range(3)]
    kept = Observation(
        observation_id="obs-c", scope=SCOPE, visibility=Visibility.GLOBAL, text="old c",
        fact_ids=("c0", "c1"), valid_from=NOW, entity_id="c",
    )  # fmt: skip
    store = Mock()
    store.facts_for_observations.return_value = facts
    store.observations_for.return_value = [kept]
    builder = GeminiObservationBuilder(
        None, store, lambda texts: [[0.0] * 3 for _ in texts], max_groups=1
    )
    builder._summarize = Mock(return_value="summary")
    written = builder.consolidate(SCOPE)
    assert builder._summarize.call_count == 1
    # a and b have 3 unseen facts each, c only 1: one of a/b is summarized, c stays open.
    assert all(o.valid_to is None for o in written)
    assert {o.entity_id for o in written} <= {"a", "b"}


def test_a_failed_or_declined_summary_neither_aborts_nor_starves_the_run():
    facts = [_Fact(f"{entity}{i}", entity) for entity in "abc" for i in range(3)]
    store = Mock()
    store.facts_for_observations.side_effect = lambda reader: list(facts)
    store.observations_for.return_value = []
    builder = GeminiObservationBuilder(
        None, store, lambda texts: [[0.0] * 3 for _ in texts], max_groups=2
    )
    seen = []

    def summarize(group, previous=None):
        seen.append(group[0].entity_ids[0])
        if seen[-1] == "a":
            raise ValueError("Observation provenance must match its supporting facts")
        return None if seen[-1] == "b" else "summary"

    builder._summarize = summarize
    assert builder.consolidate(SCOPE) == [] and seen == ["a", "b"]
    assert [o.entity_id for o in builder.consolidate(SCOPE)] == ["c"]
    facts.append(_Fact("a9", "a"))  # new evidence: worth another try
    seen.clear()
    builder.consolidate(SCOPE)
    assert "a" in seen and "b" not in seen
