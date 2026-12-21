"""Offline checks of Recall behaviour over Retain's in-memory tables."""

import inspect
import json
from datetime import date, datetime, timedelta, timezone
from unittest.mock import MagicMock

import pytest
from recall_fixtures import NOW, SCOPE, Memories, embed, overlap_reranker
from test_retain import ExactResolver, NoLinks, ScriptedExtractor
from test_retain_extraction import gemini_returning

from recall import MemoryType, RecallConfig, RecallDepth, TimeWindow, make_recall_tool_functions
from recall.config import ROUND_RELATIONS
from recall.models import Memory, Scored
from recall.query import analyze_query, parse_time_phrase, points_back, said_on_day
from recall.ranking import apply_boosts, fuse_rrf
from retain import Retainer, Scope
from retain.extraction import GeminiFactExtractor
from retain.models import Relation, Speaker, Visibility


def ids(result):
    return [item.memory.id for item in result.items]


@pytest.fixture
def memories():
    return Memories()


# Finding the right memories ----------------------------------------------------------------


def test_the_relevant_memory_ranks_above_unrelated_ones(memories):
    memories.fact("The office coffee machine is on the third floor")
    wanted = memories.fact("The team stores orders in a Postgres database")
    memories.fact("Quarterly planning happens every January")

    result = memories.recaller().recall(SCOPE, "Which database holds the orders?")
    assert ids(result)[0] == wanted.fact_id


@pytest.mark.parametrize(
    "visibility,writer,reader,visible",
    [
        (Visibility.GLOBAL, Scope("other_user", "project_a", "session_1"), SCOPE, False),
        (Visibility.GLOBAL, Scope("user_1", "project_b", "session_9"), SCOPE, True),
        (Visibility.PROJECT, Scope("user_1", "project_b", "session_9"), SCOPE, False),
        (Visibility.PROJECT, Scope("user_1", "project_a", "session_9"), SCOPE, True),
        (Visibility.SESSION, Scope("user_1", "project_a", "session_9"), SCOPE, False),
        (Visibility.SESSION, SCOPE, SCOPE, True),
    ],
)
def test_only_memories_the_reader_may_see_are_returned(
    memories, visibility, writer, reader, visible
):
    fact = memories.fact("Deploys need two approvals", scope=writer, visibility=visibility)
    result = memories.recaller().recall(reader, "deploy approvals", include_invalid=True)
    assert (fact.fact_id in ids(result)) == visible


def test_superseded_memories_are_hidden_unless_requested(memories):
    old = memories.fact("The team database is MySQL", valid_from=NOW - timedelta(days=400))
    new = memories.fact(
        "The team database is now Postgres", valid_from=NOW - timedelta(days=30), supersedes=old
    )
    recaller = memories.recaller()

    current = recaller.recall(SCOPE, "team database")
    assert new.fact_id in ids(current) and old.fact_id not in ids(current)

    history = recaller.recall(SCOPE, "team database", include_invalid=True)
    stale = {item.memory.id: item.stale for item in history.items}
    assert stale == {old.fact_id: True, new.fact_id: False}


def test_superseded_memories_do_not_crowd_out_current_ones(memories):
    previous = None
    for n in range(5):
        previous = memories.fact(
            f"Release owner is person {n} for the release train release",
            valid_from=NOW - timedelta(days=100 - n),
            supersedes=previous,
        )
    current = memories.fact("Release owner is Dana", supersedes=previous)
    small_pool = RecallConfig(pool_by_depth={depth: 2 for depth in RecallDepth})

    result = memories.recaller(config=small_pool).recall(SCOPE, "release train release owner")
    assert ids(result) == [current.fact_id]


def test_a_dated_question_prefers_memories_from_that_period(memories):
    recent = memories.fact(
        "We deployed the billing service", occurred_at=datetime(2026, 10, 8, tzinfo=timezone.utc)
    )
    memories.fact(
        "We deployed the billing service", occurred_at=datetime(2025, 10, 8, tzinfo=timezone.utc)
    )

    result = memories.recaller().recall(SCOPE, "what billing deploys happened last week")
    assert result.window is not None
    assert ids(result)[0] == recent.fact_id


def test_naming_a_known_entity_finds_facts_about_it(memories):
    falcon = memories.entity("Project Falcon", "falcon")
    fact = memories.fact("The launch moved to March", entity_ids=(falcon,))

    result = memories.recaller().recall(SCOPE, "any news on falcon?")
    assert fact.fact_id in ids(result)


def test_linked_memories_are_reachable_through_the_graph(memories):
    hit = memories.fact("Alice leads the payments team")
    cause = memories.fact("A reorg merged two groups in spring")
    query = "who leads payments?"

    assert cause.fact_id not in ids(memories.recaller().recall(SCOPE, query))
    memories.link(hit, cause)
    assert cause.fact_id in ids(memories.recaller().recall(SCOPE, query))


def test_explaining_links_are_followed_before_stronger_similar_links(memories):
    seed = memories.fact("The assistant restarted server psql-002")
    similar = memories.fact("Server psql-003 was restarted last month")
    request = memories.fact("The user asked to restart psql-002")
    memories.link(seed, similar, weight=0.9, relation=Relation.SIMILAR)
    memories.link(seed, request, weight=0.5, relation=Relation.EVIDENCED_BY)

    neighbors = memories.store.expand_neighbors(
        SCOPE, [seed.fact_id], [MemoryType.FACT], NOW, False, 5
    )
    assert [m.id for m in neighbors][:2] == [request.fact_id, similar.fact_id]
    only_round = memories.store.expand_neighbors(
        SCOPE, [seed.fact_id], [MemoryType.FACT], NOW, False, 5, relations=ROUND_RELATIONS
    )
    assert [m.id for m in only_round] == [request.fact_id]


def test_follow_up_adds_the_request_linked_to_a_kept_tool_call(memories):
    call = memories.fact('The assistant called the get_server_status tool with server = "psql-001"')
    request = memories.fact("The user requested to check the status of psql-001")
    memories.link(call, request, relation=Relation.EVIDENCED_BY)

    def names_psql(query, texts):
        return [0.8 if "server" in text else 0.4 if "psql-001" in text else 0.0 for text in texts]

    question = "how is that server doing?"  # shares no word with the request fact
    # graph_seeds=0 turns off the expansion before reranking, so only the follow-up can link.
    no_followup = RecallConfig(graph_seeds=0, followup_seeds=0)
    without = memories.recaller(reranker=names_psql, config=no_followup)
    assert request.fact_id not in ids(without.recall(SCOPE, question))
    with_followup = memories.recaller(reranker=names_psql, config=RecallConfig(graph_seeds=0))
    result = with_followup.recall(SCOPE, question)
    assert request.fact_id in ids(result)
    added = next(s for s in result.trace if s.stage == "graph_followup").to_dict()["added"]
    assert [entry["id"] for entry in added] == [request.fact_id]


def test_memories_from_rounds_the_caller_already_shows_are_skipped(memories):
    shown = memories.fact("We picked Postgres for orders", episode_id="round-shown")
    older = memories.fact("Postgres replaced MySQL for orders", episode_id="round-older")

    result = memories.recaller().recall(
        SCOPE, "Postgres orders", exclude_episode_ids=["round-shown"]
    )
    assert older.fact_id in ids(result) and shown.fact_id not in ids(result)


def test_episodes_are_returned_only_when_requested(memories):
    memories.fact("User wants nightly backups", episode_id="round-7")
    recaller = memories.recaller()

    default = recaller.recall(SCOPE, "nightly backups")
    assert all(item.memory.type != MemoryType.EPISODE for item in default.items)

    with_episodes = recaller.recall(SCOPE, "nightly backups", types=["fact", "episode"])
    episodes = [item.memory for item in with_episodes.items if item.memory.type == "episode"]
    assert [episode.id for episode in episodes] == ["round-7"]
    assert "nightly backups" in episodes[0].text


def test_end_to_end_a_retained_turn_can_be_recalled(memories):
    retainer = Retainer(
        store=memories.retain_store,
        extractor=ScriptedExtractor(
            {"text": "User prefers dark mode in the editor", "evidence": "dark mode"}
        ),
        entity_resolver=ExactResolver(),
        embedder=embed,
        linker=NoLinks(),
        clock=lambda: NOW,
    )
    retainer.retain_turn(SCOPE, "I like dark mode in my editor", "Noted.", episode_id="round-1")

    result = memories.recaller().recall(SCOPE, "editor theme")
    assert [item.memory.source_episode_id for item in result.items] == ["round-1"]


def test_recall_reads_retains_tool_facts_ids_and_round_links(memories):
    # Retain's production extractor settings; the model returns no facts of its own, so every
    # fact below is built by Retain's code from the round itself.
    extractor = GeminiFactExtractor(
        gemini_returning("[]"), tool_result_facts=True, link_rounds=True
    )
    retainer = Retainer(
        store=memories.retain_store,
        extractor=extractor,
        entity_resolver=ExactResolver(),
        embedder=embed,
        linker=NoLinks(),
        clock=lambda: NOW,
    )
    call = {"name": "get_server_status", "arguments": json.dumps({"server_id": "psql-001"})}
    events = [
        {"role": "assistant", "content": "Checking.", "tool_calls": [{"function": call}]},
        {"role": "tool", "content": json.dumps({"server_id": "psql-001", "status": "running"})},
    ]
    retainer.retain_turn(
        SCOPE, "Check the status of server psql-001.", json.dumps(events), episode_id="round-1"
    )
    facts = list(memories.retain_store.facts.values())
    request = next(f for f in facts if f.text.startswith("The user said:"))
    call_fact = next(f for f in facts if f.text.startswith("The assistant called"))
    result = next(f for f in facts if f.text.startswith("A tool returned:"))

    # Naming the ID finds all three facts through Retain's entity for psql-001.
    named = memories.recaller().recall(SCOPE, "psql-001")
    assert {request.fact_id, call_fact.fact_id, result.fact_id} <= set(ids(named))
    assert any("entity:0" in item.channels for item in named.items)

    # A question that only matches the result still brings in its tool call, one round
    # link away, through the follow-up step.
    def result_only(query, texts):
        return [0.9 if "returned" in t else 0.3 if "psql-001" in t else 0.0 for t in texts]

    vague = memories.recaller(reranker=result_only, config=RecallConfig(graph_seeds=0))
    found = vague.recall(SCOPE, "is it running?")
    assert {call_fact.fact_id, result.fact_id} <= set(ids(found))
    followup = next(s for s in found.trace if s.stage == "graph_followup").to_dict()
    assert [entry["id"] for entry in followup["added"]] == [call_fact.fact_id]


# Ranking, abstention and packing -----------------------------------------------------------


def test_abstains_when_nothing_stored_is_relevant(memories):
    memories.fact("The team stores orders in a Postgres database")
    recaller = memories.recaller(reranker=overlap_reranker)

    unrelated = recaller.recall(SCOPE, "favourite holiday destination")
    assert unrelated.abstained and unrelated.items == [] and unrelated.context == ""
    assert not recaller.recall(SCOPE, "orders database").abstained


def test_low_but_positive_reranker_scores_are_kept_up_to_max_items(memories):
    for n in range(12):
        memories.fact(f"Movie note {n}: the user rated a film")

    def low(query, texts):
        return [0.15] * len(texts)  # under the old 0.3 floor, over min_relevance

    result = memories.recaller(reranker=low).recall(SCOPE, "favourite movie")
    facts = [i for i in result.items if i.memory.type == MemoryType.FACT]
    assert len(facts) == RecallConfig().max_items and not result.abstained
    # Under min_relevance only the min_items floor survives; min_items=0 abstains.
    stricter = memories.recaller(reranker=low, config=RecallConfig(min_relevance=0.2))
    floor = [i for i in stricter.recall(SCOPE, "favourite movie").items if i.memory.type == "fact"]
    assert len(floor) == RecallConfig().min_items
    strict = RecallConfig(min_relevance=0.2, min_items=0)
    assert memories.recaller(reranker=low, config=strict).recall(SCOPE, "favourite movie").abstained


def test_weak_results_bring_their_verbatim_source_round(memories):
    fact = memories.fact("The user is organizing a film club event", episode_id="round-film")
    memories.fact("The user booked a dentist visit", episode_id="round-dentist")

    def weak(query, texts):
        return [0.07 if "film" in text else 0.01 for text in texts]

    result = memories.recaller(reranker=weak).recall(SCOPE, "the film we picked")
    rounds = [i for i in result.items if i.memory.type == MemoryType.EPISODE]
    assert fact.fact_id in ids(result)
    assert [r.memory.id for r in rounds][0] == "round-film"
    assert "film club event" in rounds[0].memory.text and "source_round" in rounds[0].channels

    def strong(query, texts):
        return [0.9 if "film" in text else 0.0 for text in texts]

    clear = memories.recaller(reranker=strong).recall(SCOPE, "film club event")
    assert all(i.memory.type != MemoryType.EPISODE for i in clear.items)


def test_items_record_the_search_lists_that_found_them(memories):
    fact = memories.fact("The team stores orders in a Postgres database")

    result = memories.recaller(reranker=overlap_reranker).recall(SCOPE, "orders database")
    item = next(item for item in result.items if item.memory.id == fact.fact_id)
    assert {"vector:0", "keyword:0"} <= set(item.channels)
    assert item.to_dict()["channels"] == list(item.channels)


def test_the_trace_lists_dropped_candidates_with_scores(memories):
    memories.fact("The team stores orders in a Postgres database")
    dropped = memories.fact("Orders ship from the Berlin warehouse")

    def scores(query, texts):
        return [0.05 if "Berlin" in text else 0.9 for text in texts]

    one = RecallConfig(min_items=1)
    result = memories.recaller(reranker=scores, config=one).recall(SCOPE, "orders database")
    stage = next(s for s in result.trace if s.stage == "filter_and_abstain").to_dict()
    assert stage["below_min"] == 1
    assert stage["dropped"][0]["id"] == dropped.fact_id
    assert stage["dropped"][0]["relevance"] == 0.05 and stage["dropped"][0]["channels"]


@pytest.mark.parametrize("budget", [1, 15, 60, 10_000])
def test_packed_context_never_exceeds_the_token_budget(memories, budget):
    for n in range(20):
        memories.fact(f"Deployment pipeline note number {n} about release checks")
    recaller = memories.recaller()

    everything = recaller.recall(SCOPE, "deployment pipeline", max_tokens=10_000)
    result = recaller.recall(SCOPE, "deployment pipeline", max_tokens=budget)
    assert result.tokens_used == sum(item.tokens for item in result.items) <= budget
    assert result.truncated == (len(result.items) < len(everything.items))


def test_items_are_ranked_best_first_and_labelled_in_the_context(memories):
    for n in range(5):
        memories.fact(
            f"Release {n} shipped with the new search page", occurred_at=NOW - timedelta(days=n + 1)
        )

    result = memories.recaller().recall(SCOPE, "search page release")
    assert [item.rank for item in result.items] == list(range(1, len(result.items) + 1))
    scores = [item.score for item in result.items]
    assert scores == sorted(scores, reverse=True)
    lines = result.context.splitlines()
    for item, line in zip(result.items, lines, strict=True):
        assert item.memory.id in line and item.memory.primary_date().date().isoformat() in line


def test_boosts_cannot_overturn_a_clear_relevance_gap():
    config = RecallConfig()
    high = (1 + config.max_boost) / (1 - config.max_boost) * 0.5 + 0.01  # beats any boost on 0.5
    window = TimeWindow(NOW - timedelta(days=7), NOW)
    old = Memory("old", MemoryType.FACT, "old", occurred_at=NOW - timedelta(days=900))
    fresh = Memory("fresh", MemoryType.FACT, "fresh", occurred_at=NOW, evidence_count=10)
    for win in (None, window):
        results = apply_boosts([Scored(fresh, 0.5), Scored(old, high)], NOW, win, config)
        assert [item.memory.id for item in results] == ["old", "fresh"]
        assert all(abs(item.boost) <= config.max_boost for item in results)


def test_fusion_favours_memories_found_by_more_channels():
    a, b = (Memory(i, MemoryType.FACT, i) for i in "ab")
    fused = fuse_rrf({"vector:0": [a, b], "keyword:0": [b], "entity:0": [b]})
    assert [item.memory.id for item in fused] == ["b", "a"]


# Resilience and arguments ------------------------------------------------------------------


def test_keeps_answering_when_the_embedder_fails(memories):
    fact = memories.fact("Backups run nightly at two")

    def broken(texts):
        raise RuntimeError("quota")

    result = memories.recaller(embedder=broken).recall(SCOPE, "nightly backups")
    assert fact.fact_id in ids(result)


def test_keeps_answering_when_the_reranker_fails(memories):
    fact = memories.fact("Backups run nightly at two")
    reranker = MagicMock(side_effect=RuntimeError("ranker offline"))

    result = memories.recaller(reranker=reranker).recall(SCOPE, "nightly backups")
    assert fact.fact_id in ids(result)


@pytest.mark.parametrize(
    "kwargs", [{"depth": "deep"}, {"types": ["fact", "opinion"]}, {"max_tokens": 0}]
)
def test_rejects_invalid_arguments(memories, kwargs):
    with pytest.raises(ValueError):
        memories.recaller().recall(SCOPE, "anything", **kwargs)


def test_results_serialize_to_json(memories):
    memories.fact("Backups run nightly at two", occurred_at=NOW - timedelta(days=2))
    payload = json.loads(json.dumps(memories.recaller().recall(SCOPE, "backups").to_dict()))
    assert payload["items"] and payload["context"]


# Query analysis ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "phrase,start,end",
    [
        ("what did I do yesterday", datetime(2026, 10, 17), datetime(2026, 10, 18)),
        ("notes from last week", datetime(2026, 10, 5), datetime(2026, 10, 12)),
        ("decisions last month", datetime(2026, 9, 1), datetime(2026, 10, 1)),
        ("what changed in 2025", datetime(2025, 1, 1), datetime(2026, 1, 1)),
        ("what did we ship in november", datetime(2025, 11, 1), datetime(2025, 12, 1)),
        ("past 3 days", NOW - timedelta(days=3), NOW),
    ],
)
def test_time_phrases_resolve_to_windows(phrase, start, end):
    assert parse_time_phrase(phrase, NOW) == TimeWindow(start, end)


def test_questions_without_a_time_phrase_get_no_window():
    assert parse_time_phrase("what database do we use", NOW) is None


def test_decomposition_keeps_the_original_question_and_drops_repeats():
    generate = MagicMock(
        return_value='{"sub_queries": ["backend stack", "Backend Stack", "timeout rules"],'
        ' "time_window": {"start": "2026-03-01", "end": "2026-04-01"}}'
    )
    plan = analyze_query("stack and timeouts before launch", NOW, generate=generate)
    assert plan.sub_queries[0] == "stack and timeouts before launch"
    assert sorted(q.lower() for q in plan.sub_queries[1:]) == ["backend stack", "timeout rules"]
    assert plan.window is not None and plan.window.start.month == 3


def test_decompose_false_never_calls_the_llm():
    generate = MagicMock()
    plan = analyze_query("what and why last month?", NOW, decompose=False, generate=generate)
    generate.assert_not_called()
    assert plan.sub_queries == ["what and why last month?"] and plan.window is not None


def test_an_explicit_window_wins_over_phrases_and_the_llm():
    explicit = TimeWindow(datetime(2025, 1, 1), datetime(2025, 2, 1))
    generate = MagicMock(
        return_value='{"sub_queries": [], "time_window": {"start": "2026-01-01", "end": "2026-02-01"}}'
    )
    assert (
        analyze_query("what happened yesterday", NOW, explicit, generate=generate).window
        == explicit
    )


def test_unusable_llm_output_falls_back_to_the_original_question():
    plan = analyze_query("anything", NOW, generate=lambda prompt: "not json")
    assert plan.sub_queries == ["anything"] and plan.window is None
    assert plan.refers_back is False


@pytest.mark.parametrize(
    "question", ["how is the server doing right now?", "what's the latest on X?"]
)
def test_now_and_latest_never_become_a_date_window(question):
    today = '{"sub_queries": [], "time_window": {"start": "2026-10-18", "end": "2026-10-19"}}'
    plan = analyze_query(question, NOW, generate=lambda prompt: today)
    assert plan.window is None and plan.window_source is None


def test_a_past_llm_window_is_still_used():
    past = '{"sub_queries": [], "time_window": {"start": "2026-09-01", "end": "2026-09-08"}}'
    plan = analyze_query("what did we decide before the launch?", NOW, generate=lambda p: past)
    assert plan.window_source == "llm" and plan.window.start.day == 1


def test_back_references_and_abbreviations_add_queries():
    reply = (
        '{"sub_queries": ["problems the user asked about", "artificial intelligence issues"],'
        ' "time_window": null, "refers_back": true}'
    )
    plan = analyze_query("how are those AI issues being tackled?", NOW, generate=lambda p: reply)
    assert plan.refers_back is True
    assert "artificial intelligence issues" in plan.sub_queries


@pytest.mark.parametrize("value", ["false", '"yes"', "null"])
def test_refers_back_is_false_unless_the_llm_says_true(value):
    reply = f'{{"sub_queries": [], "time_window": null, "refers_back": {value}}}'
    assert analyze_query("anything", NOW, generate=lambda p: reply).refers_back is False


def test_user_facts_get_the_request_boost_only_for_back_references():
    config = RecallConfig()
    user = Memory("user", MemoryType.FACT, "asked", occurred_at=NOW, speaker=Speaker.USER)
    other = Memory("other", MemoryType.FACT, "said", occurred_at=NOW, speaker=Speaker.ASSISTANT)
    scored = [Scored(user, 0.5), Scored(other, 0.5)]

    plain = {s.memory.id: s.boost for s in apply_boosts(scored, NOW, None, config)}
    back = {s.memory.id: s.boost for s in apply_boosts(scored, NOW, None, config, refers_back=True)}
    assert back["user"] == pytest.approx(plain["user"] + config.user_request_boost)
    assert back["other"] == plain["other"]


# Agent tools -------------------------------------------------------------------------------


def test_tools_never_expose_scope_arguments(memories):
    tools = make_recall_tool_functions(memories.recaller(), SCOPE)
    for function in tools.values():
        params = set(inspect.signature(function).parameters)
        assert not params & {"user_id", "project_id", "session_id", "scope"}


def test_search_memory_accepts_a_date_range(memories):
    inside = memories.fact(
        "Shipped dark mode", occurred_at=datetime(2026, 1, 15, tzinfo=timezone.utc)
    )
    tools = make_recall_tool_functions(memories.recaller(), SCOPE)

    result = tools["search_memory"]("dark mode", time_range="2026-01-01/2026-01-31")
    assert result["window"]["start"].startswith("2026-01-01")
    assert result["window"]["end"].startswith("2026-02-01")  # the end date is inclusive
    assert inside.fact_id in [item["id"] for item in result["items"]]


def test_search_memory_reports_an_unusable_time_range(memories):
    tools = make_recall_tool_functions(memories.recaller(), SCOPE)
    result = tools["search_memory"]("anything", time_range="sometime")
    assert result["window"] is None and result["warnings"]


def test_get_episode_returns_the_original_round_only_to_its_owner(memories):
    memories.fact("User wants nightly backups", episode_id="round-7")
    mine = make_recall_tool_functions(memories.recaller(), SCOPE)
    theirs = make_recall_tool_functions(
        memories.recaller(), Scope("other_user", "project_a", "session_1")
    )

    episode = mine["get_episode"]("round-7")
    assert "nightly backups" in episode["messages"][0]["text"]
    assert theirs["get_episode"]("round-7")["error"] == "not_found"
    # The ids recall prints lead to the round too.
    (fact_id,) = memories.store.retain_store.facts
    assert mine["get_episode"](fact_id) == episode
    assert theirs["get_episode"](fact_id)["error"] == "not_found"


def test_observations_lead_back_to_their_supporting_facts(memories):
    facts = [
        memories.fact("Alice reviews every schema change"),
        memories.fact("Alice owns the migration tooling"),
    ]
    observation = memories.observation("Alice is the database migration owner", facts)
    tools = make_recall_tool_functions(memories.recaller(), SCOPE)

    result = tools["search_memory"]("who owns database migrations?")
    assert observation.observation_id in [item["id"] for item in result["items"]]
    supporting = tools["get_supporting"](observation.observation_id)["facts"]
    assert sorted(f["id"] for f in supporting) == sorted(f.fact_id for f in facts)

    stranger = make_recall_tool_functions(memories.recaller(), Scope("other_user"))
    assert stranger["get_supporting"](observation.observation_id)["facts"] == []


def test_adk_tool_wrappers_build():
    from recall import make_recall_tools

    tools = make_recall_tools(Memories().recaller(), SCOPE)
    assert {tool.name for tool in tools} == {"search_memory", "get_episode", "get_supporting"}


@pytest.mark.parametrize(
    "question,expected",
    [
        # Third-person questions about what someone said or did need a pointing word.
        ("How did Melanie's son handle the accident?", False),
        ("What did Caroline research?", False),
        ("What did Caroline do this year?", False),
        ("What did Melanie paint that summer?", False),
        ("When did Caroline go to the LGBTQ support group?", False),
        ("What did Caroline say about the book we discussed?", True),
        ("What did Melanie think of that painting?", True),
        # Agent requests and first/second-person questions keep the model's judgement.
        ("Restart the database server", True),
        ("Check the status of the server from yesterday", True),
        ("Restart that database server.", True),
        ("Which movie did we pick?", True),
        ("Book the hotel I mentioned earlier.", True),
        ("What is the status of the server?", True),
    ],
)
def test_a_back_reference_needs_a_word_that_points_at_earlier_talk(question, expected):
    reply = '{"sub_queries": [], "time_window": null, "refers_back": true}'
    plan = analyze_query(question, NOW, generate=lambda p: reply)
    assert plan.refers_back is expected
    # The plan decides the user-request boost and the said penalty.
    request = Memory("u", MemoryType.FACT, "The user said: restart psql-001", speaker=Speaker.USER)
    said = Memory("s", MemoryType.FACT, "Melanie said: Absolutely! So glad we can always be there.")
    scored = [Scored(request, 0.5), Scored(said, 0.5)]
    boosts = {
        s.memory.id: s.boost
        for s in apply_boosts(scored, NOW, None, RecallConfig(), refers_back=plan.refers_back)
    }
    assert (boosts["u"] > 0) is expected and (boosts["s"] < 0) is not expected


@pytest.mark.parametrize(
    "question",
    ["What did Caroline do this year?", "Restart the database server", "How is Melanie?"],
)
def test_a_back_reference_still_needs_the_model_to_flag_it(question):
    reply = '{"sub_queries": [], "time_window": null, "refers_back": false}'
    assert analyze_query(question, NOW, generate=lambda p: reply).refers_back is False


def test_period_phrases_do_not_point_back():
    assert not points_back("What did Caroline do this year?")
    assert not points_back("Where did Melanie camp that summer?")
    assert points_back("What did Caroline say about this?")
    assert points_back("What did Caroline say about this book?")


def test_query_analysis_retries_a_rate_limit(monkeypatch):
    monkeypatch.setattr("shared.llm.time.sleep", lambda _: None)
    replies = iter([RuntimeError("429 RESOURCE_EXHAUSTED"), '{"sub_queries": ["x"]}'])

    def generate(prompt):
        reply = next(replies)
        if isinstance(reply, Exception):
            raise reply
        return reply

    plan = analyze_query("what did Caroline research?", NOW, generate=generate, strict=True)
    assert plan.sub_queries[-1] == "x"


@pytest.mark.parametrize(
    "error,retry",
    [
        ("429 RESOURCE_EXHAUSTED. Resource exhausted.", True),
        ("504 DEADLINE_EXCEEDED. Deadline expired before operation could complete.", True),
        ("503 UNAVAILABLE. The service is currently unavailable.", True),
        ("400 INVALID_ARGUMENT. Request contains an invalid argument.", False),
        ("403 PERMISSION_DENIED.", False),
        # Digits or status words inside the details don't count.
        ("400 INVALID_ARGUMENT. Field max_tokens=1504 is out of range.", False),
        ("400 INVALID_ARGUMENT. Model UNAVAILABLE for this region; retry with 503 later.", False),
        ("RESOURCE_EXHAUSTED: quota", True),
        ("storage unavailable 504", False),
    ],
)
def test_only_temporary_provider_errors_are_retried(error, retry):
    from shared.llm import is_rate_limited

    assert is_rate_limited(RuntimeError(error)) is retry


@pytest.mark.parametrize("code,retry", [(429, True), (503, True), (504, True), (400, False)])
def test_retries_are_decided_by_the_genai_status_code(code, retry):
    from google.genai import errors

    from shared.llm import is_rate_limited

    error = errors.APIError(code, {"error": {"code": code, "message": "x 1504 504 429"}})
    assert is_rate_limited(error) is retry


def test_query_analysis_retries_a_deadline_error_only_once(monkeypatch):
    sleeps, calls = [], []
    monkeypatch.setattr("shared.llm.time.sleep", sleeps.append)

    def generate(prompt):
        calls.append(prompt)
        raise RuntimeError("504 DEADLINE_EXCEEDED. Deadline expired.")

    plan = analyze_query("what did Caroline research?", NOW, generate=generate)
    assert len(calls) == 2 and sleeps == [3]
    assert plan.sub_queries == ["what did Caroline research?"] and not plan.llm_used


def test_query_analysis_does_not_retry_a_bad_request(monkeypatch):
    monkeypatch.setattr("shared.llm.time.sleep", lambda _: pytest.fail("slept"))
    calls = []

    def generate(prompt):
        calls.append(prompt)
        raise RuntimeError("400 INVALID_ARGUMENT. max_output_tokens 1504 too small")

    analyze_query("what did Caroline research?", NOW, generate=generate)
    assert len(calls) == 1


# Evidence first ----------------------------------------------------------------------------

STATEMENT = "The user has actually used a citrus fruit in a cocktail recipe."
CITRUS = (
    '{"sub_queries": [], "time_window": null, "list": true, "answer_statements": '
    f'["{STATEMENT}"]}}'
)
NO_EVIDENCE = RecallConfig(min_evidence=None)


def citrus_pool(memories, calls=None, broken=False):
    """Topical facts the reranker likes for the question, and two answer facts it scores
    under the floor there but high against the answer statement."""
    for n in range(12):
        memories.fact(f"The user asked for cocktail idea {n}")
    lime = memories.fact("The user made a daiquiri cocktail with fresh lime juice")
    lemon = memories.fact("The user made a sangria cocktail with lemon slices")

    def rerank(query, texts):
        citrus = ["lime" in t or "lemon" in t for t in texts]
        if query == STATEMENT:
            if calls is not None:
                calls.append(list(texts))
            if broken:
                raise RuntimeError("ranker unavailable")
            return [0.6 if c else 0.05 for c in citrus]
        return [0.09 if c else 0.3 for c in citrus]

    return lime, lemon, rerank


def test_answer_evidence_under_the_floor_is_kept_first(memories):
    lime, lemon, rerank = citrus_pool(memories)
    plain = memories.recaller(reranker=rerank, generate=lambda p: CITRUS, config=NO_EVIDENCE)
    assert not {lime.fact_id, lemon.fact_id} & set(ids(plain.recall(SCOPE, "cocktail")))

    result = memories.recaller(reranker=rerank, generate=lambda p: CITRUS).recall(SCOPE, "cocktail")
    facts = [i.memory.id for i in result.items if i.memory.type == MemoryType.FACT]
    assert set(facts[:2]) == {lime.fact_id, lemon.fact_id}
    # Nothing the normal selection kept is dropped: the evidence is added on top.
    assert len(facts) == RecallConfig().max_items + 2
    stage = next(s for s in result.trace if s.stage == "filter_and_abstain")
    assert len(stage.detail["evidence_first"]["added"]) == 2
    scored = next(s for s in result.trace if s.stage == "score_evidence")
    assert scored.detail["top"][0][1] == 0.6


def test_without_statements_or_reranker_the_selection_is_unchanged(memories):
    calls = []
    lime, _, rerank = citrus_pool(memories, calls)
    no_statements = '{"sub_queries": [], "time_window": null, "list": true}'
    result = memories.recaller(reranker=rerank, generate=lambda p: no_statements).recall(
        SCOPE, "cocktail"
    )
    assert not calls and all(s.stage != "score_evidence" for s in result.trace)
    assert lime.fact_id not in ids(result)
    unranked = memories.recaller(generate=lambda p: CITRUS).recall(SCOPE, "cocktail")
    assert all(s.stage != "score_evidence" for s in unranked.trace)


def test_failing_evidence_scoring_falls_back_to_the_normal_selection(memories):
    lime, _, rerank = citrus_pool(memories, broken=True)
    result = memories.recaller(reranker=rerank, generate=lambda p: CITRUS).recall(SCOPE, "cocktail")
    assert lime.fact_id not in ids(result)
    with pytest.raises(RuntimeError):
        memories.recaller(reranker=rerank, generate=lambda p: CITRUS, strict=True).recall(
            SCOPE, "cocktail"
        )


def test_answer_statements_are_parsed_and_skipped_for_back_references():
    plan = analyze_query("How many citrus fruits have I used?", NOW, generate=lambda p: CITRUS)
    assert plan.answer_statements == [
        "The user has actually used a citrus fruit in a cocktail recipe."
    ]
    back = '{"sub_queries": [], "refers_back": true, "answer_statements": ["x"]}'
    plan = analyze_query("what did you say about that?", NOW, generate=lambda p: back)
    assert plan.refers_back and plan.answer_statements == []


def test_list_questions_are_flagged_by_query_analysis():
    reply = '{"sub_queries": [], "time_window": null, "refers_back": false, "list": true}'
    assert analyze_query(
        "What events has Caroline attended?", NOW, generate=lambda p: reply
    ).wants_list
    reply = '{"sub_queries": [], "time_window": null, "refers_back": false}'
    assert not analyze_query("Where is Caroline from?", NOW, generate=lambda p: reply).wants_list


def test_a_persons_verbatim_turn_ranks_below_facts_unless_the_question_refers_back():
    said = Memory(
        "s", MemoryType.FACT, "Melanie said: Absolutely! So glad we can always be there.",
        occurred_at=NOW,
    )  # fmt: skip
    request = Memory("u", MemoryType.FACT, "The user said: restart psql-001", occurred_at=NOW)
    scored = [Scored(said, 0.6), Scored(request, 0.6)]
    plain = {s.memory.id: s.boost for s in apply_boosts(scored, NOW, None, RecallConfig())}
    back = {
        s.memory.id: s.boost
        for s in apply_boosts(scored, NOW, None, RecallConfig(), refers_back=True)
    }
    assert plain["s"] < plain["u"]
    assert back["s"] >= plain["u"]


def test_an_original_message_matching_the_question_is_quoted_after_the_facts(memories):
    # The fact keeps the gist; the detail asked about lives only in the original message.
    retainer = Retainer(
        store=memories.retain_store,
        extractor=ScriptedExtractor(
            {"text": "John got promoted to assistant manager", "evidence": "promotion"}
        ),
        entity_resolver=ExactResolver(),
        embedder=embed,
        linker=NoLinks(),
        clock=lambda: NOW,
    )
    said = "The promotion was hard: the worst hurdle was self-doubt."
    retainer.retain_turn(SCOPE, "How did the promotion go?", said, episode_id="round-1")
    assert all(d.embedding for d in memories.retain_store.documents.values())

    def scores(query, texts):
        return [0.9 if "self-doubt" in t else 0.6 if "promoted" in t else 0.0 for t in texts]

    recaller = memories.recaller(reranker=scores)
    result = recaller.recall(SCOPE, "What hurdle did John face in his promotion?")
    types = [item.memory.type for item in result.items]
    assert types[0] == MemoryType.FACT and MemoryType.MESSAGE in types
    assert any("self-doubt" in i.memory.text for i in result.items if i.memory.type == "message")
    assert "(message" in result.context
    # Quotes come after the facts, under their own heading.
    heading = result.context.index("Original wording")
    assert heading > result.context.index("(fact") and heading < result.context.index("(message")
    assert result.context.count("Original wording") == 1

    # A list question gets no quotes: it needs every matching fact, not exact wording.
    lister = memories.recaller(
        reranker=scores,
        generate=lambda prompt: '{"sub_queries": [], "time_window": null, "list": true}',
    )
    listed = lister.recall(SCOPE, "What hurdles did John face in his promotion?")
    assert listed.items and all(i.memory.type != MemoryType.MESSAGE for i in listed.items)

    when = recaller.recall(SCOPE, "When was John promoted?")
    assert all(i.memory.type != MemoryType.MESSAGE for i in when.items)
    tool = recaller.recall(SCOPE, "What hurdle did John face?", depth="mid")
    assert all(i.memory.type != MemoryType.MESSAGE for i in tool.items)
    off = memories.recaller(reranker=scores, config=RecallConfig(quote_messages=0))
    plain = off.recall(SCOPE, "What hurdle did John face in his promotion?")
    assert all(i.memory.type != MemoryType.MESSAGE for i in plain.items)


def test_said_on_day_reads_the_exact_day_a_question_names():
    assert said_on_day("What news did Maria share on 16 June, 2023?") == date(2023, 6, 16)
    assert said_on_day("Who did Maria have dinner with on May 3, 2023?") == date(2023, 5, 3)
    assert said_on_day("What painting did she show on October 13th 2023?") == date(2023, 10, 13)
    assert said_on_day("What happened in June 2023?") is None
    assert said_on_day("When did she move on 31 February, 2023?") is None


def test_a_question_about_a_named_day_quotes_only_that_days_messages(memories):
    retainer = Retainer(
        store=memories.retain_store,
        extractor=ScriptedExtractor({"text": "Maria shared some news", "evidence": "news"}),
        entity_resolver=ExactResolver(),
        embedder=embed,
        linker=NoLinks(),
        clock=lambda: NOW,
    )
    early, late = (
        datetime(2023, 6, 9, 18, tzinfo=timezone.utc),
        datetime(2023, 6, 16, 19, tzinfo=timezone.utc),
    )
    retainer.retain_turn(
        SCOPE, "Any news?", "Great news: I adopted a puppy!", timestamp=early, episode_id="r1"
    )
    retainer.retain_turn(
        SCOPE, "Any news?", "Great news: I joined a gym!", timestamp=late, episode_id="r2"
    )

    def scores(query, texts):
        return [
            0.9 if "puppy" in t else 0.7 if "gym" in t else 0.6 if "news" in t else 0.0
            for t in texts
        ]

    recaller = memories.recaller(reranker=scores)
    dated = recaller.recall(SCOPE, "What great news did Maria share on 16 June, 2023?")
    quoted = [i.memory.text for i in dated.items if i.memory.type == MemoryType.MESSAGE]
    assert any("gym" in t for t in quoted) and not any("puppy" in t for t in quoted)

    undated = recaller.recall(SCOPE, "What great news did Maria share?")
    assert any(
        "puppy" in i.memory.text for i in undated.items if i.memory.type == MemoryType.MESSAGE
    )
