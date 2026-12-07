# Reflect: maintenance and integration

Reflect maintains one user's stored facts and macro memories. A caller explicitly runs it
after new facts, at session end, or on a schedule. It reads and computes changes in memory,
then writes one atomic batch:

1. **Consolidate and resolve.** It merges redundant facts and settles state changes. Conflicts
   it cannot settle are flagged.
2. **Synthesize** macro memories from clusters of linked facts.
3. **Re-rank and re-tier** every fact and macro (hot, warm, archived, purged).

`tests/test_reflect.py` covers the stages with an in-memory store and recording database
connections. `tests/test_tiered_integration.py` covers Recall's use of merged facts, macros,
tiers, and access updates. These tests do not establish live AlloyDB or model quality.

## Enable maintenance

`build_memory_system(..., reflect=True)` enables Reflect in `finish_session(scope)` and
`maintain(scope)`. The default is `reflect=False`: those methods build Retain observations
but skip the Reflect pass. The interactive application, developer runner, and MCP server
use that default. There is no automatic scheduler or new-fact callback.

Recall's integration is separate from this switch. The application always supplies a
Reflect store to Recall, so Recall uses existing tiers and macros and records accesses
even when background maintenance is disabled. Direct callers can also construct a
`Reflector` and invoke `reflect(user_id, trigger)` themselves; the trigger labels the result
and does not schedule work. See [candidate integration](CANDIDATE.md) and [MCP](MCP.md).

## Pipeline

```
Reflector.reflect(user_id, trigger)            trigger: new_facts | session_end | scheduled
  read      user_facts, fact_states, links_among, entity_rows, user_macros
  1 find_candidates   similar links >= 0.85, same subject entity + category, same domain
    judge(...)        injected callable labels each group: distinct / redundant / state_change / conflict
    resolve           code applies the verdict (the model never picks the winner)
  2 rank_score / next_tier / apply_hot_cap     facts; purged facts leave the view
  3 build_clusters    temporal + causal + strong semantic links, shared subject/object entities
    MacroWriter       LLM title + summary, only when the cluster's evidence changed
    Embedder          embed(title + summary) for every regenerated macro
    rank_score / next_tier / apply_hot_cap     macros, same lifecycle
  write     ReflectStore.write_reflect(ReflectBatch)   one transaction
Reflector.forget(scope, fact_ids)              explicit delete: purge now, drop dependent macros
ReflectStore.record_access(...)                called by Recall; archived hit -> promoted back
Recall retrieval                              recall/ owns search, ranking, and packing
```

## Reading guide

Start with the pipeline and its records, then follow the stage you need:

| File | What to read for |
| --- | --- |
| `reflect/pipeline.py` | `Reflector.reflect` orders the stages; `forget` explicitly purges facts and dependent macros. |
| `reflect/models.py` | `FactState` holds lifecycle metadata alongside Retain's `MemoryFact`; `ReflectBatch` groups writes. |
| `reflect/consolidation.py` | Candidate selection, model judgments, and deterministic conflict resolution. |
| `reflect/macros.py` | Clustering, matching existing macros, and synthesizing changed narratives. |
| `reflect/tiers.py` | Scores, tier transitions, the hot cap, and promotion after a Recall hit. |
| `reflect/store.py` | Persistence contract, in-memory reference store, and AlloyDB transactions. |
| `reflect/graph.py`, `reflect/generation.py` | Shared graph traversal, timestamp formatting, and model-output validation. |
| `sql/005_reflect_schema.sql` | Lifecycle columns, conflict reviews, and macro storage. |
| `tiered_memory.py`, `recall/` | Application wiring and the retrieval side of the maintenance cycle. |

## Model adapters

Reflect does not select a model or depend on a provider SDK. `Reflector` accepts a conflict
judge callable, a `MacroWriter`, and an `Embedder`. The AlloyDB factory wraps a caller-provided
`generate(prompt, response_schema)` function with `LLMConflictJudge` and `LLMMacroWriter`.
The function returns a parsed JSON object; its adapter owns SDK calls, model selection,
authentication and retries. Stages still need to validate the output against their schema.
`shared.llm.GeminiStructuredGenerator` is the adapter used by `build_memory_system`.

```python
reflector = build_reflector(
    get_db_connection,
    embedder=embed_texts,  # texts -> vectors; must match the schema's 768 dimensions
    generate=generate_json,  # (prompt, response_schema) -> parsed JSON object
)
```

These adapters can wrap any compatible model or offline fake. Both LLM stages validate the
returned JSON before using it: a malformed answer, an unknown verdict or a fact outside its group
raises, and the pass writes nothing.

## Recall integration

Reflect owns background scoring and tier transitions. The integrated `recall/` path searches
`memory_facts` and `macro_memories`, enforces visibility, and hides consolidated originals.
Macros use the existing `mental_model` channel and expose their supporting facts. The original
codelab's `hybrid_retriever.py` remains a separate demonstration path.

Recall searches hot, warm, then archived rows. With a reranker it can stop once enough hits
pass the score floor; without one it searches all tiers. After packing the final context it
calls `ReflectStore.record_access` synchronously for returned facts and macros. Conflict
markers and confidence accompany retrieved facts, but both sides need not fit the budget.

## Per-row fields (`memory_facts`, and the same columns on `macro_memories`)

| Field | Meaning |
| --- | --- |
| `access_count`, `last_accessed_at` | Bumped by Recall for every row it returns (`record_access`). |
| `rank_score` | `confidence * (log1p(access) * decay(last access) + 0.5 * log1p(evidence - 1) + decay(age))`. Half-lives are 14 days for access and 3 days for freshness. |
| `tier` | `hot` / `warm` / `archived`. A purged row is deleted, not marked. |
| `confidence` | 1.0 by default. It is halved for each side of an unresolved conflict. |
| `consolidated_into` | Set on a redundant original. Points to the merged fact. |
| `conflicts_with` | The other side(s) of an unresolved conflict. |
| `valid_from`, `valid_to`, `superseded_by` | Already on the table from Retain. A state change closes the old fact. |

**"Top of the table" is an index, not physical row order:** `(user_id, tier, rank_score DESC)`.

## Tiers

| Tier | Searched | Enter | Leave |
| --- | --- | --- | --- |
| Hot | every recall | score >= 1.0 (new facts start at 1.0) | score < 0.6, or pushed out by the cap of 200 per user |
| Warm | only when hot is weak | demoted from hot | score >= 1.0 -> hot; score < 0.2 **and** no hit for 30 days -> archived |
| Archived | last fallback | cold warm rows, superseded or merged facts, closed macros | a hit promotes it now; score >= 0.35 -> warm; 365 days dormant -> purged |
| Purged | never | long dormancy or `forget()` | row deleted; links and entity rows cascade |

The search column describes the tier order; early stopping requires a reranker. The hot cap
is applied separately to a user's facts and macros during maintenance.

- **Hysteresis:** a row is promoted at 1.0 but demoted only below 0.6. A score between the two
  keeps the current tier, so rows don't bounce between tiers.
- **Small tables:** `TierConfig(use_warm=False)` keeps only hot and archived. Turn warm on later
  without a migration.
- **History and merged originals never take hot slots.** These are superseded facts, closed
  macros and `consolidated_into` rows. They go straight to archived.

## Redundancy and conflicts

Candidates are groups of facts that meet all of these:

- current
- not consolidated
- in the same visibility domain
- with the same subject entity and the same category (the "attribute")
- joined by Retain's `similar` links at >= 0.85

The LLM judge labels each group. The code decides everything else:

| Verdict | Write |
| --- | --- |
| `redundant` | Writes one merged fact (the LLM provides its text). It sums `access_count` and `evidence_count`, keeps the earliest `valid_from` and copies the entity rows. The originals get `consolidated_into` and are archived, with a `consolidated_into` link. |
| `state_change` | The newer `valid_from` wins. The old fact gets `valid_to = new.valid_from` and `superseded_by = new`, plus a `supersedes` link. The old fact is kept for history. |
| `conflict` | Keeps both facts. Sets `conflicts_with` on each, multiplies confidence by 0.5, adds a `conflicts_with` link and queues a row in `memory_conflict_reviews`. Recall carries conflict markers on the facts it retrieves. |
| `distinct` | Nothing is written. |

The judge's output is untrusted. A judgment that names facts outside a candidate group fails
the whole pass. A `state_change` whose facts share one `valid_from` is downgraded to
`conflict`, because there is no time order to pick a winner from. A pair that is already
flagged is not judged again.

## Macro memories

Reflect synthesizes `macro_memories` during maintenance. Recall searches their embeddings
and title/summary text alongside facts. A matching macro supplies precomputed context;
generating a tailored answer can still require an LLM.

| Field | Source |
| --- | --- |
| `macro_id` | `stable_id("macro", user, visibility, *fact_ids)` at creation. It is kept across versions. |
| `macro_title`, `macro_summary` | `MacroWriter` (LLM) |
| `macro_embedding` | `embed(title + "\n" + summary)`. It is regenerated on every new version. |
| `supporting_fact_ids` | every fact in the cluster (all from/to endpoints used) |
| `primary_entity_ids` | subject/object entities that joined the cluster |
| `causal_chain_ids` | maximal cause -> effect paths over `caused_by` links |
| `temporal_span` | min/max time of the facts touching a temporal link (all facts if none do) |
| `version` | 1 for a new macro, +1 when the cluster's evidence set changes |
| `access_count`, `last_accessed_at`, `rank_score`, `tier` | same lifecycle as facts |

Rules:

- **Clusters.** A cluster is a connected component of at least 3 facts. Facts join through
  temporal links (`near_in_time`, `supersedes`), `caused_by` links, `similar` links at >= 0.8,
  and shared subject/object entities.
- **Hub entities are ignored.** Any entity on more than 25 facts (for example "user") is left
  out, or it would merge everything into one cluster.
- **Superseded facts stay in a cluster.** The history is the story: "2 hours" ->
  DuckDB -> "10 minutes".
- **A cluster never spans visibility domains.** A macro is therefore readable exactly where all
  of its evidence is readable.
- **Matching.** A cluster maps to the existing macro it overlaps most, with Jaccard >= 0.5.
- **Regeneration.** A macro is regenerated only when its evidence set changed. A macro whose
  cluster dissolved is closed (`valid_to`) and archived.
- **Example.** The tested DuckDB story: S1 "takes 2 hours", S3 "DuckDB replaces
  Pandas", S4 "now under 10 minutes". S4 is `caused_by` S3, and S4 `supersedes` S1. Together
  they produce one macro with causal chain `(S3, S4)` and span S1..S4.

### Relation to `observations`

Retain's `observations` are single-entity summaries. Macros are multi-fact narratives across
sessions, built from link paths. Both stay for now; observations can later become macros with
one entity.

## Trade-offs

- Synthesis moves work to maintenance, but macros are only as fresh as the last pass.
- Access counters influence future tiers. The hot cap limits stored hot rows after a pass;
  it does not establish a bound on retrieval cost or latency.
- Conflict resolution retains history. Lifecycle purging and explicit `forget` requests
  can still delete those facts.
- The thresholds (0.85 similarity, 1.0 / 0.6 hysteresis, 30 / 365 days) need tuning on real
  traffic. Integrated benchmark results do not isolate the effect of Reflect.

## Implementation notes

Constraints to preserve when changing the pipeline:

- **`ReflectBatch.user_id`.** The batch names the user the pass ran for. The AlloyDB store takes
  its advisory lock on it and rejects any fact, macro or review of another user.
- **Recall's counters win.** `write_reflect` never overwrites `access_count` or
  `last_accessed_at` of existing facts or macros, so hits recorded during a pass are kept.
  (A tier promoted by such a hit can still be overwritten by the pass; the next hit fixes it.)
- **Merged facts stand in for their originals in clusters.** Links and entity rows on a
  consolidated original are redirected to its merged fact, so a merge does not break a story:
  in the DuckDB example the causal chain becomes (merged, S4).
- **Facts are tiered before macros are built,** so no macro is built on a fact purged in the
  same pass.
- **A macro's `updated_at` changes only when it is regenerated.** It is the macro's freshness
  clock, so an unchanged macro keeps cooling. A rewrite without an embedding keeps the stored
  one, so `user_macros` does not read vectors.
- **`user_facts` skips embeddings.** Reflect finds candidates through links, so it never needs
  the 768-float column for a whole user.
- **A judgment that reuses a fact is skipped** (the first wins) instead of failing the pass.
  A fact with several subject entities joins only one candidate group.
- **`forget()` also purges merged facts built from a forgotten fact,** since they carry its
  text.
- **A closed macro whose exact evidence set comes back is reopened** under the same `macro_id`
  without a model call.

## Open questions

- Should Retain's `VISIBLE_SQL` hide `consolidated_into` rows, so that the supersede
  classifier targets only the merged fact?
- Should `forget()` also delete the source `documents` rows behind a fact (right-to-erasure),
  not only the fact?
- Should clusters that cross domains produce a macro at the narrowest visibility, instead of
  being split?

## Remaining limitations

- Live AlloyDB and model-quality validation are separate from offline tests. See
  [validation](VALIDATION.md) for the repository's evidence and limits.
- The write transaction serializes batches for one user, but source reads and model calls
  happen before that lock. Callers should serialize maintenance for each user.
- `--reflect-only` currently uses the default `reflect=False` system, so it builds observations
  without running Reflect. Enable maintenance through the Python API until that CLI bug is fixed.
- The in-memory reference store does not perform all the AlloyDB store's ownership checks
  for merged facts and conflict reviews. Store-validation parity is a separate fix.
