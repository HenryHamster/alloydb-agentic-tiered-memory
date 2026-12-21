# AlloyDB agentic tiered memory

Python and SQL source extracted from Google's [How to build long-term AI agent memory with AlloyDB AI](https://codelabs.developers.google.com/alloydb-agentic-tiered-memory) codelab, organized as an installable repository. The original filenames and memory algorithm are retained so you can follow the tutorial directly.

The agent combines recent turns and rolling summaries in Memorystore for Valkey with durable entities and episodic memories in AlloyDB. It extracts facts in a background thread, retrieves them with hybrid search, and optionally integrates with Google ADK.

## Results

On a long LoCoMo conversation (`conv-26`: 19 sessions, 419 turns, 152 questions in categories 1-4), the tiered memory answers **103/152 (67.8%)** correctly and the original codelab answers **37/152 (24.3%)**. That is a gap of +43 points (95% CI +34 to +53), and the tiered memory is ahead in every category. It also costs less than half as much per question ($0.017 vs $0.039) and has a lower median answer time (9.4 s vs 15.4 s).

![LoCoMo correct answers by category](experiments/locomo-001/figures/accuracy_by_category.png)

The original keeps one description per named entity and overwrites it on each mention. After 419 turns that leaves 30 entities, about 4.9 KB in total, so most events never reach its memory. These results come from one conversation, scored with Mem0's judge prompt on Gemini 3.5 Flash, and can't be compared with published LoCoMo scores. Setup, all numbers, failure causes and limits: [experiments/locomo-001](experiments/locomo-001/README.md).

## Install

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/). Cloud execution also requires the Google Cloud CLI, AlloyDB, Memorystore for Valkey, Vertex AI access, and connectivity to both private database endpoints.

```bash
git clone https://github.com/HenryHamster/alloydb-agentic-tiered-memory.git
cd alloydb-agentic-tiered-memory
uv sync --extra adk --extra dev
```

Alternatively, create a virtual environment and run `python -m pip install -r requirements.txt`. Development tools are available through `python -m pip install -e '.[adk,dev]'`.

## Use it from your agents

Run the memory as an always-on local service, with AlloyDB Omni in Docker, and connect Claude Code and Hermes Agent to it. Turns are saved automatically after every reply. Recall is a tool the agent calls with a search it writes itself. Agents that name the same memory share it.

```bash
scripts/install-server.sh --project <gcp-project> --key key.json                          # once, on the server
node scripts/connect.mjs --url http://<server>:8765 --token <token> --project ~/my-repo   # each Claude Code project
python3 scripts/connect-hermes.py --url http://<server>:8765 --token <token>              # Hermes
```

Details, the tool arguments and other MCP clients: [docs/MCP.md](docs/MCP.md).

## Run your own questions

Use the [developer runner](docs/DEV_RUNNER.md) to start the shared VM/AlloyDB, run one question or a fixture file from your current checkout, and stop them afterward. It supports cached/replay/fresh execution, isolated memory snapshots, token/latency receipts and local scoring. One-time VM/IAM setup is documented in that guide.

## Configure and run

The integrated candidate uses Retain, Recall, Reflect and a Valkey session window:

```bash
# Apply sql/004_retain_schema.sql and sql/005_reflect_schema.sql first.
uv run python -m tiered_memory --user alice --project demo --session session-1
```

Use `build_memory_system` for application wiring, or pass the result as
`memory_system=` to `run_agent_turn` / `ADKTieredMemoryProvider`. Call
`finish_session(scope)` at each completed session to build observations. Pass
`reflect=True` to `build_memory_system` to also run Reflect at session boundaries;
background Reflect maintenance is off by default. `maintain(scope)` is the explicit
scheduled-maintenance entry point and respects the same setting. Recall still uses
Reflect's stored tiers, macros, and access metadata with maintenance disabled.
`system.tools(scope)` exposes native ADK memory tools. The interactive entry point
uses ambient recalled context. See [candidate integration and benchmark](docs/CANDIDATE.md).

The original codelab demonstrations remain available below.

1. Provision the cloud resources using [the setup guide](docs/SETUP.md). Existing shared infrastructure can be reused; authentication and environment variables are specific to each developer.
2. Copy `.env.example` to `.env` and fill in the project, endpoint, and IAM user values. Python reads exported environment variables; it does not load `.env` automatically.
3. Apply the [SQL files](sql/README.md) in order in AlloyDB Studio.
4. Authenticate and run from the VM or another host with access to the private endpoints:

```bash
gcloud auth application-default login
set -a
source .env
set +a
export GOOGLE_CLOUD_PROJECT="$PROJECT_ID"
export GOOGLE_CLOUD_LOCATION="$GENAI_LOCATION"

# Codelab's five-turn, two-session memory demonstration
uv run python test_memory_system.py

# Optional Google ADK demonstration
uv run --extra adk python test_adk_agent.py
```

The two `test_*.py` files are **live integration demonstrations** that call cloud services and write sample memories. The ADK terminal tool is a mock that returns a string. The local test suite and CI run only `tests/` and do not invoke these demos.

## Repository map

| Files | Purpose |
| --- | --- |
| `db_clients.py` | IAM-authenticated AlloyDB and Valkey connections |
| `valkey_buffer.py` | Sliding window of recent turns with summarize-before-trim |
| `async_worker.py` | Background fact extraction and upserts |
| `retain/` | Retain pipeline: facts, entities, links, observations; see [Retain notes](docs/RETAIN_NOTES.md) |
| `reflect/` | Reflect: tiers, redundancy/conflicts, macro memories; see [Reflect notes](docs/REFLECT_NOTES.md) |
| `shared/chunking.py` | Lossless length-bounded text chunking |
| `shared/llm.py` | Gemini calls with retry and backoff, used by every stage |
| `shared/pg.py` | AlloyDB connection and transaction handling shared by the stores |
| `hybrid_retriever.py` | Query decomposition and hybrid retrieval |
| `recall/` | Recall read path and its agent tools; see [Recall notes](docs/RECALL_NOTES.md) |
| `bench/` | LongMemEval harness for Recall; see [benchmarks](docs/BENCHMARKS.md) |
| `experiments/` | Recorded benchmark runs: setup, results, figures and the scripts used |
| `agent_orchestrator.py` | Prompt construction and agent turn loop |
| `enterprise_engine.py` | Tool permission evaluation and memory compaction |
| `adk_*.py` | ADK ambient context, archive search tool, and guardrail callback |
| `test_memory_system.py`, `test_adk_agent.py` | Original cloud demonstrations |
| `cleanup_memory_system.py` | Clears the demo memory tables and selected Valkey database |
| `sql/` | Schema, model registration, auto-embedding setup, Retain and Reflect tables |
| `docs/` | Cloud setup, source provenance, and validation limits |
| `tests/` | Offline checks of repository integration and memory behavior |

## Local checks

```bash
uv run --extra dev ruff check .
uv run --extra dev ruff format --check .
uv run --extra adk --extra dev pytest
```

The code is an educational sample. Read [validation and inherited limitations](docs/VALIDATION.md) for what local checks cover and what still requires a real cloud run. Benchmark results are in [Results](#results) and [`experiments/`](experiments/).

For optional memory reset and cloud teardown, see [setup and cleanup](docs/SETUP.md#cleanup).

## Source and license

Source captured on October 10, 2026. Google licenses the codelab's code samples under Apache 2.0; see [LICENSE](LICENSE), [NOTICE](NOTICE), and [source provenance](docs/SOURCE.md). This is an independent extraction and is not an official Google repository.
