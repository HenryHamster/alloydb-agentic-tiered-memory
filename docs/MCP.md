# Use the memory from your agents (memory service, Claude Code, Hermes, MCP)

One always-on **memory service** runs next to a local AlloyDB Omni database. Every agent you
connect talks to it over HTTP:

- **Saving (retain)** is automatic. After each turn the client sends the user's message and
  the final reply (no tool calls, no tool output). The service extracts facts in the
  background and builds summaries ("observations") every 10 turns with a cheaper model.
  The agent never waits for it.
- **Recall** is a tool the agent calls when a request may depend on earlier sessions. The
  agent writes the search itself (rephrasings, time range, names, list flag), so recall makes
  no model call on the service. A skill (Claude Code) or a system-prompt block (Hermes)
  tells the agent when and how to call it.

A **memory** is a name, such as `my-memory`. A client either attaches to an existing memory or
creates one. Clients that use the same name share everything in it. Clients that use
different names see nothing of each other. Both connect scripts default to your login name,
so your Claude Code projects and your Hermes agent share one memory unless you pick another
name.

## 1. Start the server (once per machine that hosts the memory)

You need Docker with the compose plugin and a Google Cloud service-account key that can call
Vertex AI. Gemini does extraction and summaries, Google embeddings are used for search, and
the Vertex ranker serves `ai.rank`.

```bash
scripts/install-server.sh --project <gcp-project> --key /path/to/key.json
```

This starts two containers (`deploy/local/docker-compose.yml`), both with
`restart: unless-stopped`:

- `omni`: AlloyDB Omni 17.10. Its data lives in the `omni-data` volume, and it listens on
  127.0.0.1:55433 only.
- `memory`: the memory service on port 8765.

The script writes `deploy/local/.env` with mode 600. That file holds the generated database
password and the **service token** that clients need. Re-running the script keeps both.

Options:

- `--bind 127.0.0.1` serves this machine only.
- `--ranking rrf` uses reciprocal-rank fusion when the key cannot call the Vertex ranker.
- `--port`
- `--default-memory NAME` sets the memory for MCP clients that send no memory name.

To use other models, add `LLM_PROVIDER` (`anthropic` or `openai`), its `ANTHROPIC_API_KEY` or
`OPENAI_API_KEY`, and `LLM_MODEL` or `MEMORY_MAINTENANCE_MODEL` to that `.env` and re-run the
script. `OPENAI_BASE_URL` selects another endpoint that supports the OpenAI Responses API. See [LLM generation](CANDIDATE.md#llm-generation).

Check it:

```bash
curl http://localhost:8765/health
curl -H "Authorization: Bearer $TOKEN" http://localhost:8765/v1/status
```

Stop it with `docker compose -f deploy/local/docker-compose.yml down`. Memories stay in the
volume.

## 2. Connect Claude Code (per project, opt-in)

You need Node 18+ and the `claude` CLI on the client machine.

```bash
node scripts/connect.mjs --url http://<server>:8765 --token <token> --project /path/to/project [--memory my-memory]
```

The script does three things:

1. It attaches the project to the memory, creating the memory if the name is new.
2. It writes the URL, token and memory name into the project's
   `.claude/settings.local.json`. That file is not checked in, and the script adds it to
   `.gitignore` in git repositories.
3. It installs this repository as the `tiered-memory` plugin **for that project only**
   (`claude plugin ... --scope local`). Your global Claude Code setup is not changed.

The plugin adds three pieces:

- The `recall`, `get_episode`, `get_supporting` and `list_memories` tools, through the
  service's MCP endpoint.
- The `tiered-memory` skill, which tells the agent when to recall and how to write the search.
- A Stop hook (`clients/claude-code/retain-hook.mjs`) that sends each new turn to the service
  when the agent finishes replying. If the service cannot be reached, it waits at most 4
  seconds, and the turn is sent the next time any connected session finishes a reply.

Other commands:

- `node scripts/connect.mjs --url ... --token ... --list` lists the memories on the service.
- `node scripts/connect.mjs --project DIR --off` disconnects a project. Saved memories stay.

## 3. Connect Hermes Agent

Run this with Hermes' own Python, which has PyYAML:

```bash
python3 scripts/connect-hermes.py --url http://<server>:8765 --token <token> [--memory my-memory] [--hermes-home ~/.hermes]
```

The script makes these changes, then you restart Hermes:

- It copies the `tiered_memory` memory provider (`clients/hermes/tiered_memory/`) into
  `$HERMES_HOME/plugins/`.
- It sets `memory.provider: tiered_memory` and the URL and memory name in `config.yaml`, after
  keeping a backup next to it.
- It puts `MEMORY_SERVICE_TOKEN` in `$HERMES_HOME/.env`.

What the provider does in Hermes:

- Each finished turn is sent from Hermes' background `sync_turn` worker. A turn that could not
  be sent is spooled to `$HERMES_HOME/tiered_memory_pending.jsonl` and resent with the next one.
- The model gets two tools: `memory_recall` and `memory_get_episode`.
- Cron and subagent contexts never write to the memory.

To switch back to the built-in memory, run
`python3 scripts/connect-hermes.py --hermes-home ~/.hermes --off`.

## Other MCP clients

Point any client that supports streamable-HTTP MCP at `http://<server>:8765/mcp` with two
headers:

```
Authorization: Bearer <token>
X-Memory-Name: my-memory
```

Clients that cannot set headers can use `?memory=my-memory` instead. Copy
[skills/tiered-memory/SKILL.md](../skills/tiered-memory/SKILL.md) into the agent's
instructions if it has no skills. To save turns, POST them to the REST API:

```
POST /v1/memories/{name}/turns
{"client": "codex", "session_id": "...", "turns": [{"id": "unique-per-turn", "user": "...", "assistant": "...", "at": "ISO time"}]}
```

Turn ids are de-duplicated, so resending is safe. All routes are listed at the top of
`memory_service/app.py`.

### Recall tool arguments

| Argument | Meaning |
| --- | --- |
| `query` | The user's question, as written (required) |
| `queries` | 2-4 short rephrasings naming the specific people, projects, files or topics |
| `time_range` | `YYYY-MM-DD/YYYY-MM-DD` (end inclusive) or a phrase such as "last week", only for questions about a period |
| `entities` | Names the question is about |
| `wants_list` | True for "all", "every time", "how many" |

The result has these fields:

- `context`: the memory text to read.
- `memories_found`
- `time_window`: the time window that was applied.
- `warnings`: for example, an unreadable `time_range`.

Each memory line starts with an id in brackets. `get_episode` returns the original turn behind a
fact or message; `get_supporting` returns the facts behind an observation.

## Notes and limits

- Every machine that runs the service needs its own Google key. Embeddings are Google-only.
- One service and one database can hold many memories. The token protects the whole
  service. Anyone with the token can read every memory on it, so give one service to one
  person or a trusted team.
- The service runs one retain worker. Turns are queued in the database, so they survive
  restarts.
- Omni has not been tested on Windows. The server is tested on Linux. The clients work on
  any OS with Node 18+ (Claude Code) or Python 3.10+ (Hermes).

## Single-process stdio server (older path)

`mcp_server.py` is a stdio MCP server that holds one memory session per process and reads
`MEMORY_USER_ID`, `MEMORY_PROJECT_ID` and the backend settings (`DB_*`, `PROJECT_ID`,
`MEMORY_RANKING`) from its environment. It has these tools:

- `recall_context`
- `search_memory`
- `get_episode`
- `get_supporting`
- `remember_turn`
- `finish_session`

It still works, for example for Codex or Antigravity:

```json
{"mcpServers": {"tiered-memory": {"command": "uv", "args": ["run", "--quiet", "--directory",
  "/path/to/repo", "--extra", "mcp", "python", "-m", "mcp_server"], "env": {"MEMORY_USER_ID": "alice"}}}}
```

For a loopback Omni, set `DB_HOST=127.0.0.1 DB_PORT=... DB_USER=postgres DB_SSLMODE=disable`
and `DB_PASSWORD` (or `DB_DSN`), plus `MEMORY_RANKING=rrf` if `ai.rank` is unavailable. The
memory service above is the recommended path. It saves turns without the agent having to
call a tool, and it shares one memory between agents.
