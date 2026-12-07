#!/usr/bin/env node
// Claude Code Stop hook: send the conversation turns finished since the last call to the memory
// service. A turn is one real user prompt plus all assistant text until the next one. Tool calls,
// tool output, hook/command output, meta and compaction messages and subagent (sidechain)
// messages are left out. The service ignores a turn id it has already stored, so a resend after
// a failure is harmless. This hook never blocks Claude: every error exits 0 with a stderr note.
//
// Settings (environment, e.g. the project's .claude/settings.local.json "env" block):
//   MEMORY_SERVICE_URL    e.g. http://hamsterwheel:8765
//   MEMORY_SERVICE_TOKEN  the service's bearer token
//   MEMORY_NAME           the memory to attach to (created on first use)
//   MEMORY_HOOK_LOG       optional file to append one diagnostic line per run
import { appendFileSync, createReadStream, existsSync, mkdirSync, readFileSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { basename, join } from "node:path";
import { createInterface } from "node:readline";

const MAX_CHARS = 100_000; // per side of a turn; the service keeps head + tail of long turns
const TIMEOUT_MS = 8_000;

// `lastReply` is the Stop hook's last_assistant_message: Claude Code may not have written the
// final reply to the transcript yet when the hook runs, so the last turn is completed from it.
export async function turnsFromTranscript(path, lastReply = "") {
  const turns = [];
  let current = null;
  const lines = createInterface({ input: createReadStream(path, { encoding: "utf8" }), crlfDelay: Infinity });
  for await (const line of lines) {
    let entry;
    try {
      entry = JSON.parse(line);
    } catch {
      continue;
    }
    if (!entry || entry.isSidechain) continue;
    const message = entry.message || {};
    if (entry.type === "user" && !entry.isMeta && !entry.isCompactSummary) {
      let content = message.content;
      if (Array.isArray(content)) {
        const blocks = content.filter(Boolean);
        // Tool results come back as user entries; they are not a prompt the user typed.
        if (blocks.some((b) => b.type === "tool_result")) continue;
        const texts = blocks.filter((b) => b.type === "text" && (b.text || "").trim()).map((b) => b.text);
        // A prompt with images keeps its text; an image-only prompt still starts a new turn.
        const images = blocks.filter((b) => b.type === "image").length;
        content = texts.length ? texts.join("\n") : images ? `[shared ${images > 1 ? `${images} images` : "an image"}]` : null;
      }
      if (typeof content !== "string") continue;
      const text = content.trim();
      if (!text || text.startsWith("<") || text.startsWith("This session is being continued")) continue;
      if (current && current.assistant) turns.push(current);
      current = { id: entry.uuid, user: text, assistant: "", at: entry.timestamp };
    } else if (entry.type === "assistant" && current) {
      for (const block of message.content || []) {
        if (block && block.type === "text" && (block.text || "").trim()) {
          current.assistant += (current.assistant ? "\n\n" : "") + block.text.trim();
        }
      }
    }
  }
  const last = typeof lastReply === "string" ? lastReply.trim() : "";
  if (current && last && !current.assistant.endsWith(last)) {
    current.assistant += (current.assistant ? "\n\n" : "") + last;
  }
  if (current && current.assistant) turns.push(current);
  return turns.map((t) => ({ ...t, user: cap(t.user), assistant: cap(t.assistant) }));
}

// Service fields start with a letter or digit and use only letters, digits and . _ : @ / -.
export function projectName(cwd) {
  const ascii = basename(cwd || "").normalize("NFKD").replace(/[\u0300-\u036f]/g, "");
  const name = ascii.replace(/[^A-Za-z0-9._-]+/g, "-").replace(/^[^A-Za-z0-9]+/, "").replace(/-+$/, "").slice(0, 100);
  return name || "project";
}

function cap(text) {
  if (text.length <= MAX_CHARS) return text;
  const head = Math.floor(MAX_CHARS * 0.6);
  return `${text.slice(0, head)}\n[... ${text.length - MAX_CHARS} characters omitted ...]\n${text.slice(-(MAX_CHARS - head))}`;
}

function log(text) {
  if (!process.env.MEMORY_HOOK_LOG) return;
  try {
    appendFileSync(process.env.MEMORY_HOOK_LOG, `${new Date().toISOString()} ${text}\n`);
  } catch {}
}

function stateFile(sessionId) {
  const dir = join(process.env.CLAUDE_CONFIG_DIR || join(homedir(), ".claude"), "tiered-memory");
  mkdirSync(dir, { recursive: true });
  return join(dir, `sent-${sessionId.replace(/[^A-Za-z0-9_-]/g, "_")}.json`);
}

async function main() {
  const input = JSON.parse(readFileSync(0, "utf8") || "{}");
  const url = (process.env.MEMORY_SERVICE_URL || "").replace(/\/+$/, "");
  const memory = (process.env.MEMORY_NAME || "").trim().toLowerCase();
  if (!url || !memory) {
    log("MEMORY_SERVICE_URL or MEMORY_NAME not set");
    console.error("tiered-memory: set MEMORY_SERVICE_URL and MEMORY_NAME to save this conversation");
    return;
  }
  const { transcript_path: transcript, session_id: sessionId, cwd } = input;
  if (!transcript || !sessionId || !existsSync(transcript)) {
    log(`no transcript (${transcript})`);
    return;
  }

  const file = stateFile(sessionId);
  const sent = new Set(existsSync(file) ? JSON.parse(readFileSync(file, "utf8")) : []);
  const all = await turnsFromTranscript(transcript, input.last_assistant_message);
  const fresh = all.filter((t) => t.id && !sent.has(t.id));
  log(`session ${sessionId}: ${all.length} turns in transcript, ${fresh.length} new`);
  if (!fresh.length) return;

  const headers = { "Content-Type": "application/json" };
  if (process.env.MEMORY_SERVICE_TOKEN) headers.Authorization = `Bearer ${process.env.MEMORY_SERVICE_TOKEN}`;
  const response = await fetch(`${url}/v1/memories/${encodeURIComponent(memory)}/turns`, {
    method: "POST",
    headers,
    body: JSON.stringify({
      client: "claude-code",
      session_id: sessionId,
      project: cwd ? projectName(cwd) : undefined,
      turns: fresh,
    }),
    signal: AbortSignal.timeout(TIMEOUT_MS),
  });
  if (!response.ok) {
    console.error(`tiered-memory: the memory service answered ${response.status}: ${(await response.text()).slice(0, 300)}`);
    return;
  }
  log(`sent ${fresh.length} turns to ${memory}: ${(await response.text()).slice(0, 200)}`);
  for (const t of fresh) sent.add(t.id);
  writeFileSync(file, JSON.stringify([...sent]));
}

if (import.meta.url === `file://${process.argv[1]}` || process.argv[1]?.endsWith("retain-hook.mjs")) {
  main().catch((error) => {
    log(`error: ${error.message}`);
    console.error(`tiered-memory: could not save turns (${error.message})`);
  });
}
