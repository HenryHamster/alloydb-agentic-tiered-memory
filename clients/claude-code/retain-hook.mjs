#!/usr/bin/env node
// Claude Code Stop hook: send the conversation turns finished since the last call to the memory
// service. A turn is one real user prompt (with anything typed while Claude worked on it) plus
// all assistant text until the next one. Tool calls, tool output, hook/command output, meta and
// compaction messages and subagent (sidechain) messages are left out; a reply to a background
// task's notification is a turn without user text. The service ignores a turn id it has already stored, so a resend after
// a failure is harmless. Errors never stop Claude: the hook exits 0 with a stderr note.
//
// Settings (environment, e.g. the project's .claude/settings.local.json "env" block):
//   MEMORY_SERVICE_URL    e.g. http://<server>:8765
//   MEMORY_SERVICE_TOKEN  the service's bearer token
//   MEMORY_NAME           the memory to attach to (created on first use)
//   MEMORY_HOOK_LOG       optional file to append one diagnostic line per run
import { appendFileSync, createReadStream, existsSync, mkdirSync, readdirSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { homedir } from "node:os";
import { basename, join } from "node:path";
import { createInterface } from "node:readline";

const MAX_CHARS = 100_000; // per side of a turn; the service keeps head + tail of long turns
const TIMEOUT_MS = 4_000; // the longest a Stop waits when the service cannot be reached
const MAX_CATCH_UP = 3; // other sessions' unsent turns to retry per run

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
    if (entry.type === "attachment") {
      // A prompt typed while Claude was working joins the turn it was typed in.
      const queued = entry.attachment || {};
      const kind = queued.origin?.kind || "human";
      if (queued.type !== "queued_command" || queued.commandMode !== "prompt" || queued.isMeta || kind !== "human") continue;
      const text = promptText(queued.prompt);
      if (!text) continue;
      if (current) current.user += (current.user ? "\n\n" : "") + text;
      else current = { id: entry.uuid, user: text, assistant: "", at: entry.timestamp };
    } else if (entry.type === "user" && !entry.isCompactSummary) {
      const content = message.content;
      // Tool results come back as user entries; they are not a prompt the user typed.
      if (Array.isArray(content) && content.some((b) => b?.type === "tool_result")) continue;
      const raw = typeof content === "string" ? content : "";
      const kind = entry.origin?.kind || (/^\s*<task-notification\b/.test(raw) ? "task-notification" : "human");
      if (kind !== "human") {
        // A background task or another agent woke Claude: keep the reply as a turn of its own,
        // without the machine text. A prompt still waiting for its reply stays open.
        if (current && !current.assistant) continue;
        if (current) turns.push(current);
        current = { id: entry.uuid, user: "", assistant: "", at: entry.timestamp };
        continue;
      }
      if (entry.isMeta) continue;
      const command = /^\s*<command-(?:name|message)>/.test(raw);
      const text = command ? commandText(raw) : promptText(content);
      if (!text || text.startsWith("This session is being continued") || text.startsWith("[Request interrupted")) continue;
      // A prompt that never got a reply (interrupted, corrected) goes with the next one.
      const unanswered = current && !current.assistant && !current.command ? current.user : "";
      if (current && current.assistant) turns.push(current);
      current = { id: entry.uuid, user: (unanswered ? `${unanswered}\n\n` : "") + text, assistant: "", at: entry.timestamp, command };
    } else if (entry.type === "assistant" && current && !entry.isApiErrorMessage) {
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
  return turns.map(({ id, user, assistant, at }) => ({ id, user: cap(user), assistant: cap(assistant), at }));
}

// Context blocks the app puts in front of a prompt, and output of local commands.
const APP_BLOCKS = /^(?:\s*<(system-reminder|artifact-view-context|local-command-[a-z]+|bash-[a-z]+)\b[^>]*>[\s\S]*?<\/\1>)+/;

function promptText(content) {
  if (typeof content === "string") return content.replace(APP_BLOCKS, "").trim();
  if (!Array.isArray(content)) return "";
  const texts = content.filter((b) => b?.type === "text").map((b) => promptText(b.text || "")).filter(Boolean);
  // A prompt with images keeps its text; an image-only prompt still starts a new turn.
  const images = content.filter((b) => b?.type === "image").length;
  return texts.join("\n") || (images ? `[shared ${images > 1 ? `${images} images` : "an image"}]` : "");
}

// "/name arguments" of a slash command.
function commandText(raw) {
  const part = (tag) => raw.match(new RegExp(`<${tag}>([\\s\\S]*?)</${tag}>`))?.[1].trim() || "";
  return `${part("command-name")} ${part("command-args")}`.trim();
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

function stateDir() {
  const dir = join(process.env.CLAUDE_CONFIG_DIR || join(homedir(), ".claude"), "tiered-memory");
  mkdirSync(dir, { recursive: true });
  return dir;
}

// Sends the session's turns that were not sent before; throws when the service did not take them.
async function sendSession(dir, url, memory, { transcript, sessionId, cwd, lastReply }) {
  const file = join(dir, `sent-${sessionId.replace(/[^A-Za-z0-9_-]/g, "_")}.json`);
  const sent = new Set(existsSync(file) ? JSON.parse(readFileSync(file, "utf8")) : []);
  const all = await turnsFromTranscript(transcript, lastReply);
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
  const answer = await response.text();
  if (!response.ok) throw new Error(`the memory service answered ${response.status}: ${answer.slice(0, 300)}`);
  log(`sent ${fresh.length} turns to ${memory}: ${answer.slice(0, 200)}`);
  for (const t of fresh) sent.add(t.id);
  writeFileSync(file, JSON.stringify([...sent]));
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

  // A session that could not be saved leaves a note, so that a later session saves it even if
  // this one never replies again.
  const dir = stateDir();
  const note = `unsent-${sessionId.replace(/[^A-Za-z0-9_-]/g, "_")}.json`;
  const session = { transcript, sessionId, cwd, lastReply: input.last_assistant_message };
  try {
    await sendSession(dir, url, memory, session);
  } catch (error) {
    writeFileSync(join(dir, note), JSON.stringify({ url, memory, session }), { mode: 0o600 });
    throw error;
  }
  rmSync(join(dir, note), { force: true });
  for (const name of readdirSync(dir).filter((f) => f.startsWith("unsent-")).slice(0, MAX_CATCH_UP)) {
    const file = join(dir, name);
    const other = JSON.parse(readFileSync(file, "utf8"));
    if (other.url !== url || other.memory !== memory) continue;
    if (existsSync(other.session.transcript)) await sendSession(dir, url, memory, other.session);
    rmSync(file, { force: true });
  }
}

if (import.meta.url === `file://${process.argv[1]}` || process.argv[1]?.endsWith("retain-hook.mjs")) {
  main().catch((error) => {
    log(`error: ${error.message}`);
    console.error(`tiered-memory: could not save turns (${error.message})`);
  });
}
