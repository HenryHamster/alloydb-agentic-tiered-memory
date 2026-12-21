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
import { createHash } from "node:crypto";
import { appendFileSync, createReadStream, existsSync, mkdirSync, readdirSync, readFileSync, renameSync, rmSync, writeFileSync } from "node:fs";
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
  if (current && last && !squeeze(current.assistant).endsWith(squeeze(last))) {
    current.assistant += (current.assistant ? "\n\n" : "") + last;
  }
  if (current && current.assistant) turns.push(current);
  return turns.map(({ id, user, assistant, at }) => ({ id, user, assistant, at }));
}

const squeeze = (text) => text.replace(/\s+/g, " ");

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

const fileFor = (dir, kind, sessionId) => join(dir, `${kind}-${sessionId.replace(/[^A-Za-z0-9_-]/g, "_")}.json`);

// null when the file is missing or damaged; for sent-*.json the service then ignores the repeats.
function readJson(file) {
  try {
    return JSON.parse(readFileSync(file, "utf8"));
  } catch {
    return null;
  }
}

function writeJson(file, value) {
  const tmp = `${file}.${process.pid}.tmp`;
  writeFileSync(tmp, JSON.stringify(value), { mode: 0o600 });
  try {
    renameSync(tmp, file);
  } catch {
    // Windows refuses while another hook has the file open.
    writeFileSync(file, JSON.stringify(value), { mode: 0o600 });
    rmSync(tmp, { force: true });
  }
}

// What was sent of each turn: {turn id: {parts, user: mark, assistant: mark}}.
function readSent(file) {
  const saved = readJson(file);
  if (Array.isArray(saved)) return Object.fromEntries(saved.map((id) => [id, {}])); // 0.2.0 format
  return saved && typeof saved === "object" ? saved : {};
}

// Of two marks for a turn, the one with more parts sent is the current one.
function mergeSent(sent, marks) {
  const merged = { ...sent };
  for (const [id, m] of Object.entries(marks || {})) {
    if (!merged[id] || (m.parts || 0) > (merged[id].parts || 0)) merged[id] = m;
  }
  return merged;
}

const mark = (text) => ({ length: text.length, hash: createHash("sha256").update(text).digest("hex").slice(0, 16) });

// The text added since `sent`, or "" when nothing was (or the start no longer matches).
function added(text, sent) {
  if (!sent || text.length <= sent.length || mark(text.slice(0, sent.length)).hash !== sent.hash) return "";
  return text.slice(sent.length).trim();
}

// The turns to send now and the marks to save once the service has them. A turn that grew after
// it was sent (a Stop hook made Claude go on, say) continues under a new id.
export function unsentTurns(turns, sent) {
  const fresh = [];
  const marks = {};
  for (const t of turns) {
    if (!t.id) continue;
    const before = sent[t.id];
    const user = before ? added(t.user, before.user) : t.user;
    const assistant = before ? added(t.assistant, before.assistant) : t.assistant;
    if (before && !user && !assistant) continue;
    const parts = (before?.parts || 0) + 1;
    fresh.push({ id: before ? `${t.id}:${parts}` : t.id, user: cap(user), assistant: cap(assistant), at: t.at });
    marks[t.id] = { parts, user: mark(t.user), assistant: mark(t.assistant) };
  }
  return { fresh, marks };
}

async function post(url, memory, { sessionId, cwd, turns }) {
  const headers = { "Content-Type": "application/json" };
  if (process.env.MEMORY_SERVICE_TOKEN) headers.Authorization = `Bearer ${process.env.MEMORY_SERVICE_TOKEN}`;
  const response = await fetch(`${url}/v1/memories/${encodeURIComponent(memory)}/turns`, {
    method: "POST",
    headers,
    body: JSON.stringify({
      client: "claude-code",
      session_id: sessionId,
      project: cwd ? projectName(cwd) : undefined,
      turns,
    }),
    signal: AbortSignal.timeout(TIMEOUT_MS),
  });
  const answer = await response.text();
  if (!response.ok) {
    const error = new Error(`the memory service answered ${response.status}: ${answer.slice(0, 300)}`);
    error.rejected = [400, 413, 422].includes(response.status); // resending will not help
    throw error;
  }
  log(`sent ${turns.length} turns of ${sessionId} to ${memory}: ${answer.slice(0, 200)}`);
}

// Turns other sessions could not send (they may never reply again). A note holds exactly the
// turns that failed, so a session that is still working is not saved half-finished.
async function catchUp(dir, url, memory) {
  const notes = readdirSync(dir).filter((name) => name.startsWith("unsent-") && name.endsWith(".json"));
  let tried = 0;
  for (const name of notes) {
    const file = join(dir, name);
    const note = readJson(file);
    if (!note?.sessionId || !Array.isArray(note.turns)) {
      rmSync(file, { force: true });
      continue;
    }
    if (note.url !== url || note.memory !== memory) continue;
    if (++tried > MAX_CATCH_UP) return;
    try {
      await post(url, memory, note);
    } catch (error) {
      if (!error.rejected) throw error;
      log(`dropped the turns in ${name}: ${error.message}`);
      rmSync(file, { force: true });
      continue;
    }
    const sentFile = fileFor(dir, "sent", note.sessionId);
    writeJson(sentFile, mergeSent(readSent(sentFile), note.marks));
    rmSync(file, { force: true });
  }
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

  const dir = stateDir();
  const sentFile = fileFor(dir, "sent", sessionId);
  const noteFile = fileFor(dir, "unsent", sessionId);
  // This session's failed turns go again exactly as they were: the service may have stored them
  // and only its answer got lost. Text added since then continues them.
  const note = readJson(noteFile);
  const failed = note?.url === url && note.memory === memory && Array.isArray(note.turns) ? note : { turns: [], marks: {} };
  const sent = mergeSent(readSent(sentFile), failed.marks);
  const all = await turnsFromTranscript(transcript, input.last_assistant_message);
  const { fresh, marks } = unsentTurns(all, sent);
  const turns = [...failed.turns, ...fresh];
  log(`session ${sessionId}: ${all.length} turns in transcript, ${fresh.length} new`);
  if (turns.length) {
    const batch = { sessionId, cwd, turns };
    try {
      await post(url, memory, batch);
    } catch (error) {
      writeJson(noteFile, { url, memory, marks: { ...failed.marks, ...marks }, ...batch });
      throw error;
    }
    writeJson(sentFile, mergeSent(mergeSent(readSent(sentFile), sent), marks));
  }
  rmSync(noteFile, { force: true });
  await catchUp(dir, url, memory);
}

if (import.meta.url === `file://${process.argv[1]}` || process.argv[1]?.endsWith("retain-hook.mjs")) {
  main().catch((error) => {
    log(`error: ${error.message}`);
    console.error(`tiered-memory: could not save turns (${error.message})`);
  });
}
