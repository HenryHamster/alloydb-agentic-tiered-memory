// node --test clients/claude-code/retain-hook.test.mjs  (no dependencies)
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { mkdtempSync, readdirSync, rmSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";
import { fileURLToPath } from "node:url";

import { projectName, turnsFromTranscript, unsentTurns } from "./retain-hook.mjs";

test("project names are valid service fields", () => {
  assert.equal(projectName("/x/.dotfiles"), "dotfiles");
  assert.equal(projectName("/x/_scratch"), "scratch");
  assert.equal(projectName("/x/Café Ünï"), "Cafe-Uni");
  assert.equal(projectName("/x/日本"), "project");
});

test("prompts with images keep their text; tool results are not prompts", async () => {
  const dir = mkdtempSync(join(tmpdir(), "hook-"));
  const lines = [
    { type: "user", uuid: "u1", message: { content: "first" } },
    { type: "assistant", message: { content: [{ type: "text", text: "r1" }] } },
    { type: "user", uuid: "u2", message: { content: [{ type: "image" }, { type: "text", text: "what is this?" }] } },
    { type: "assistant", message: { content: [{ type: "tool_use" }] } },
    { type: "user", uuid: "t", message: { content: [{ type: "tool_result", content: "x" }] } },
    { type: "assistant", message: { content: [{ type: "text", text: "a cat" }] } },
    { type: "user", uuid: "u3", message: { content: [{ type: "image" }] } },
    { type: "assistant", message: { content: [{ type: "text", text: "a dog" }] } },
  ];
  const path = join(dir, "t.jsonl");
  writeFileSync(path, lines.map((l) => JSON.stringify(l)).join("\n"));
  try {
    const turns = (await turnsFromTranscript(path)).map((t) => [t.id, t.user, t.assistant]);
    assert.deepEqual(turns, [
      ["u1", "first", "r1"],
      ["u2", "what is this?", "a cat"],
      ["u3", "[shared an image]", "a dog"],
    ]);
  } finally {
    rmSync(dir, { recursive: true });
  }
});

const human = { origin: { kind: "human" } };
const says = (text) => ({ type: "assistant", message: { content: [{ type: "text", text }] } });
const user = (uuid, content, extra = human) => ({ type: "user", uuid, message: { content }, ...extra });

async function turnsOf(lines, last) {
  const dir = mkdtempSync(join(tmpdir(), "hook-"));
  try {
    writeFileSync(join(dir, "t.jsonl"), lines.map((l) => JSON.stringify(l)).join("\n"));
    return (await turnsFromTranscript(join(dir, "t.jsonl"), last)).map((t) => [t.id, t.user, t.assistant]);
  } finally {
    rmSync(dir, { recursive: true });
  }
}

test("prompts that start with a tag are kept, app context is not", async () => {
  assert.deepEqual(
    await turnsOf([
      user("u1", "<pasted_content id=\"1\">log</pasted_content> what broke?"),
      says("the disk"),
      user("u2", [{ type: "text", text: "<system-reminder>x</system-reminder>" }, { type: "text", text: "thanks" }]),
      says("welcome"),
      user("c", "<command-name>/review</command-name><command-args>PR 3</command-args>", {}),
      user("m", "skill body", { isMeta: true }),
      says("looks fine"),
      user("x", "<command-name>/compact</command-name>", {}),
      user("o", "<local-command-stdout>done</local-command-stdout>", {}),
      user("u3", "next"),
      says("ok"),
    ]),
    [
      ["u1", "<pasted_content id=\"1\">log</pasted_content> what broke?", "the disk"],
      ["u2", "thanks", "welcome"],
      ["c", "/review PR 3", "looks fine"],
      ["u3", "next", "ok"],
    ],
  );
});

test("a reply to a background task is a turn of its own, and no prompt is lost", async () => {
  const note = (uuid, extra) => user(uuid, "<task-notification>x</task-notification>", extra);
  const queued = (prompt, kind, isMeta) => ({
    type: "attachment", uuid: "q", attachment: { type: "queued_command", commandMode: "prompt", prompt, isMeta, origin: { kind } },
  });
  assert.deepEqual(
    await turnsOf(
      [
        user("u1", "run it"),
        queued("use port 9", "human"),
        queued("agent report", "peer", true),
        says("started"),
        note("n1", { origin: { kind: "task-notification" } }),
        says("it passed"),
        note("n2", {}),
        says("all done"),
        user("u2", "deploy to prod"),
        user("i", [{ type: "text", text: "[Request interrupted by user]" }], {}),
        user("u3", "no, staging"),
        note("n3", { origin: { kind: "peer" }, isMeta: true }),
      ],
      "deployed to staging",
    ),
    [
      ["u1", "run it\n\nuse port 9", "started"],
      ["n1", "", "it passed"],
      ["n2", "", "all done"],
      ["u3", "deploy to prod\n\nno, staging", "deployed to staging"],
    ],
  );
});

test("text added to a turn after it was sent goes out as a continuation, once", () => {
  const turn = (assistant) => [{ id: "u1", user: "go", assistant, at: "t" }];
  const first = unsentTurns(turn("done"), {});
  assert.deepEqual(first.fresh.map((t) => [t.id, t.user, t.assistant]), [["u1", "go", "done"]]);
  assert.equal(unsentTurns(turn("done"), first.marks).fresh.length, 0);
  const more = unsentTurns(turn("done\n\nand checked"), first.marks);
  assert.deepEqual(more.fresh.map((t) => [t.id, t.user, t.assistant]), [["u1:2", "", "and checked"]]);
  assert.equal(unsentTurns(turn("done\n\nand checked"), more.marks).fresh.length, 0);
  assert.equal(unsentTurns(turn("rewritten, longer"), first.marks).fresh.length, 0);
  assert.equal(unsentTurns(turn("done, more"), { u1: {} }).fresh.length, 0); // state from 0.2.0
});

test("turns missed during an outage are sent by a later session, exactly once", async () => {
  const dir = mkdtempSync(join(tmpdir(), "hook-"));
  const state = join(dir, "tiered-memory");
  let status = 503;
  let got = [];
  const server = createServer((request, response) => {
    let body = "";
    request.on("data", (d) => (body += d)).on("end", () => {
      if (status === 200) got.push(...JSON.parse(body).turns.map((t) => [t.user, t.assistant]));
      response.writeHead(status).end("{}");
    });
  });
  await new Promise((done) => server.listen(0, "127.0.0.1", done));
  const run = (id, lines, last, memory = "m") => {
    writeFileSync(join(dir, `${id}.jsonl`), lines.map((l) => JSON.stringify(l)).join("\n"));
    const env = { ...process.env, CLAUDE_CONFIG_DIR: dir, MEMORY_NAME: memory, MEMORY_SERVICE_URL: `http://127.0.0.1:${server.address().port}` };
    const child = spawn(process.execPath, [fileURLToPath(new URL("./retain-hook.mjs", import.meta.url))], { env, stdio: ["pipe", "ignore", "ignore"] });
    child.stdin.end(JSON.stringify({ transcript_path: join(dir, `${id}.jsonl`), session_id: id, cwd: dir, last_assistant_message: last }));
    return new Promise((done) => child.on("exit", done));
  };
  try {
    const one = [user("a1", "first"), says("r1")];
    assert.equal(await run("a", one, "r1"), 0);
    // Notes for another memory, and a damaged one, must not hold up the rest.
    for (const other of ["o1", "o2", "o3"]) await run(other, [user(other, other), says("x")], "x", "other");
    writeFileSync(join(state, "unsent-0.json"), "{");
    // Session a is working on a second prompt when session b finishes.
    const two = [...one, user("a2", "second"), says("partial")];
    writeFileSync(join(dir, "a.jsonl"), two.map((l) => JSON.stringify(l)).join("\n"));
    status = 200;
    assert.equal(await run("b", [user("b1", "hello"), says("hi")], "hi"), 0);
    assert.deepEqual(got, [["hello", "hi"], ["first", "r1"]]);
    got = [];
    assert.equal(await run("a", [...two, says("final")], "final"), 0);
    assert.deepEqual(got, [["second", "partial\n\nfinal"]]);
    // The service stores a turn but its answer gets lost, then the turn grows.
    const three = [user("c1", "go"), says("one")];
    status = 503;
    await run("c", three, "one");
    await run("c", [...three, says("two")], "two");
    status = 200;
    got = [];
    assert.equal(await run("c", [...three, says("two"), says("three")], "three"), 0);
    assert.deepEqual(got, [["go", "one"], ["", "two"], ["", "three"]]);
    // A damaged state file resends (the service ignores repeats) instead of failing for good.
    writeFileSync(join(state, "sent-a.json"), "[");
    got = [];
    assert.equal(await run("a", [...two, says("final")], "final"), 0);
    assert.equal(got.length, 2);
    assert.deepEqual(readdirSync(state).filter((f) => f.startsWith("unsent-") || f.endsWith(".tmp")).sort(), ["unsent-o1.json", "unsent-o2.json", "unsent-o3.json"]);
  } finally {
    server.close();
    rmSync(dir, { recursive: true });
  }
});
