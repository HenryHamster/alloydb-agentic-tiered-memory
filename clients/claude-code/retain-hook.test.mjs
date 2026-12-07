// node --test clients/claude-code/retain-hook.test.mjs  (no dependencies)
import assert from "node:assert/strict";
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { test } from "node:test";

import { projectName, turnsFromTranscript } from "./retain-hook.mjs";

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
