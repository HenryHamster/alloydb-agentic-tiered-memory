#!/usr/bin/env node
// Connect a Claude Code project to the memory service (Linux, macOS, Windows; needs Node 18+).
//
//   node scripts/connect.mjs --url http://<server>:8765 --token <token> [--memory my-memory] [--project DIR]
//   node scripts/connect.mjs --url ... --token ... --list          list the memories on the service
//   node scripts/connect.mjs --project DIR --off                   disconnect the project
//
// It attaches the project to the named memory (creating it if nobody used that name before;
// default: your login name), then writes the project's .claude/settings.local.json (not checked
// in) and installs this repository as the `tiered-memory` Claude Code plugin for that project
// only (`claude plugin ... --scope local`).
// Two clients that name the same memory share it.
import { spawnSync } from "node:child_process";
import { chmodSync, existsSync, mkdirSync, readFileSync, realpathSync, writeFileSync } from "node:fs";
import { userInfo } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const REPO = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const MARKETPLACE = JSON.parse(readFileSync(join(REPO, ".claude-plugin", "marketplace.json"), "utf8")).name;
const PLUGIN = `tiered-memory@${MARKETPLACE}`;
const ENV_KEYS = ["MEMORY_SERVICE_URL", "MEMORY_SERVICE_TOKEN", "MEMORY_NAME"];

function parse(argv) {
  const out = { project: process.cwd() };
  for (let i = 0; i < argv.length; i++) {
    const key = argv[i].replace(/^--/, "");
    if (["list", "off", "help"].includes(key)) out[key] = true;
    else out[key] = argv[++i];
  }
  return out;
}

async function call(url, token, method, path, body) {
  const response = await fetch(`${url}${path}`, {
    method,
    headers: { "Content-Type": "application/json", Authorization: `Bearer ${token}` },
    body: body ? JSON.stringify(body) : undefined,
    signal: AbortSignal.timeout(15_000),
  });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(`${method} ${path}: ${response.status} ${data.error || ""}`);
  return data;
}

function readSettings(file) {
  return existsSync(file) ? JSON.parse(readFileSync(file, "utf8")) : {};
}

async function main() {
  const args = parse(process.argv.slice(2));
  if (args.help) {
    console.log(readFileSync(fileURLToPath(import.meta.url), "utf8").split("\n").slice(1, 11).join("\n"));
    return;
  }
  const project = resolve(args.project);
  const file = join(project, ".claude", "settings.local.json");
  const settings = readSettings(file);

  if (args.off) {
    for (const key of ENV_KEYS) delete settings.env?.[key];
    if (settings.enabledPlugins) delete settings.enabledPlugins[PLUGIN];
    if (existsSync(file)) writeFileSync(file, JSON.stringify(settings, null, 2) + "\n");
    console.log(`Memory disconnected from ${project}. Saved memories stay on the service.`);
    return;
  }

  const url = (args.url || settings.env?.MEMORY_SERVICE_URL || "").replace(/\/+$/, "");
  const token = args.token || settings.env?.MEMORY_SERVICE_TOKEN || process.env.MEMORY_SERVICE_TOKEN;
  if (!url || !token) throw new Error("Pass --url and --token (from the server's deploy/local/.env)");

  if (args.list) {
    const { memories } = await call(url, token, "GET", "/v1/memories");
    if (!memories.length) console.log("No memories yet.");
    for (const m of memories) {
      console.log(`${m.name}\t${m.turns_stored} turns stored, ${m.turns_pending} pending, created ${m.created_at.slice(0, 10)}`);
    }
    return;
  }

  const memory = (args.memory || settings.env?.MEMORY_NAME || defaultMemoryName(userInfo().username)).toLowerCase();
  const attached = await call(url, token, "POST", "/v1/memories", { name: memory, client: "claude-code" });

  settings.env = { ...(settings.env || {}), MEMORY_SERVICE_URL: url, MEMORY_SERVICE_TOKEN: token, MEMORY_NAME: attached.name };
  mkdirSync(dirname(file), { recursive: true });
  writeFileSync(file, JSON.stringify(settings, null, 2) + "\n", { mode: 0o600 });
  chmodSync(file, 0o600); // mode only applies when the file is created
  ensureIgnored(project);
  console.log(`${attached.created ? "Created" : "Attached to"} memory "${attached.name}" for ${project}.`);
  console.log(`Wrote the service settings to ${file} (it holds the token; keep it out of git).`);

  const steps = [
    ["plugin", "marketplace", "add", REPO, "--scope", "local"],
    ["plugin", "install", PLUGIN, "--scope", "local"],
  ];
  for (const step of steps) {
    // shell: Windows installs `claude` as claude.cmd. Arguments are fixed or a resolved path.
    const quoted = step.map((a) => (/[\s"]/.test(a) ? `"${a}"` : a));
    const run = spawnSync("claude", quoted, { cwd: project, stdio: "inherit", shell: true });
    if (run.status !== 0) {
      console.error(`\nCould not run "claude ${quoted.join(" ")}". Run these in ${project}:`);
      for (const s of steps) console.error(`  claude ${s.map((a) => (/[\s"]/.test(a) ? `"${a}"` : a)).join(" ")}`);
      process.exit(1);
    }
  }
  console.log("Done. Start Claude Code in that folder; turns are saved and `recall` is available.");
}

function ensureIgnored(project) {
  // The file holds the token. `git check-ignore` exits 0 when it is already ignored, 1 when it
  // is not, and otherwise there is no repository (or no git) here.
  const check = spawnSync("git", ["check-ignore", "-q", ".claude/settings.local.json"], { cwd: project });
  if (check.status !== 1) return;
  const gitignore = join(project, ".gitignore");
  const text = existsSync(gitignore) ? readFileSync(gitignore, "utf8") : "";
  if (!/^\.claude\/settings\.local\.json$/m.test(text)) {
    writeFileSync(gitignore, `${text}${text && !text.endsWith("\n") ? "\n" : ""}.claude/settings.local.json\n`);
  }
}

if (process.argv[1] && realpathSync(process.argv[1]) === realpathSync(fileURLToPath(import.meta.url))) main().catch((error) => {
  console.error(`connect: ${error.message}`);
  process.exit(1);
});

// Login names may hold spaces, capitals or accents; memory names may not.
export function defaultMemoryName(login) {
  const ascii = String(login || "").normalize("NFKD").replace(/[\u0300-\u036f]/g, "").toLowerCase();
  return ascii.replace(/[^a-z0-9._-]+/g, "-").replace(/^[^a-z0-9]+/, "").replace(/-+$/, "").slice(0, 63) || "me";
}

