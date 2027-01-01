// Saved-screen check of converter v19 (game speedups v2): every screen of the kept training
// games goes through converter v18 and through v19's conversion without evidence, in game
// order, with each delivered answer committed to both converters' navigation, exactly as
// the worker does. Every screen must give v18's frame text less its two evidence fields,
// or the same error; leave the request untouched; and give the same commit outcome and
// navigation state. A sample of games also goes through the two converter processes.
//
// node scripts/check-shared-input-v19-saved-v1.mjs --root artifacts/entity-learning \
//   --shard 0 --shards 4 --process-every 10 --out result-0.json [--list journals.json]
import { spawn } from "node:child_process";
import { createReadStream, readFileSync, readdirSync, existsSync, writeFileSync } from "node:fs";
import { createInterface } from "node:readline";
import { gunzipSync, createGunzip } from "node:zlib";
import path from "node:path";
import { fileURLToPath } from "node:url";
import * as v18 from "./engine-shared-input-v18.mjs";
import * as v19 from "./engine-shared-input-v19.mjs";
import { stableJson } from "./engine-public-input-v1.mjs";
import { newDiagnosticNavigation } from "./engine-run-policy-v7.mjs";
import { recordInterfaceNavigation } from "./engine-interface-scopes-v4.mjs";

const here = path.dirname(fileURLToPath(import.meta.url));
const args = Object.fromEntries(process.argv.slice(2).reduce((rows, value, i, all) =>
  (value.startsWith("--") ? [...rows, [value.slice(2), all[i + 1]]] : rows), []));
const root = path.resolve(args.root ?? "artifacts/entity-learning");
const shard = Number(args.shard ?? 0), shards = Number(args.shards ?? 1);
const processEvery = Number(args["process-every"] ?? 0);

function journals() {
  const found = [];
  for (const run of readdirSync(root).sort()) {
    const probes = path.join(root, run, "probes");
    if (!existsSync(probes)) continue;
    for (const probe of readdirSync(probes).sort()) {
      const worker = path.join(probes, probe, "worker");
      if (existsSync(path.join(worker, "public-observations.jsonl.gz"))
          && existsSync(path.join(worker, "closed.json"))) found.push(worker);
    }
  }
  return found;
}

function outcome(fn) {
  try {
    return { value: fn() };
  } catch (error) {
    return { error: `${error.constructor.name}: ${error.message}` };
  }
}

function deliveries(worker) {
  const file = path.join(worker, "answer-plan-deliveries.jsonl.gz");
  const rows = new Map();
  if (!existsSync(file)) return rows;
  for (const line of gunzipSync(readFileSync(file)).toString("utf8").split("\n")) {
    if (!line) continue;
    const row = JSON.parse(line);
    rows.set(row.before_snapshot_id, row);
  }
  return rows;
}

async function* lines(file) {
  const input = createReadStream(file).pipe(createGunzip());
  for await (const line of createInterface({ input, crlfDelay: Infinity })) if (line) yield line;
}

// The worker's commit request for a delivered answer (entity_game / JsonLines.commit).
function commitRequest(frame, delivery, n) {
  const index = frame.actions.findIndex(a => a.bound_action_id === delivery.action_id);
  if (index < 0) return null;
  return {
    request_id: n, command: "commit", action_index: index, binding_id: frame.binding_id,
    acknowledgement: {
      binding_id: frame.binding_id, delivery: "delivered", delivery_domain: delivery.delivery_domain,
      bound_action_id: delivery.action_id,
      runtime_instance_id: frame.observation.runtime_instance_id,
      before_snapshot_id: frame.observation.snapshot_id,
      successor_snapshot_id: delivery.successor_snapshot_id,
    },
  };
}

// The converter CLI's commit, on one converter's own objects.
function commit(module, navigation, frame, snapshot, request) {
  const action = module.deliveredAction(frame, request, snapshot);
  if (request.acknowledgement.bound_action_id !== action.bound_action_id
      || request.acknowledgement.runtime_instance_id !== frame.observation.runtime_instance_id)
    throw Error("Wrong shared navigation receipt");
  recordInterfaceNavigation(navigation, snapshot, action, request.acknowledgement);
}

function withoutEvidence(full) {
  const { layout_evidence, scalar_normalization_evidence, ...rest } = full;
  return JSON.stringify(rest);
}

async function checkJournal(worker, totals, sample) {
  const delivered = deliveries(worker);
  const result = { worker: path.relative(root, worker), screens: 0, frames: 0, errors: 0, commits: 0,
    undelivered_choices: 0, mismatches: [], seconds_v18: 0, seconds_v19: 0 };
  let episode = null, nav18, nav19;
  const requests = [];
  for await (const line of lines(path.join(worker, "public-observations.jsonl.gz"))) {
    const a = JSON.parse(line), b = JSON.parse(line);
    if (a.episode !== episode) {
      episode = a.episode;
      nav18 = newDiagnosticNavigation();
      nav19 = newDiagnosticNavigation();
    }
    result.screens++;
    const mismatch = what => {
      if (result.mismatches.length < 5) result.mismatches.push({ index: a.index, episode, what });
      totals.mismatches++;
    };
    let t = process.hrtime.bigint();
    const old = outcome(() => v18.sharedDecision(a.snapshot, a.reads, nav18));
    const middle = process.hrtime.bigint();
    const now = outcome(() => v19.leanDecision(b.snapshot, b.reads, nav19));
    const end = process.hrtime.bigint();
    result.seconds_v18 += Number(middle - t) / 1e9;
    result.seconds_v19 += Number(end - middle) / 1e9;
    if (old.error !== now.error) mismatch(`error: ${old.error} / ${now.error}`);
    if (old.error) {
      result.errors++;
      totals.errors[old.error.slice(0, 160)] = (totals.errors[old.error.slice(0, 160)] ?? 0) + 1;
      continue;
    }
    result.frames++;
    const text = JSON.stringify(now.value);
    if (withoutEvidence(old.value) !== text) mismatch("frame text differs");
    if (JSON.stringify(a.snapshot) !== JSON.stringify(b.snapshot)
        || JSON.stringify(a.reads) !== JSON.stringify(b.reads)) mismatch("inputs changed differently");
    if (sample) requests.push({ request_id: requests.length + 1, snapshot: JSON.parse(line).snapshot,
      reads: JSON.parse(line).reads, navigation: null });
    const delivery = delivered.get(a.snapshot.snapshot_id);
    if (!delivery || old.value.terminal) continue;
    const request = commitRequest(old.value, delivery, requests.length + 1);
    if (!request) { result.undelivered_choices++; continue; }
    t = process.hrtime.bigint();
    const c18 = outcome(() => commit(v18, nav18, old.value, a.snapshot, request));
    const c19 = outcome(() => commit(v19, nav19, now.value, b.snapshot, request));
    if (c18.error !== c19.error) mismatch(`commit: ${c18.error} / ${c19.error}`);
    if (stableJson(nav18) !== stableJson(nav19)) mismatch("navigation differs");
    if (!c18.error) result.commits++;
    if (sample) requests.push(request);
  }
  return { result, requests };
}

function runProcess(script, requests, evidence) {
  return new Promise((resolve, reject) => {
    const child = spawn(process.execPath, [path.join(here, script)], { stdio: ["pipe", "pipe", "pipe"] });
    const out = [];
    let error = "";
    child.stdout.on("data", d => out.push(d));
    child.stderr.on("data", d => { error += d; });
    child.on("error", reject);
    child.on("close", code => resolve({ code, text: Buffer.concat(out).toString("utf8"), error }));
    child.stdin.on("error", () => {});
    child.stdin.end(requests.map(r => JSON.stringify(r.command || !evidence ? r : { ...r, evidence })).join("\n") + "\n");
  });
}

// The two processes, given the worker's requests: v19 must write v18's lines without the
// evidence digest when asked for no evidence, and v18's own bytes when asked for it.
async function checkProcesses(requests) {
  const [old, kept, lean] = await Promise.all([
    runProcess("engine-shared-input-v18.mjs", requests, "digest"),
    runProcess("engine-shared-input-v19.mjs", requests, "digest"),
    runProcess("engine-shared-input-v19.mjs", requests, "none"),
  ]);
  const problems = [];
  if (old.text !== kept.text || old.code !== kept.code) problems.push("kept-game process output differs");
  const a = old.text.split("\n"), c = lean.text.split("\n");
  if (a.length !== c.length || old.code !== lean.code) problems.push("lean process line count differs");
  for (let i = 0; i < Math.min(a.length, c.length) && problems.length < 3; i++) {
    if (!a[i]) continue;
    const row = JSON.parse(a[i]);
    if (row.frame) delete row.frame.evidence_digest;
    if (JSON.stringify(row) !== c[i]) problems.push(`line ${i} differs`);
  }
  return { lines: a.filter(Boolean).length, problems };
}

const all = args.list
  ? JSON.parse(readFileSync(args.list, "utf8")).map(worker => path.join(root, worker))
  : journals();
const mine = all.filter((_, i) => i % shards === shard);
const totals = { mismatches: 0, errors: {} };
const report = { shard, shards, journals_total: all.length, journals: [], process_checks: [], totals };
const began = Date.now();
for (const [i, worker] of mine.entries()) {
  const global = all.indexOf(worker);
  const sample = processEvery > 0 && global % processEvery === 0;
  const { result, requests } = await checkJournal(worker, totals, sample);
  report.journals.push(result);
  if (sample) {
    const checked = await checkProcesses(requests);
    report.process_checks.push({ worker: result.worker, ...checked });
    totals.mismatches += checked.problems.length;
  }
  if (i % 10 === 0) process.stderr.write(`shard ${shard}: ${i + 1}/${mine.length} journals, ${(Date.now() - began) / 1000}s\n`);
}
const sum = key => report.journals.reduce((s, j) => s + j[key], 0);
Object.assign(totals, {
  journals: mine.length, screens: sum("screens"), frames: sum("frames"), converter_errors: sum("errors"),
  commits: sum("commits"), undelivered_choices: sum("undelivered_choices"),
  seconds_v18: sum("seconds_v18"), seconds_v19: sum("seconds_v19"),
  process_samples: report.process_checks.length,
  process_lines: report.process_checks.reduce((s, p) => s + p.lines, 0),
  wall_seconds: (Date.now() - began) / 1000,
});
writeFileSync(args.out, JSON.stringify(report, null, 1));
process.stderr.write(`shard ${shard} done: ${JSON.stringify({ ...totals, errors: Object.keys(totals.errors).length })}\n`);
process.exitCode = totals.mismatches ? 1 : 0;
