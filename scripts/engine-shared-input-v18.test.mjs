// Converter v18 (layout v14) must answer exactly as v17 (layout v13): the same frame
// text, or the same error, on every registered family and on generated variations.
// The saved-screen check (check-shared-input-v18-saved-v1.mjs) repeats this on every
// screen of the kept training games.
import test from "node:test";
import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { createHash } from "node:crypto";
import { fileURLToPath } from "node:url";
import path from "node:path";
import { caseBank } from "./engine-interface-case-bank-v1.mjs";
import * as v17 from "./engine-shared-input-v17.mjs";
import * as v18 from "./engine-shared-input-v18.mjs";
import * as layout13 from "./engine-input-layout-v13.mjs";
import * as layout14 from "./engine-input-layout-v14.mjs";
import { newDiagnosticNavigation } from "./engine-run-policy-v7.mjs";

const here = path.dirname(fileURLToPath(import.meta.url));

function random(seed) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
const pick = (rng, list) => list[Math.floor(rng() * list.length)];

function outcome(fn) {
  try {
    return { text: JSON.stringify(fn()) };
  } catch (error) {
    return { error: `${error.constructor.name}: ${error.message}` };
  }
}

function convert(module, item) {
  const copy = structuredClone(item);
  return outcome(() => module.sharedDecision(copy.snapshot, copy.reads, newDiagnosticNavigation()));
}

// Every container in a tree, with its parent, for random edits.
function places(value, out = []) {
  if (value && typeof value === "object") {
    for (const key of Object.keys(value)) {
      out.push([value, key]);
      places(value[key], out);
    }
  }
  return out;
}

const DECK_CARDS = [
  { definition_id: "STRIKE_IRONCLAD", name: "Strike", type: "Attack", cost: "1", rarity: "Basic", is_upgraded: false },
  { definition_id: "DEFEND_IRONCLAD", name: "Defend", type: "Skill", cost: "1", rarity: "Basic", is_upgraded: false },
  { definition_id: "BASH", name: "Bash", type: "Attack", cost: "2", rarity: "Basic", is_upgraded: true },
  { definition_id: "STRIKE_IRONCLAD", name: "Strike", type: "Attack", cost: "1", rarity: "Basic", is_upgraded: false,
    star_cost: 2, keywords: ["Exhaust"] },
];

// A random variation: more (and duplicate) deck cards, detail reads, reordered or
// dropped facts, changed values. Many variations are rejected; the error must match.
function vary(rng, item, n) {
  const out = structuredClone(item);
  const { snapshot, reads } = out;
  const deck = reads.find(r => r.kind === "run_deck")?.content;
  if (deck && rng() < 0.7) {
    const count = 1 + Math.floor(rng() * 6);
    for (let i = 0; i < count; i++) {
      deck.cards.push({ entity_id: `deck-${n}-${i}`, ...structuredClone(pick(rng, DECK_CARDS)),
        is_selected: false, description: pick(rng, ["Deal 6 damage.", "Gain 5 Block.", ""]) });
    }
    deck.card_count = deck.cards.length;
  }
  if (rng() < 0.3) {
    for (let i = 0; i < 1 + Math.floor(rng() * 3); i++) {
      const id = `detail-${n}-${i}`;
      snapshot.reads.push({ read_id: id, kind: "surface_card" });
      reads.push({ read_id: id, kind: "surface_card", expected_snapshot_id: snapshot.snapshot_id,
        observed_snapshot_id: snapshot.snapshot_id, session: snapshot.session,
        completeness: { status: "complete" }, information_policy: { includes_hidden_information: false },
        content: { entity_id: rng() < 0.5 ? `artificial-card` : `detail-card-${i}`,
          ...structuredClone(pick(rng, DECK_CARDS)), description: "Detail" } });
    }
  }
  if (rng() < 0.3) reads.reverse();
  if (rng() < 0.2) snapshot.referents.push(structuredClone(snapshot.referents[0]));
  return edit(rng, out);
}

// Up to two random edits anywhere in a tree: a deleted key (or array hole), a changed
// value, a duplicated first item, a reversed array.
function edit(rng, out) {
  const edits = Math.floor(rng() * 3);
  for (let i = 0; i < edits; i++) {
    const all = places(out);
    if (!all.length) break;
    const [parent, key] = pick(rng, all);
    const r = rng();
    if (r < 0.3) delete parent[key];
    else if (r < 0.6) parent[key] = pick(rng, [null, 0, 1, -1, "", "x", true, false, [], {}, 2.5]);
    else if (r < 0.8 && Array.isArray(parent[key]) && parent[key].length) parent[key].push(structuredClone(parent[key][0]));
    else if (Array.isArray(parent[key])) parent[key].reverse();
  }
  return out;
}

test("every registered family converts to the same frame or the same error", () => {
  for (const item of caseBank()) {
    assert.deepEqual(convert(v18, item), convert(v17, item), item.key);
  }
});

test("8,000 generated variations convert to the same frame or the same error", () => {
  const rng = random(18);
  const bank = caseBank();
  let accepted = 0;
  for (let n = 0; n < 8_000; n++) {
    const item = vary(rng, pick(rng, bank), n);
    const old = convert(v17, item);
    assert.deepEqual(convert(v18, item), old, `variation ${n}`);
    if (old.text) accepted++;
  }
  assert.ok(accepted > 1_500, `too few accepted variations: ${accepted}`);
});

test("layout v14 gives layout v13's result and the same rebuilt input", () => {
  const rng = random(14);
  const bank = caseBank();
  let tried = 0;
  for (let n = 0; n < 2_000; n++) {
    const item = vary(rng, pick(rng, bank), n);
    let input;
    try {
      // The public input as v17 hands it to the layout step (its rebuilt original).
      const frame = v17.sharedDecision(item.snapshot, item.reads, newDiagnosticNavigation());
      input = layout13.restoreLayout(frame.layout_evidence);
    } catch {
      continue;
    }
    tried++;
    const variants = [input, edit(rng, structuredClone(input)), edit(rng, structuredClone(input))];
    for (const value of variants) {
      const a = outcome(() => layout13.normalizeLayout(structuredClone(value)));
      const b = outcome(() => layout14.normalizeLayout(structuredClone(value)));
      assert.deepEqual(b, a, `layout ${n}`);
      if (a.text) {
        const result = JSON.parse(a.text);
        assert.equal(JSON.stringify(layout14.restoreLayout(result)), JSON.stringify(layout13.restoreLayout(result)));
      }
    }
  }
  assert.ok(tried > 400, `too few layout inputs: ${tried}`);
  // Changed evidence is refused with the same message.
  const item = caseBank().find(x => x.key === "registered-combat_turn");
  const result = v17.sharedDecision(item.snapshot, item.reads, newDiagnosticNavigation()).layout_evidence;
  for (const change of [r => { r.canonical_digest = "0"; }, r => { r.original_digest = "0"; },
    r => { r.layout = "other"; }, r => { r.rewrites.push({ path: "/x", operation: "add" }); }]) {
    const bad = structuredClone(result);
    change(bad);
    assert.deepEqual(outcome(() => layout14.restoreLayout(bad)), outcome(() => layout13.restoreLayout(bad)));
  }
});

test("the digest answer is the full answer without its evidence, plus that evidence's digest", () => {
  for (const item of caseBank()) {
    let frame;
    try {
      frame = v18.sharedDecision(structuredClone(item.snapshot), structuredClone(item.reads), newDiagnosticNavigation());
    } catch {
      continue;
    }
    assert.equal(v18.answerFrame(frame), frame);
    assert.equal(v18.answerFrame(frame, "full"), frame);
    const lean = v18.answerFrame(frame, "digest");
    const { layout_evidence, scalar_normalization_evidence, ...rest } = frame;
    const digest = createHash("sha256")
      .update(JSON.stringify({ layout_evidence, scalar_normalization_evidence })).digest("hex");
    assert.equal(JSON.stringify(lean), JSON.stringify({ ...rest, evidence_digest: digest }));
    assert.ok(!("layout_evidence" in lean) && !("scalar_normalization_evidence" in lean));
    assert.throws(() => v18.answerFrame(frame, "none"), /Unknown evidence mode: none/u);
  }
});

function run(script, lines) {
  return new Promise((resolve, reject) => {
    const child = spawn(process.execPath, [path.join(here, script)], { stdio: ["pipe", "pipe", "inherit"] });
    let out = "";
    child.stdout.on("data", d => { out += d; });
    child.on("error", reject);
    child.on("close", code => resolve({ code, lines: out.trim().split("\n") }));
    child.stdin.end(lines.map(x => JSON.stringify(x)).join("\n") + "\n");
  });
}

test("the converter process answers as v17 without the flag and smaller with it", async () => {
  const item = caseBank().find(x => x.key === "registered-combat_turn");
  const request = { request_id: 1, snapshot: item.snapshot, reads: item.reads, navigation: null };
  const old = await run("engine-shared-input-v17.mjs", [request]);
  const full = await run("engine-shared-input-v18.mjs", [request]);
  assert.deepEqual(full, old);
  const lean = await run("engine-shared-input-v18.mjs", [{ ...request, evidence: "digest" }]);
  const answer = JSON.parse(lean.lines[0]);
  assert.equal(JSON.stringify(answer.frame),
    JSON.stringify(v18.answerFrame(JSON.parse(old.lines[0]).frame, "digest")));
  assert.ok(Buffer.byteLength(lean.lines[0]) < Buffer.byteLength(old.lines[0]));
  const bad = await run("engine-shared-input-v18.mjs", [{ ...request, evidence: "partial" }]);
  assert.equal(bad.code, 1);
  assert.deepEqual(JSON.parse(bad.lines[0]), { request_id: 1, ok: false, error: "Unknown evidence mode: partial" });
});
