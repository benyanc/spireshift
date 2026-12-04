// Offline simulation of game build v62 on saved games: like replay-entity-projection-v1.mjs,
// but each matched raw state is projected again after adding what v62 sends (numbers on
// combat pile cards; numbers and upgrade preview on pick-a-pack cards). Values are
// placeholders: this checks where the numbers travel, not the game's values (the live
// screens check does that). Read-only; writes JSONL to stdout.
// Usage: node simulate-entity-card-numbers-v1.mjs PROJECTION.mjs PROJECTORS.mjs transcript.gz observations.gz
import { createReadStream } from "node:fs";
import { createGunzip } from "node:zlib";
import { createInterface } from "node:readline";
import { pathToFileURL } from "node:url";
const [projectionPath, projectorsPath, transcript, observations] = process.argv.slice(2);
const projection = await import(pathToFileURL(projectionPath).href);
const projectors = await import(pathToFileURL(projectorsPath).href);
async function* lines(file) {
  for await (const line of createInterface({ input: createReadStream(file).pipe(createGunzip()) }))
    if (line.trim()) yield JSON.parse(line);
}
const raws = [];
for await (const row of lines(transcript)) {
  const r = row.response;
  if (r && r.type === "decision") raws.push(r);
  else if (row.request?.cmd === "get_map" && r?.type === "map" && raws.at(-1)?.decision === "map_select"
      && raws.at(-1).visible_map === undefined) raws[raws.length - 1] = { ...raws.at(-1), visible_map: r };
}
const preview = { cost: 1, description: "Deal 9 damage.", added_keywords: null, removed_keywords: null, stats: { damage: 9 } };
function inject(raw) {
  const out = structuredClone(raw);
  for (const zone of out.combat_piles ?? []) for (const c of zone.cards ?? []) c.stats = { damage: 6 };
  for (const b of out.bundles ?? []) for (const c of b.cards ?? []) { c.stats = { damage: 7 }; c.after_upgrade = preview; }
  return out;
}
const obs = [];
for await (const row of lines(observations)) obs.push(row);
let i = 0;
const project = (s, state) => projection.projectManagedCandidateDecision({ state,
  runtimeInstanceId: s.session.runtime_instance_id, environmentFingerprint: s.session.environment_fingerprint,
  sequence: s.sequence, surfaceProjector: projectors.projectSelectionFlows, readProjector: projectors.selectionFlowReads });
for (const o of obs) {
  const s = o.snapshot;
  const out = { index: o.index, sequence: s.sequence, kind: s.interaction.kind, matched: null };
  for (let j = i; j < raws.length && j < i + 6; j++) {
    let p;
    try { p = project(s, raws[j]); } catch (e) { continue; }
    if (p.snapshot.snapshot_id === s.snapshot_id) {
      out.matched = j; i = j + 1;
      const q = project(s, inject(raws[j]));
      out.snapshot = { ...q.snapshot, observed_at: null };
      out.reads = [...q.reads.values()];
      break;
    }
  }
  process.stdout.write(JSON.stringify(out) + "\n");
}
