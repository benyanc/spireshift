// Offline replay: raw game states from a saved worker transcript through a projection
// module, with the production surface/read projectors. Read-only; writes JSONL to stdout.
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
  // The session adds the read-only map to a map choice, as in #setState.
  else if (row.request?.cmd === "get_map" && r?.type === "map" && raws.at(-1)?.decision === "map_select"
      && raws.at(-1).visible_map === undefined) raws[raws.length - 1] = { ...raws.at(-1), visible_map: r };
}
const obs = [];
for await (const row of lines(observations)) obs.push(row);
process.stderr.write(`raw decisions ${raws.length}, observations ${obs.length}\n`);
let i = 0;
for (const o of obs) {
  const s = o.snapshot;
  const out = { index: o.index, sequence: s.sequence, kind: s.interaction.kind, matched: null };
  // Find the raw state whose projection reproduces the logged snapshot id.
  for (let j = i; j < raws.length && j < i + 6; j++) {
    let p;
    try {
      p = projection.projectManagedCandidateDecision({ state: raws[j],
        runtimeInstanceId: s.session.runtime_instance_id,
        environmentFingerprint: s.session.environment_fingerprint, sequence: s.sequence,
        surfaceProjector: projectors.projectSelectionFlows, readProjector: projectors.selectionFlowReads });
    } catch (e) { out.error = String(e).slice(0, 200); continue; }
    if (p.snapshot.snapshot_id === s.snapshot_id) {
      out.matched = j; i = j + 1;
      out.snapshot = { ...p.snapshot, observed_at: null };
      out.reads = [...p.reads.values()];
      out.raw = raws[j];
      break;
    }
  }
  process.stdout.write(JSON.stringify(out) + "\n");
}
