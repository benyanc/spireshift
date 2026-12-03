// For each saved screen: the converter's model input from the live reads, and from the
// same reads with the v4 replay's read contents. Fresh navigation per screen (deck and
// hand facts do not depend on it). Writes JSONL {index, live, v4}.
import { readFileSync, createReadStream } from "node:fs";
import { createGunzip } from "node:zlib";
import { createInterface } from "node:readline";
import { pathToFileURL } from "node:url";
const [converterPath, observations, v4File] = process.argv.slice(2);
const { sharedDecision } = await import(pathToFileURL(converterPath).href);
const { newDiagnosticNavigation } = await import(pathToFileURL(converterPath.replace(/engine-shared-input-v16\.mjs$/, "engine-run-policy-v7.mjs")).href);
const v4 = new Map(readFileSync(v4File, "utf8").trim().split("\n").map(l => JSON.parse(l)).map(d => [d.index, d]));
for await (const line of createInterface({ input: createReadStream(observations).pipe(createGunzip()) })) {
  if (!line.trim()) continue;
  const o = JSON.parse(line), r = v4.get(o.index);
  const out = { index: o.index };
  try {
    out.live = sharedDecision(o.snapshot, o.reads, newDiagnosticNavigation()).public_input;
    if (r?.matched != null) {
      const content = new Map(r.reads.map(x => [x.descriptor.read_id, x.content]));
      const reads = o.reads.map(x => content.has(x.read_id) ? { ...x, content: content.get(x.read_id) } : x);
      out.v4 = sharedDecision({ ...r.snapshot, observed_at: o.snapshot.observed_at }, reads, newDiagnosticNavigation()).public_input;
    }
  } catch (e) { out.error = String(e).slice(0, 300); }
  process.stdout.write(JSON.stringify(out) + "\n");
}
