// Canonical JSON text for converter v19: the text of engine-public-input-v1's stableJson,
// written without building a sorted copy when a tree's keys are already in order (most
// trees the converter hashes or compares were built sorted). Same text or same error.
import { stableJson as original } from "./engine-public-input-v1.mjs";
import { jsonCopy } from "./engine-json-fast-v1.mjs";

function inOrder(v) {
  if (v === null || typeof v !== "object") return typeof v !== "bigint";
  if (Array.isArray(v)) {
    for (let i = 0; i < v.length; i++) if (!inOrder(v[i])) return false;
    return true;
  }
  if (Object.getPrototypeOf(v) !== Object.prototype || "toJSON" in v) return false;
  let last;
  for (const key of Object.keys(v)) {
    if (last !== undefined && !(last < key)) return false;
    last = key;
    if (!inOrder(v[key])) return false;
  }
  return true;
}

export function stableJson(v) {
  if (v === undefined || typeof v === "function" || typeof v === "symbol") return original(v);
  return JSON.stringify(inOrder(v) ? v : jsonCopy(v));
}
