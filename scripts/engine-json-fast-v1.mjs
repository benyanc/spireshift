// Exact shortcuts for canonical-JSON work in the shared-input converter (v18) and
// layout (v14). Each helper returns what its stableJson-based original returns:
//   sameJson(a, b)       === (stableJson(a) === stableJson(b))
//   jsonCopy(v)          same value as JSON.parse(stableJson(v)), key order included
//   sortBy(items, keyOf) same order as items.sort((a, b) => compare(keyOf(a), keyOf(b)))
// The fast paths cover the values JSON data and the converters' own code make
// (strings, numbers, booleans, null, arrays, plain objects, undefined, functions,
// symbols). Anything else (a Date, a Map, a toJSON method, a class instance)
// falls back to the original stableJson computation, so the result, or the
// error, is the original's. stableJson itself is unchanged.
import { stableJson } from "./engine-public-input-v1.mjs";

// JSON omits these from objects and writes them as null in arrays.
export const jsonAbsent = v => v === undefined || typeof v === "function" || typeof v === "symbol";
const compare = (a, b) => a < b ? -1 : a > b ? 1 : 0;
// Plain JSON containers: arrays, and objects with the ordinary prototype (or none)
// and no toJSON hook. ordered()/JSON.stringify treat anything else differently.
const plain = v => Array.isArray(v)
  || ((Object.getPrototypeOf(v) === Object.prototype || Object.getPrototypeOf(v) === null)
    && !("toJSON" in v));
const simple = v => v === null || typeof v === "string" || typeof v === "boolean" || typeof v === "number";

class Exotic extends Error {}

function sameTree(a, b) {
  const sa = simple(a), sb = simple(b);
  if (sa && sb) {
    // JSON writes non-finite numbers as null and -0 as 0 (=== already equates them).
    const x = typeof a === "number" && !Number.isFinite(a) ? null : a;
    const y = typeof b === "number" && !Number.isFinite(b) ? null : b;
    return x === y;
  }
  if (jsonAbsent(a) || jsonAbsent(b)) return jsonAbsent(a) && jsonAbsent(b);
  if (typeof a !== "object" || typeof b !== "object") throw new Exotic();  // bigint
  // One side is a scalar, the other a non-null container: their texts differ.
  if (sa || sb) { if (!plain(sa ? b : a)) throw new Exotic(); return false; }
  if (!plain(a) || !plain(b)) throw new Exotic();
  if (Array.isArray(a) !== Array.isArray(b)) return false;
  if (Array.isArray(a)) {
    if (a.length !== b.length) return false;
    for (let i = 0; i < a.length; i++) {
      const x = a[i], y = b[i];
      if (!sameTree(jsonAbsent(x) ? null : x, jsonAbsent(y) ? null : y)) return false;
    }
    return true;
  }
  const ka = Object.keys(a), kb = Object.keys(b);
  let na = 0, nb = 0;
  for (const k of kb) if (!jsonAbsent(b[k])) nb++;
  for (const k of ka) {
    const x = a[k];
    if (jsonAbsent(x)) continue;
    na++;
    if (!Object.hasOwn(b, k)) return false;
    const y = b[k];
    if (jsonAbsent(y) || !sameTree(x, y)) return false;
  }
  return na === nb;
}

export function sameJson(a, b) {
  if (jsonAbsent(a) || jsonAbsent(b)) return stableJson(a) === stableJson(b);
  try {
    return sameTree(a, b);
  } catch (error) {
    if (!(error instanceof Exotic)) throw error;
    return stableJson(a) === stableJson(b);
  }
}

function copyTree(v) {
  if (v === null || typeof v === "string" || typeof v === "boolean") return v;
  if (typeof v === "number") return Number.isFinite(v) ? (v === 0 ? 0 : v) : null;
  if (typeof v !== "object" || !plain(v)) throw new Exotic();
  if (Array.isArray(v)) {
    const out = new Array(v.length);
    for (let i = 0; i < v.length; i++) out[i] = jsonAbsent(v[i]) ? null : copyTree(v[i]);
    return out;
  }
  const keys = Object.keys(v).sort(compare), out = {};
  for (const k of keys) {
    const item = v[k];
    if (jsonAbsent(item)) continue;
    // JSON.parse defines "__proto__" as an own key; assignment would set the prototype.
    if (k === "__proto__") Object.defineProperty(out, k,
      { value: copyTree(item), enumerable: true, writable: true, configurable: true });
    else out[k] = copyTree(item);
  }
  return out;
}

export function jsonCopy(v) {
  if (jsonAbsent(v)) return JSON.parse(stableJson(v));  // throws, as the original does
  try {
    return copyTree(v);
  } catch (error) {
    if (!(error instanceof Exotic)) throw error;
    return JSON.parse(stableJson(v));
  }
}

// Each key is computed once. Array.prototype.sort is stable, so sorting by
// precomputed keys gives exactly the order of the per-comparison original. As sort
// does, undefined items go last without being compared, and holes after them.
export function sortBy(items, keyOf, order = compare) {
  // Not an array: the original call, so any error is the original's.
  if (!Array.isArray(items)) return items.sort((a, b) => order(keyOf(a), keyOf(b)));
  const length = items.length;
  let undefinedItems = 0;
  const keyed = [];
  for (let i = 0; i < length; i++) {
    if (!(i in items)) continue;
    const item = items[i];
    if (item === undefined) undefinedItems++;
    else keyed.push({ item, key: undefined });
  }
  if (keyed.length >= 2) {  // sort never compares fewer than two items
    for (const row of keyed) row.key = keyOf(row.item);
    keyed.sort((a, b) => order(a.key, b.key));
  }
  let at = 0;
  for (const row of keyed) items[at++] = row.item;
  for (let i = 0; i < undefinedItems; i++) items[at++] = undefined;
  while (at < length) delete items[at++];
  return items;
}
