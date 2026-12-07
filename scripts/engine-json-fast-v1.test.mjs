// Each fast helper must return exactly what its stableJson-based original returns,
// or throw the original's error, on generated trees and on fixed edge cases.
import test from "node:test";
import assert from "node:assert/strict";
import { stableJson } from "./engine-public-input-v1.mjs";
import { jsonCopy, sameJson, sortBy } from "./engine-json-fast-v1.mjs";

const original = {
  same: (a, b) => stableJson(a) === stableJson(b),
  copy: v => JSON.parse(stableJson(v)),
  sort: (items, keyOf) => items.sort((a, b) => {
    const x = keyOf(a), y = keyOf(b);
    return x < y ? -1 : x > y ? 1 : 0;
  }),
};

// A small seeded generator (mulberry32), so every failure reproduces.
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
const KEYS = ["0", "9", "10", "01", "-1", "1.5", "4294967294", "4294967295", "__proto__", "",
  "a", "b", "B", "é", "\ud800", "\udc00", "😀", "constructor", "toString", "a b",
  "entity_id", "public_slot", "cards"];
const SCALARS = [null, true, false, 0, -0, 1, -1, 1.5, 1e21, 5e-324, Number.MAX_SAFE_INTEGER,
  NaN, Infinity, -Infinity, "", "x", "X", " ", "\ud800", "0", "null", undefined,
  () => 1, Symbol("s")];

function tree(rng, depth = 0, pool = []) {
  const r = rng();
  if (pool.length && r < 0.04) return pool[Math.floor(rng() * pool.length)];  // shared ref
  if (depth > 4 || r < 0.45) return SCALARS[Math.floor(rng() * SCALARS.length)];
  let value;
  if (r < 0.7) {
    const n = Math.floor(rng() * 5);
    value = rng() < 0.1 ? new Array(n) : [];  // sparse arrays keep their holes
    for (let i = 0; i < n; i++) if (value.length === 0 || rng() < 0.7) value[i] = tree(rng, depth + 1, pool);
    value.length = n;
  } else {
    value = rng() < 0.05 ? Object.create(null) : {};
    const n = Math.floor(rng() * 6);
    for (let i = 0; i < n; i++) {
      const key = KEYS[Math.floor(rng() * KEYS.length)];
      Object.defineProperty(value, key, { value: tree(rng, depth + 1, pool), enumerable: true,
        writable: true, configurable: true });
    }
  }
  pool.push(value);
  return value;
}

// A JSON-equal or slightly different variant of a tree (to reach both answers often).
function variant(rng, v) {
  if (typeof v === "number" && rng() < 0.3) return Object.is(v, -0) ? 0 : Number.isFinite(v) ? v : null;
  if (v === null && rng() < 0.2) return NaN;
  if (v === undefined && rng() < 0.3) return () => 2;
  if (Array.isArray(v)) return v.map(x => (rng() < 0.05 ? tree(rng, 3) : variant(rng, x)));
  if (v && typeof v === "object") {
    const keys = Object.keys(v);
    for (let i = keys.length - 1; i > 0; i--) {  // a different key order
      const j = Math.floor(rng() * (i + 1));
      [keys[i], keys[j]] = [keys[j], keys[i]];
    }
    const out = {};
    for (const k of keys) {
      if (rng() < 0.03) continue;  // a dropped key
      Object.defineProperty(out, k, { value: variant(rng, v[k]), enumerable: true, writable: true, configurable: true });
    }
    if (rng() < 0.05) out.extra = undefined;  // an absent key written out
    if (rng() < 0.02) out.added = 1;
    return out;
  }
  return rng() < 0.02 ? tree(rng, 3) : v;
}

function outcome(fn) {
  try {
    return { value: fn() };
  } catch (error) {
    return { error: `${error.constructor.name}: ${error.message}` };
  }
}

// The same value: same canonical text, same property order everywhere, same own
// "__proto__" keys, ordinary prototypes, and no object shared with the source.
function assertSameCopy(fast, slow, source) {
  assert.equal(stableJson(fast), stableJson(slow));
  assert.equal(JSON.stringify(fast), JSON.stringify(slow));
  const seen = new Set();
  (function collect(v) { if (v && typeof v === "object") { seen.add(v); Object.values(v).forEach(collect); } })(source);
  (function walk(a, b) {
    if (!a || typeof a !== "object") return;
    assert.ok(!seen.has(a), "a copy shares an object with its source");
    assert.equal(Object.getPrototypeOf(a), Object.getPrototypeOf(b));
    assert.deepEqual(Reflect.ownKeys(a), Reflect.ownKeys(b));
    for (const k of Object.keys(a)) walk(a[k], b[k]);
  })(fast, slow);
}

test("sameJson equals the canonical-text comparison on 200,000 generated pairs", () => {
  const rng = random(20261206);
  let equal = 0;
  for (let i = 0; i < 200_000; i++) {
    const a = tree(rng), b = rng() < 0.6 ? variant(rng, a) : tree(rng);
    const fast = outcome(() => sameJson(a, b)), slow = outcome(() => original.same(a, b));
    assert.deepEqual(fast, slow, `pair ${i}`);
    if (slow.value) equal++;
  }
  assert.ok(equal > 40_000, `too few equal pairs to test the equal answer: ${equal}`);
});

test("jsonCopy equals JSON.parse(stableJson(v)) on 200,000 generated trees", () => {
  const rng = random(7);
  for (let i = 0; i < 200_000; i++) {
    const v = tree(rng);
    const fast = outcome(() => jsonCopy(v)), slow = outcome(() => original.copy(v));
    if (slow.error) assert.equal(fast.error, slow.error, `tree ${i}`);
    else assertSameCopy(fast.value, slow.value, v);
  }
});

test("fixed edge cases: numbers, absent values, keys, prototypes and exotic objects", () => {
  class Thing { constructor() { this.a = 1; } }
  const sparse = [1, , 3];  // eslint-disable-line no-sparse-arrays
  const withProto = JSON.parse('{"__proto__":{"x":1},"a":2}');
  const deep = [];
  let cursor = deep;
  for (let i = 0; i < 500; i++) { const next = { k: [] }; cursor.push(next); cursor = next.k; }
  const shared = { s: 1 };
  const cases = [
    [0, -0], [NaN, null], [Infinity, null], [-Infinity, NaN], [1e21, 1e21], [5e-324, 0],
    [Number.MAX_SAFE_INTEGER, Number.MAX_SAFE_INTEGER + 1], [undefined, undefined],
    [undefined, null], [() => 1, undefined], [Symbol("a"), undefined], [{ a: undefined }, {}],
    [{ a: () => 1 }, {}], [{ a: Symbol("s") }, { a: undefined }], [[undefined], [null]],
    [[() => 1], [null]], [sparse, [1, null, 3]], [sparse, [1, undefined, 3]], [[], {}], [{}, []],
    [{ b: 1, a: 2 }, { a: 2, b: 1 }], [{ "10": 1, "9": 2 }, { "9": 2, "10": 1 }],
    [{ "01": 1 }, { "1": 1 }], [{ "4294967295": 1, "4294967294": 2 }, { "4294967294": 2, "4294967295": 1 }],
    [withProto, JSON.parse('{"a":2,"__proto__":{"x":1}}')], [withProto, { a: 2 }],
    [{ "": 1 }, { "": 1 }], [{ "\ud800": 1 }, { "\udc00": 1 }], ["\ud800", "\udc00"],
    [Object.create(null), {}], [new Date(0), {}], [new Map([[1, 2]]), {}], [new Thing(), { a: 1 }],
    [{ toJSON: () => 5 }, 5], [{ x: { toJSON: () => 5 } }, { x: 5 }], [deep, deep],
    [{ a: shared, b: shared }, { a: { s: 1 }, b: { s: 1 } }], [1n, 1n], [{ a: 1n }, { a: 2 }],
    [1, { a: 1 }], ["x", [1]], [null, {}], [null, []], [true, [true]],
  ];
  for (const [a, b] of cases) {
    for (const [x, y] of [[a, b], [b, a], [a, a]]) {
      assert.deepEqual(outcome(() => sameJson(x, y)), outcome(() => original.same(x, y)));
    }
    for (const v of [a, b]) {
      const fast = outcome(() => jsonCopy(v)), slow = outcome(() => original.copy(v));
      if (slow.error) assert.equal(fast.error, slow.error);
      else assertSameCopy(fast.value, slow.value, v);
    }
  }
  const copied = jsonCopy(withProto);
  assert.ok(Object.hasOwn(copied, "__proto__") && Object.getPrototypeOf(copied) === Object.prototype);
});

test("sortBy gives the comparator sort's order, ties and all, and its errors", () => {
  const rng = random(11);
  for (let i = 0; i < 20_000; i++) {
    const n = Math.floor(rng() * 12);
    const items = Array.from({ length: n }, (_, j) => ({ key: tree(rng, 3), j }));
    const keyOf = item => stableJson(item.key) ?? "";
    const fast = sortBy(items.slice(), keyOf), slow = original.sort(items.slice(), keyOf);
    assert.deepEqual(fast.map(x => x.j), slow.map(x => x.j));
  }
  const many = Array.from({ length: 200 }, (_, j) => ({ k: j % 3, j }));
  assert.deepEqual(sortBy(many.slice(), x => x.k).map(x => x.j),
    original.sort(many.slice(), x => x.k).map(x => x.j));
  // Holes and undefined items: placed last, never compared, as sort does.
  for (let i = 0; i < 5_000; i++) {
    const n = Math.floor(rng() * 10);
    const items = new Array(n);
    for (let j = 0; j < n; j++) {
      const r = rng();
      if (r < 0.2) continue;  // a hole
      items[j] = r < 0.35 ? undefined : { k: Math.floor(rng() * 3), j };
    }
    const keyOf = item => item.k;
    const fast = sortBy(items.slice(), keyOf), slow = original.sort(items.slice(), keyOf);
    assert.equal(fast.length, slow.length);
    for (let j = 0; j < n; j++) {
      assert.equal(j in fast, j in slow);
      assert.equal(fast[j], slow[j]);
    }
  }
  const array = [3, 1, 2];
  assert.equal(sortBy(array, x => x), array);  // sorted in place, like Array.prototype.sort
  assert.deepEqual(array, [1, 2, 3]);
  for (const bad of [undefined, null, {}, "abc"]) {
    assert.deepEqual(outcome(() => sortBy(bad, x => x)), outcome(() => original.sort(bad, x => x)));
  }
  // Fewer than two items: the comparator (here throwing) is never called, as in sort.
  assert.deepEqual(sortBy([1n], x => stableJson(x)), [1n]);
  assert.deepEqual(outcome(() => sortBy([1n, 2n], x => stableJson(x))),
    outcome(() => original.sort([1n, 2n], x => stableJson(x))));
});
