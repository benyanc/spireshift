// v2: engine-card-cost-types-v1's conversion without its audit evidence (converter v19).
// Resolve a declared DTO scalar before same-entity views are joined. This is
// representation normalization only; different costs must still conflict.

const object = value => value !== null && typeof value === 'object' && !Array.isArray(value);
const unsafe = key => ['__proto__','constructor','prototype'].includes(key);

function starCost(value) {
  if(value === null || value === 'X') return value;
  if(Number.isSafeInteger(value) && value >= 0) return String(value);
  if(typeof value === 'string' && /^(0|[1-9][0-9]*)$/u.test(value)
      && Number.isSafeInteger(Number(value))) return value;
  throw Error('Invalid declared public card star cost');
}
function visibleCard(row) {
  return object(row) && typeof row.entity_id === 'string'
    && typeof row.definition_id === 'string' && typeof row.cost === 'string'
    && typeof row.type === 'string' && typeof row.rarity === 'string'
    && typeof row.is_upgraded === 'boolean';
}

export function normalizeCardCosts(snapshot, reads) {
  function walk(value) {
    if(Array.isArray(value)) return value.map(walk);
    if(object(value)) {
      const result = {};
      for(const [key,item] of Object.entries(value)) {
        if(unsafe(key)) throw Error('Unsafe public scalar property');
        result[key] = walk(item);
      }
      if(visibleCard(value) && Object.hasOwn(value,'star_cost')) {
        result.star_cost = starCost(value.star_cost);
      }
      return result;
    }
    if(value === null || ['string','boolean'].includes(typeof value)
        || typeof value === 'number' && Number.isFinite(value)) return value;
    throw Error('Finite public scalar JSON required');
  }
  return walk({snapshot, reads});
}
