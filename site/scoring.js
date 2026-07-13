(function (root, factory) {
  const api = factory();
  if (typeof module === "object" && module.exports) module.exports = api;
  root.RobustScoring = api;
}(typeof globalThis !== "undefined" ? globalThis : this, function () {
  function buildLookups(artifact, estimator = "eb") {
    const matchup = new Map();
    const matchupGames = new Map();
    const provenance = new Map();
    for (const row of artifact.matchups) {
      const key = `${row.champion}\u0000${row.enemy}`;
      matchup.set(key, estimator === "raw" ? row.raw_winrate : row.eb_winrate);
      matchupGames.set(key, row.games);
      provenance.set(key, row.provenance);
    }
    return { matchup, matchupGames, provenance,
      frequencies: artifact.frequencies.filter((row) => Number.isFinite(row.frequency)) };
  }

  function scorePool(pool, lookups, config = {}) {
    const fallbackValue = config.fallback_value ?? 0.5;
    const missingStrategy = config.missing_strategy ?? "neutral";
    let weighted = 0, total = 0, direct = 0, imputed = 0, fallback = 0;
    const policy = [];
    for (const enemy of lookups.frequencies) {
      total += enemy.frequency;
      const values = [];
      for (const champion of pool) {
        if (champion === enemy.enemy) continue;
        const key = `${champion}\u0000${enemy.enemy}`;
        if (lookups.matchup.has(key)) values.push({ champion, value: lookups.matchup.get(key), provenance: "direct" });
        else if (missingStrategy === "error") throw new Error(`Missing matchup value for ${champion} vs ${enemy.enemy}`);
        else values.push({ champion, value: fallbackValue, provenance: "imputed" });
      }
      values.sort((a, b) => b.value - a.value || b.champion.localeCompare(a.champion));
      const selected = values[0] || { champion: null, value: fallbackValue, provenance: "fallback" };
      weighted += enemy.frequency * selected.value;
      if (selected.provenance === "direct") direct += enemy.frequency;
      else if (selected.provenance === "imputed") imputed += enemy.frequency;
      else fallback += enemy.frequency;
      policy.push({ enemy: enemy.enemy, frequency: enemy.frequency, ...selected });
    }
    return { score: weighted / total, direct_coverage: direct / total,
      imputed_coverage: imputed / total, fallback_coverage: fallback / total,
      total_enemy_frequency_mass: total, policy };
  }
  return { buildLookups, scorePool };
}));
