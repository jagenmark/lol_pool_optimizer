const state = {
  patch: null,
  rank: null,
  manifest: null,
  estimator: "eb",
  data: null,
  selected: new Set(),
  forced: new Set(),
  search: "",
  result: null,
  initialized: false,
};

const el = (id) => document.getElementById(id);
const adaptiveLayout = true;
const pct = (value, digits = 2) => value == null || Number.isNaN(value) ? "n/a" : `${(value * 100).toFixed(digits)}%`;
const number = (value) => value == null ? "n/a" : Number(value).toLocaleString();
const escapeHtml = (value) => String(value).replace(/[&<>"']/g, (char) => ({
  "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#039;",
}[char]));

function iconPath(champion) {
  const record = state.data?.champions.find((item) => item.name === champion);
  return record?.icon ? `assets/champion_icons/${encodeURIComponent(record.icon)}` : null;
}

function initials(name) {
  return name.split(/\s+/).slice(0, 2).map((part) => part[0]).join("").toUpperCase();
}

function iconHtml(champion, className = "champion-icon") {
  const path = iconPath(champion);
  return path
    ? `<img class="${className}" src="${path}" alt="">`
    : `<span class="${className} placeholder-icon">${escapeHtml(initials(champion))}</span>`;
}

function championRecord(name) {
  return state.data.champions.find((champion) => champion.name === name) || {};
}

function minimumPickrate() {
  const value = Number(el("minimum-pickrate").value);
  return Number.isFinite(value) && value >= 0 ? value / 100 : null;
}

function eligibleCandidates() {
  const threshold = minimumPickrate();
  if (threshold == null) return [];
  return [...state.selected].filter((champion) => {
    const pickrate = championRecord(champion).pickrate;
    return state.forced.has(champion)
      || (Number.isFinite(pickrate) && pickrate >= threshold);
  });
}

function rankOptions(patch) {
  return state.manifest?.datasets?.[patch] || {};
}

function renderRankOptions(patch, preferredRank = state.rank) {
  const ranks = rankOptions(patch);
  const ids = Object.keys(ranks);
  const selected = ids.includes(preferredRank) ? preferredRank : ids[0];
  el("rank-select").innerHTML = ids.map((rank) =>
    `<option value="${escapeHtml(rank)}"${rank === selected ? " selected" : ""}>${escapeHtml(ranks[rank].label)}</option>`
  ).join("");
  return selected;
}

async function loadDataset(patch, rank) {
  setStatus("Loading patch data...", "busy");
  try {
    const dataset = rankOptions(patch)[rank];
    if (!dataset) throw new Error(`No dataset is available for ${patch} / ${rank}`);
    const response = await fetch(`data/${dataset.file}`);
    if (!response.ok) throw new Error(`Patch data returned ${response.status}`);
    const previous = state.selected;
    const previousForced = state.forced;
    state.data = await response.json();
    state.patch = patch;
    state.rank = rank;
    const available = new Set(state.data.champions.map((champion) => champion.name));
    state.selected = state.initialized
      ? new Set([...previous].filter((champion) => available.has(champion)))
      : new Set(available);
    state.forced = new Set(
      [...previousForced].filter((champion) => state.selected.has(champion))
    );
    state.initialized = true;
    state.result = null;
    renderPicker();
    resetResults();
    setStatus("Ready");
  } catch (error) {
    setRunStatus(`Could not load patch data: ${error.message}`, true);
    setStatus("Data error");
  }
}

function renderPicker() {
  const champions = state.data?.champions || [];
  const selected = [...state.selected].sort((a, b) => a.localeCompare(b));
  const forced = [...state.forced].sort((a, b) => a.localeCompare(b));
  const threshold = minimumPickrate();
  const eligibleCount = threshold == null ? 0 : eligibleCandidates().length;
  el("candidate-count").textContent = threshold > 0
    ? `${eligibleCount} eligible · ${selected.length} selected`
    : `${selected.length} / ${champions.length}`;

  el("selected-champions").innerHTML = selected.length
    ? selected.map((champion) => `
      <div class="selected-chip">
        ${iconHtml(champion)}
        <span>${escapeHtml(champion)}</span>
        <button class="chip-remove" type="button" data-remove="${escapeHtml(champion)}" aria-label="Remove ${escapeHtml(champion)}">&times;</button>
      </div>`).join("")
    : `<span class="selected-empty">No champions selected.</span>`;

  const query = state.search.trim().toLowerCase();
  const available = champions.filter((champion) =>
    !state.selected.has(champion.name) && champion.name.toLowerCase().includes(query)
  );
  el("available-champions").innerHTML = available.length
    ? available.map((champion) => `
      <div class="available-row" role="button" tabindex="0" data-add="${escapeHtml(champion.name)}" aria-label="Add ${escapeHtml(champion.name)}">
        ${iconHtml(champion.name)}
        <span class="available-name">${escapeHtml(champion.name)}</span>
        <span class="available-stat">${pct(champion.pickrate)}</span>
        <span class="add-button" aria-hidden="true">+</span>
      </div>`).join("")
    : `<div class="selected-empty">${query ? "No excluded champions match your search." : "Every champion is currently included."}</div>`;

  const forceable = selected.filter((champion) => !state.forced.has(champion));
  el("force-champion-select").innerHTML = forceable.length
    ? forceable.map((champion) => `<option value="${escapeHtml(champion)}">${escapeHtml(champion)}</option>`).join("")
    : `<option value="">No available champions</option>`;
  el("force-champion-add").disabled = !forceable.length;
  el("forced-count").textContent = forced.length;
  el("forced-champions").innerHTML = forced.length
    ? forced.map((champion) => `
      <div class="selected-chip forced-chip">
        ${iconHtml(champion)}
        <span>${escapeHtml(champion)}</span>
        <button class="chip-remove" type="button" data-unforce="${escapeHtml(champion)}" aria-label="Make ${escapeHtml(champion)} optional">&times;</button>
      </div>`).join("")
    : `<span class="selected-empty">No required champions.</span>`;
}

function resetResults() {
  el("results").hidden = true;
  el("empty-state").hidden = false;
  el("search-badge").textContent = "Ready";
  el("search-badge").className = "status-badge";
  if (adaptiveLayout) document.body.classList.remove("has-results", "adaptive-editing");
}

function setRunStatus(message, isError = false) {
  el("run-status").textContent = message;
  el("run-status").className = `run-status${isError ? " error" : ""}`;
}

function setStatus(message, type = "") {
  el("search-badge").textContent = message;
  el("search-badge").className = `status-badge${type ? ` ${type}` : ""}`;
}

function buildLookups() {
  return RobustScoring.buildLookups(state.data, state.estimator);
}

function scoreChampion(champion, lookups) {
  return RobustScoring.scorePool([champion], lookups, state.manifest.scoring_defaults).score;
}

function scorePool(pool, lookups) {
  return RobustScoring.scorePool(pool, lookups, state.manifest.scoring_defaults).score;
}

function combinations(items, size) {
  const result = [];
  const current = [];
  function visit(start) {
    if (current.length === size) {
      result.push([...current]);
      return;
    }
    for (let index = start; index <= items.length - (size - current.length); index += 1) {
      current.push(items[index]);
      visit(index + 1);
      current.pop();
    }
  }
  visit(0);
  return result;
}

function chooseCount(n, k) {
  if (k < 0 || k > n) return 0;
  const short = Math.min(k, n - k);
  let result = 1;
  for (let i = 1; i <= short; i += 1) result = result * (n - short + i) / i;
  return Math.round(result);
}

function completePool(forced, optional) {
  return [...forced, ...optional].sort((a, b) => a.localeCompare(b));
}

function topPoolsExact(candidates, poolSize, forced, lookups, topN = 5) {
  const optional = candidates.filter((champion) => !forced.includes(champion));
  const optionalSize = poolSize - forced.length;
  const best = [];
  for (const complement of combinations(optional, optionalSize)) {
    const pool = completePool(forced, complement);
    const score = scorePool(pool, lookups);
    if (score == null) continue;
    best.push({ pool, score, label: pool.join(", ") });
  }
  return best.sort((a, b) => b.score - a.score || a.label.localeCompare(b.label)).slice(0, topN);
}

function topPoolsBeam(candidates, poolSize, forced, lookups, topN = 5) {
  const optional = candidates.filter((champion) => !forced.includes(champion));
  const optionalSize = poolSize - forced.length;
  const beamWidth = Math.max(1000, topN * 10);
  let beam = [[]];
  for (let depth = 0; depth < optionalSize; depth += 1) {
    const expanded = [];
    for (const partial of beam) {
      const start = partial.length ? optional.indexOf(partial.at(-1)) + 1 : 0;
      for (let index = start; index < optional.length; index += 1) {
        const complement = [...partial, optional[index]];
        const pool = completePool(forced, complement);
        const score = scorePool(pool, lookups);
        if (score != null) expanded.push({ complement, pool, score, label: pool.join(", ") });
      }
    }
    expanded.sort((a, b) => b.score - a.score || a.label.localeCompare(b.label));
    beam = expanded.slice(0, beamWidth).map((item) => item.complement);
  }
  return beam
    .map((complement) => {
      const pool = completePool(forced, complement);
      return { pool, score: scorePool(pool, lookups), label: pool.join(", ") };
    })
    .sort((a, b) => b.score - a.score || a.label.localeCompare(b.label))
    .slice(0, topN);
}

function buildResult(candidates, poolSize, forced) {
  const lookups = buildLookups();
  const blindScores = candidates
    .map((champion) => ({ champion, score: scoreChampion(champion, lookups) }))
    .filter((row) => row.score != null)
    .sort((a, b) => b.score - a.score || a.champion.localeCompare(b.champion));
  const count = chooseCount(candidates.length - forced.length, poolSize - forced.length);
  const topPools = count <= 250000
    ? topPoolsExact(candidates, poolSize, forced, lookups)
    : topPoolsBeam(candidates, poolSize, forced, lookups);
  if (!topPools.length || !blindScores.length) throw new Error("No scorable pools could be generated.");

  const bestPool = topPools[0].pool;
  const bestScoreResult = RobustScoring.scorePool(bestPool, lookups, state.manifest.scoring_defaults);
  const counterRows = lookups.frequencies.map((enemy) => {
    const values = bestPool.map((champion) => ({
      champion,
      value: champion === enemy.enemy ? null : lookups.matchup.get(`${champion}\u0000${enemy.enemy}`) ?? null,
    }));
    const usable = values.filter((item) => item.value != null);
    const max = usable.length ? Math.max(...usable.map((item) => item.value)) : null;
    return { ...enemy, values, best: new Set(usable.filter((item) => Math.abs(item.value - max) < 1e-12).map((item) => item.champion)) };
  });

  const responsibility = new Map(bestPool.map((champion) => [champion, 0]));
  for (const row of counterRows) {
    if (!row.best.size) continue;
    const winner = bestPool.find((champion) => row.best.has(champion));
    responsibility.set(winner, responsibility.get(winner) + row.frequency);
  }
  const coveredMass = [...responsibility.values()].reduce((sum, value) => sum + value, 0);

  const appearances = new Map();
  for (const entry of topPools) {
    for (const champion of entry.pool) appearances.set(champion, (appearances.get(champion) || 0) + 1);
  }
  const poolStability = [...appearances].map(([champion, count]) => ({
    champion,
    count,
    share: count / topPools.length,
  })).sort((a, b) => b.count - a.count || a.champion.localeCompare(b.champion));

  const matchupCoverage = counterRows.map((row) => {
    const best = [...row.values]
      .filter((item) => item.value != null)
      .sort((a, b) => b.value - a.value || a.champion.localeCompare(b.champion))[0];
    return best ? { enemy: row.enemy, frequency: row.frequency, champion: best.champion, value: best.value } : null;
  }).filter(Boolean);
  const hardestMatchups = [...matchupCoverage]
    .sort((a, b) => a.value - b.value || b.frequency - a.frequency || a.enemy.localeCompare(b.enemy))
    .slice(0, 8);
  const recommendedBans = matchupCoverage.map((row) => ({
    ...row,
    weightedDeficit: row.frequency * Math.max(0, topPools[0].score - row.value),
  })).sort((a, b) => b.weightedDeficit - a.weightedDeficit
      || b.frequency - a.frequency
      || a.value - b.value
      || a.enemy.localeCompare(b.enemy))
    .slice(0, 3);

  const skipped = [];
  let removedMass = 0;
  for (const row of counterRows) {
    for (const item of row.values) {
      if (item.champion !== row.enemy && item.value == null) {
        skipped.push({ pool: item.champion, enemy: row.enemy, reason: "missing matchup value", frequency: row.frequency });
      }
    }
    if (!row.values.some((item) => item.champion !== row.enemy && item.value != null)) removedMass += row.frequency;
  }

  return {
    lookups,
    candidates,
    forced,
    poolSize,
    blindScores,
    topPools,
    bestPool,
    bestScore: topPools[0].score,
    bestScoreResult,
    epsilonPools: topPools.filter((row) => topPools[0].score - row.score <= 0.001 + 1e-15),
    bestBlind: blindScores[0],
    counterRows,
    poolStability,
    hardestMatchups,
    recommendedBans,
    responsibility: [...responsibility].map(([champion, mass]) => ({
      champion,
      mass,
      share: coveredMass ? mass / coveredMass : 0,
    })).sort((a, b) => b.share - a.share || a.champion.localeCompare(b.champion)),
    exclusions: { skipped, removedMass },
    searchMethod: count <= 250000 ? `Exact search, ${count.toLocaleString()} pools` : `Approximate beam search, ${count.toLocaleString()} possible pools`,
  };
}

function colorForWinrate(value) {
  if (value == null) return "#20252c";
  const distance = Math.min(Math.abs(value - 0.5) / 0.12, 1);
  if (value < 0.5) {
    const light = 28 + (1 - distance) * 8;
    const saturation = 22 + distance * 24;
    return `hsl(7 ${saturation}% ${light}%)`;
  }
  const light = 27 + (1 - distance) * 9;
  const saturation = 20 + distance * 28;
  return `hsl(126 ${saturation}% ${light}%)`;
}

function renderResult() {
  const result = state.result;
  if (adaptiveLayout) document.body.classList.add("has-results");
  document.body.classList.remove("adaptive-editing");
  el("empty-state").hidden = true;
  el("results").hidden = false;
  el("best-score").textContent = pct(result.bestScore);
  el("best-blind").textContent = result.bestBlind.champion;
  el("blind-score").textContent = pct(result.bestBlind.score);
  el("result-patch").textContent = state.patch;
  el("result-rank").textContent = state.data.rank_label || state.rank;
  el("result-candidates").textContent = result.forced.length
    ? `${result.candidates.length} (${result.forced.length} required)`
    : result.candidates.length;
  el("result-coverage").textContent = `${pct(result.bestScoreResult.direct_coverage, 1)} / ${pct(result.bestScoreResult.imputed_coverage, 1)} / ${pct(result.bestScoreResult.fallback_coverage, 1)}`;
  el("result-estimator").textContent = `${state.estimator.toUpperCase()} (α=${state.data.estimator.eb_alpha})`;
  setStatus(`${result.searchMethod}; ${result.epsilonPools.length} pool(s) in the 0.10-point tier`, "success");

  el("best-pool").innerHTML = result.bestPool.map((champion) => `
    <div class="pool-item">
      ${iconHtml(champion)}
      <div><strong>${escapeHtml(champion)}${result.forced.includes(champion) ? ` <small class="required-label">required</small>` : ""}</strong><span>${pct(scoreChampion(champion, result.lookups))} blind score</span></div>
    </div>`).join("");

  el("top-pools-body").innerHTML = result.topPools.map((pool, index) => {
    const delta = pool.score - result.bestScore;
    const deltaClass = delta < -1e-12 ? "delta-negative" : delta > 1e-12 ? "delta-positive" : "";
    const display = Math.abs(delta) < 0.0000005 ? "0.00%" : `${delta >= 0 ? "+" : ""}${(delta * 100).toFixed(2)}%`;
    return `<tr><td>${index + 1}</td><td>${escapeHtml(pool.label)}</td><td class="numeric">${pct(pool.score)}</td><td class="numeric ${deltaClass}">${display}</td></tr>`;
  }).join("");

  renderExclusions();
  renderPoolStability();
  renderMatrix();
  renderHardestMatchups();
  renderRecommendedBans();
  renderResponsibility();
  renderDiagnosticSelect();
  renderDiagnostics();
}

function renderPoolStability() {
  const total = state.result.topPools.length;
  el("pool-stability-chart").innerHTML = state.result.poolStability.map((row) => `
    <div class="bar-row" title="${escapeHtml(row.champion)} appears in ${row.count} of the top ${total} pools">
      <div class="bar-label">${iconHtml(row.champion)}<span>${escapeHtml(row.champion)}</span></div>
      <div class="bar-track"><div class="bar-fill" style="width:${row.share * 100}%"></div></div>
      <div class="bar-value">${row.count}/${total}</div>
    </div>`).join("");
}

function renderHardestMatchups() {
  const min = 0.35;
  const max = 0.65;
  el("hardest-matchups-chart").innerHTML = state.result.hardestMatchups.map((row) => {
    const position = Math.max(0, Math.min(100, (row.value - min) / (max - min) * 100));
    const tone = row.value < 0.5 ? "weak" : row.value < 0.52 ? "even" : "strong";
    const label = `${row.enemy}: ${row.champion} is the best answer at ${pct(row.value, 1)}`;
    return `
      <div class="gap-row" title="${escapeHtml(label)}">
        <div class="gap-enemy">${iconHtml(row.enemy)}<span>${escapeHtml(row.enemy)}<small>${pct(row.frequency, 1)} of field</small></span></div>
        <div class="gap-answer"><span>covered by</span>${iconHtml(row.champion)}<strong>${escapeHtml(row.champion)}</strong></div>
        <div class="gap-track" aria-label="${escapeHtml(label)}"><i></i><b class="${tone}" style="left:${position}%"></b></div>
        <div class="gap-value">${pct(row.value, 1)}</div>
      </div>`;
  }).join("");
}

function renderRecommendedBans() {
  el("recommended-bans").innerHTML = state.result.recommendedBans.map((row, index) => `
    <div class="ban-row" title="${escapeHtml(`${pct(row.frequency, 1)} field share × ${pct(Math.max(0, state.result.bestScore - row.value), 1)} below the pool score`)}">
      <span class="ban-rank">${index + 1}</span>
      ${iconHtml(row.enemy)}
      <div class="ban-name"><strong>${escapeHtml(row.enemy)}</strong><small>${pct(row.frequency, 1)} of field</small></div>
      <div class="ban-answer"><span>best answer</span><strong>${escapeHtml(row.champion)} · ${pct(row.value, 1)}</strong></div>
      <div class="ban-penalty"><span>weighted drag</span><strong>${(row.weightedDeficit * 100).toFixed(3)} pts</strong></div>
    </div>`).join("");
}

function renderExclusions() {
  const data = state.result.exclusions;
  el("exclusion-section").hidden = !data.skipped.length;
  if (!data.skipped.length) return;
  const missingCount = data.skipped.filter((row) => row.reason === "missing matchup value").length;
  el("exclusion-details").innerHTML = `
    <div class="exclusion-summary">
      <div><span>Missing values</span><strong>${missingCount}</strong></div>
      <div><span>Missing frequencies</span><strong>0</strong></div>
      <div><span>Enemy mass without a direct value</span><strong>${pct(data.removedMass)}</strong></div>
    </div>
    <div class="table-wrap"><table>
      <thead><tr><th>Pool champion</th><th>Enemy champion</th><th>Reason</th><th>Original frequency</th></tr></thead>
      <tbody>${data.skipped.map((row) => `<tr><td>${escapeHtml(row.pool)}</td><td>${escapeHtml(row.enemy)}</td><td>${escapeHtml(row.reason)}</td><td>${pct(row.frequency)}</td></tr>`).join("")}</tbody>
    </table></div>`;
}

function matrixTemplateColumns() {
  return `190px repeat(${state.result.bestPool.length}, 132px)`;
}

function renderMatrix() {
  const result = state.result;
  const columns = matrixTemplateColumns();
  const header = `
    <div class="matrix-header" style="grid-template-columns:${columns}">
      <div class="matrix-header-cell matrix-corner">Enemy champion</div>
      ${result.bestPool.map((champion) => `<div class="matrix-header-cell">${iconHtml(champion)}<span>${escapeHtml(champion)}</span></div>`).join("")}
    </div>`;
  const body = result.counterRows.map((row) => `
    <div class="matrix-row" style="grid-template-columns:${columns}">
      <div class="enemy-label">${iconHtml(row.enemy)}<span>${escapeHtml(row.enemy)}</span><small>${pct(row.frequency)}</small></div>
      ${row.values.map((item) => {
        const best = row.best.has(item.champion);
        const title = `${row.enemy} vs ${item.champion}: ${pct(item.value)}${best ? ", best option" : ""}`;
        return `<div class="matchup-cell${best ? " best" : ""}${item.value == null ? " missing" : ""}" style="background:${colorForWinrate(item.value)}" title="${escapeHtml(title)}">${item.value == null ? "&mdash;" : pct(item.value, 1)}</div>`;
      }).join("")}
    </div>`).join("");
  el("counterpick-matrix").innerHTML = `<div class="matrix-horizontal-scroll">${header}<div class="matrix-body">${body}</div></div>`;
}

function renderResponsibility() {
  el("responsibility-chart").innerHTML = state.result.responsibility.map((row) => `
    <div class="bar-row">
      <div class="bar-label">${iconHtml(row.champion)}<span>${escapeHtml(row.champion)}</span></div>
      <div class="bar-track"><div class="bar-fill" style="width:${row.share * 100}%"></div></div>
      <div class="bar-value">${pct(row.share, 1)}</div>
    </div>`).join("");
}

function renderDiagnosticSelect() {
  const select = el("diagnostic-champion");
  const existing = select.value;
  select.innerHTML = state.result.candidates
    .map((champion) => `<option${champion === state.result.bestBlind.champion ? " selected" : ""}>${escapeHtml(champion)}</option>`)
    .join("");
  if (state.result.candidates.includes(existing)) select.value = existing;
}

function diagnosticData(champion) {
  const record = championRecord(champion);
  const blind = state.result.blindScores.find((row) => row.champion === champion)?.score ?? null;
  const contributions = state.result.lookups.frequencies.map((enemy) => {
    const winrate = champion === enemy.enemy ? null : state.result.lookups.matchup.get(`${champion}\u0000${enemy.enemy}`) ?? null;
    return {
      enemy: enemy.enemy,
      frequency: enemy.frequency,
      winrate,
      contribution: winrate == null ? null : enemy.frequency * winrate,
      games: state.result.lookups.matchupGames.get(`${champion}\u0000${enemy.enemy}`) ?? null,
    };
  }).filter((row) => row.contribution != null).sort((a, b) => b.contribution - a.contribution);
  return { record, blind, contributions };
}

function renderDiagnostics() {
  if (!state.result) return;
  const champion = el("diagnostic-champion").value || state.result.bestBlind.champion;
  const data = diagnosticData(champion);
  const metrics = [
    ["Blind score", pct(data.blind)],
    ["Patch winrate", pct(data.record.winrate)],
    ["Pickrate", pct(data.record.pickrate)],
    ["Banrate", pct(data.record.banrate)],
    ["Total games", number(data.record.total_games)],
    ["Scored matchups", data.contributions.length],
    ["Worst 10 mean", worstMean(data.contributions)],
    ["Weighted CVaR 10", weightedCvar(data.contributions)],
  ];
  el("diagnostic-metrics").innerHTML = metrics.map(([label, value]) => `
    <div class="diagnostic-metric"><span>${label}</span><strong>${value}</strong></div>`).join("");

  const top = data.contributions.slice(0, 10);
  const max = Math.max(...top.map((row) => row.contribution), 0);
  el("contribution-chart").innerHTML = top.map((row) => `
    <div class="bar-row">
      <div class="bar-label">${iconHtml(row.enemy)}<span>${escapeHtml(row.enemy)}</span></div>
      <div class="bar-track"><div class="bar-fill" style="width:${max ? row.contribution / max * 100 : 0}%"></div></div>
      <div class="bar-value">${(row.contribution * 100).toFixed(2)}</div>
    </div>`).join("");
  renderProfile(champion, data.contributions);
}

function worstMean(contributions) {
  const values = contributions.map((row) => row.winrate).sort((a, b) => a - b).slice(0, 10);
  return values.length ? pct(values.reduce((sum, value) => sum + value, 0) / values.length) : "n/a";
}

function weightedCvar(contributions) {
  const rows = [...contributions].sort((a, b) => a.winrate - b.winrate);
  const target = rows.reduce((sum, row) => sum + row.frequency, 0) * 0.1;
  let mass = 0;
  let weighted = 0;
  for (const row of rows) {
    const used = Math.min(row.frequency, target - mass);
    if (used <= 0) break;
    weighted += used * row.winrate;
    mass += used;
  }
  return mass ? pct(weighted / mass) : "n/a";
}

function renderProfile(champion, contributions) {
  const advanced = el("advanced-toggle").checked;
  el("advanced-analysis").hidden = !advanced;
  if (!advanced) return;
  const averages = new Map();
  for (const enemy of state.result.lookups.frequencies) {
    const values = state.result.candidates
      .filter((candidate) => candidate !== enemy.enemy)
      .map((candidate) => state.result.lookups.matchup.get(`${candidate}\u0000${enemy.enemy}`))
      .filter((value) => value != null);
    averages.set(enemy.enemy, values.length ? enemy.frequency * values.reduce((a, b) => a + b, 0) / values.length : null);
  }
  const rows = contributions.slice(0, 20).map((row) => {
    const baseline = averages.get(row.enemy);
    const delta = baseline == null ? null : row.contribution - baseline;
    return `<tr><td>${escapeHtml(row.enemy)}</td><td class="numeric">${(row.contribution * 100).toFixed(3)}</td><td class="numeric">${baseline == null ? "n/a" : (baseline * 100).toFixed(3)}</td><td class="numeric ${delta >= 0 ? "profile-positive" : "profile-negative"}">${delta == null ? "n/a" : `${delta >= 0 ? "+" : ""}${(delta * 100).toFixed(3)}`}</td></tr>`;
  }).join("");
  el("profile-chart").innerHTML = `<div class="table-wrap"><table class="profile-table"><thead><tr><th>Enemy</th><th>Champion contribution</th><th>Candidate baseline</th><th>Delta</th></tr></thead><tbody>${rows}</tbody></table></div>`;
}

async function runOptimizer() {
  const threshold = minimumPickrate();
  if (threshold == null) return setRunStatus("Minimum pick rate must be zero or higher.", true);
  const candidates = eligibleCandidates().sort((a, b) => a.localeCompare(b));
  const forced = [...state.forced].sort((a, b) => a.localeCompare(b));
  const poolSize = Number(el("pool-size").value);
  if (!state.selected.size) return setRunStatus("Select at least one candidate champion.", true);
  if (!candidates.length) return setRunStatus("No selected champions meet the minimum pick-rate filter.", true);
  if (!Number.isInteger(poolSize) || poolSize < 1) return setRunStatus("Pool size must be a positive integer.", true);
  if (poolSize > candidates.length) return setRunStatus(`Pool size ${poolSize} is larger than the ${candidates.length} eligible candidates.`, true);
  if (forced.length > poolSize) return setRunStatus(`Pool size ${poolSize} cannot include all ${forced.length} required champions.`, true);

  const button = el("run-optimizer");
  button.disabled = true;
  button.innerHTML = "<span>Optimizing...</span>";
  setRunStatus("");
  setStatus("Optimizing...", "busy");
  await new Promise((resolve) => setTimeout(resolve, 20));
  try {
    state.result = buildResult(candidates, poolSize, forced);
    renderResult();
    if (window.matchMedia("(max-width: 820px)").matches) {
      el("results").scrollIntoView({ behavior: "smooth", block: "start" });
    }
  } catch (error) {
    setRunStatus(`Optimizer could not run: ${error.message}`, true);
    setStatus("Error");
  } finally {
    button.disabled = false;
    button.innerHTML = "<span>Optimize pool</span>";
  }
}

el("patch-select").addEventListener("change", (event) => {
  const patch = event.target.value;
  const rank = renderRankOptions(patch);
  loadDataset(patch, rank);
});
el("rank-select").addEventListener("change", (event) => {
  loadDataset(el("patch-select").value, event.target.value);
});
el("include-all").addEventListener("click", () => {
  state.selected = new Set(state.data.champions.map((champion) => champion.name));
  renderPicker();
});
el("exclude-all").addEventListener("click", () => {
  state.selected.clear();
  state.forced.clear();
  renderPicker();
});
el("minimum-pickrate").addEventListener("input", renderPicker);
el("champion-search").addEventListener("input", (event) => {
  state.search = event.target.value;
  renderPicker();
});
el("champion-search").addEventListener("keydown", (event) => {
  if (event.key !== "Enter") return;
  const query = state.search.trim().toLowerCase();
  const match = state.data.champions.find((champion) =>
    !state.selected.has(champion.name) && champion.name.toLowerCase().includes(query)
  );
  if (!match) return;
  state.selected.add(match.name);
  state.search = "";
  event.currentTarget.value = "";
  renderPicker();
});
el("pool-size").addEventListener("keydown", (event) => {
  if (event.key === "Enter") runOptimizer();
});
el("selected-champions").addEventListener("click", (event) => {
  const button = event.target.closest("[data-remove]");
  if (!button) return;
  state.selected.delete(button.dataset.remove);
  state.forced.delete(button.dataset.remove);
  renderPicker();
});
el("available-champions").addEventListener("click", (event) => {
  const row = event.target.closest(".available-row[data-add]");
  if (!row) return;
  state.selected.add(row.dataset.add);
  renderPicker();
});
el("force-champion-add").addEventListener("click", () => {
  const champion = el("force-champion-select").value;
  if (!champion) return;
  state.forced.add(champion);
  renderPicker();
});
el("forced-champions").addEventListener("click", (event) => {
  const button = event.target.closest("[data-unforce]");
  if (!button) return;
  state.forced.delete(button.dataset.unforce);
  renderPicker();
});
el("available-champions").addEventListener("keydown", (event) => {
  if (event.key !== "Enter" && event.key !== " ") return;
  const row = event.target.closest(".available-row[data-add]");
  if (!row) return;
  event.preventDefault();
  state.selected.add(row.dataset.add);
  renderPicker();
});
el("run-optimizer").addEventListener("click", runOptimizer);
el("diagnostic-champion").addEventListener("change", renderDiagnostics);
el("advanced-toggle").addEventListener("change", renderDiagnostics);
el("exclusion-toggle").addEventListener("click", () => {
  const details = el("exclusion-details");
  const opening = details.hidden;
  details.hidden = !opening;
  el("exclusion-toggle").textContent = opening ? "Hide details" : "Show details";
  el("exclusion-toggle").setAttribute("aria-expanded", String(opening));
});

function initializeAdaptiveLayout() {
  if (!adaptiveLayout) return;
  document.body.classList.add("adaptive-layout");

  const intro = document.createElement("div");
  intro.className = "adaptive-setup-intro";
  intro.innerHTML = `<h1>Build your champion pool</h1>`;
  el("patch-select").closest(".control-grid").before(intro);

  const editButton = document.createElement("button");
  editButton.className = "adaptive-edit-button";
  editButton.type = "button";
  editButton.setAttribute("aria-label", "Edit optimizer setup");
  editButton.innerHTML = `<span aria-hidden="true">&#9881;</span><small>Edit setup</small>`;
  editButton.addEventListener("click", () => document.body.classList.add("adaptive-editing"));
  document.querySelector(".sidebar").append(editButton);

  const backButton = document.createElement("button");
  backButton.className = "adaptive-back-button button button-secondary";
  backButton.type = "button";
  backButton.textContent = "Back to results";
  backButton.addEventListener("click", () => document.body.classList.remove("adaptive-editing"));
  el("run-optimizer").before(backButton);
}

async function initialize() {
  const response = await fetch("data/manifest.json");
  if (!response.ok) throw new Error(`Manifest returned ${response.status}`);
  state.manifest = await response.json();
  state.estimator = state.manifest.default_estimator;
  const select = el("patch-select");
  select.innerHTML = state.manifest.available_patches.map((patch) => `<option value="${patch}">${patch}</option>`).join("");
  select.value = state.manifest.default_patch;
  const rank = renderRankOptions(state.manifest.default_patch, state.manifest.default_rank);
  await loadDataset(state.manifest.default_patch, rank);
}
initializeAdaptiveLayout();
initialize().catch((error) => setRunStatus(`Could not initialize model artifacts: ${error.message}`, true));
