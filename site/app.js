const state = {
  catalog: null,
  patch: null,
  rank: null,
  data: null,
  selected: new Set(),
  forced: new Set(),
  search: "",
  result: null,
  initialized: false,
};

const el = (id) => document.getElementById(id);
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
  const value = Number(el("min-pickrate").value);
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

function patchRecord(patch) {
  return state.catalog?.patches.find((item) => item.id === patch);
}

function rankRecord(patch, rank) {
  return patchRecord(patch)?.ranks.find((item) => item.id === rank);
}

function renderRankOptions(patch, preferredRank) {
  const ranks = patchRecord(patch)?.ranks || [];
  const selected = ranks.some((rank) => rank.id === preferredRank)
    ? preferredRank
    : ranks[0]?.id;
  el("rank-select").innerHTML = ranks.map((rank) =>
    `<option value="${escapeHtml(rank.id)}"${rank.id === selected ? " selected" : ""}>${escapeHtml(rank.label)}</option>`
  ).join("");
  return selected;
}

async function loadDataset(patch, rank) {
  setStatus("Loading patch data...", "busy");
  try {
    const dataset = rankRecord(patch, rank);
    if (!dataset) throw new Error(`No data is available for ${patch} / ${rank}`);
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

async function initialize() {
  setStatus("Loading data catalog...", "busy");
  try {
    const response = await fetch("data/catalog.json");
    if (!response.ok) throw new Error(`Data catalog returned ${response.status}`);
    state.catalog = await response.json();
    el("patch-select").innerHTML = state.catalog.patches.map((patch) =>
      `<option value="${escapeHtml(patch.id)}">${escapeHtml(patch.id)}</option>`
    ).join("");
    const patch = state.catalog.defaultPatch || state.catalog.patches.at(-1)?.id;
    el("patch-select").value = patch;
    const rank = renderRankOptions(patch, state.catalog.defaultRank);
    await loadDataset(patch, rank);
  } catch (error) {
    setRunStatus(`Could not load data catalog: ${error.message}`, true);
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
    ? `${eligibleCount} eligible / ${selected.length} selected`
    : `${selected.length} / ${champions.length}`;
  el("forced-count").textContent = forced.length;

  el("selected-champions").innerHTML = selected.length
    ? selected.map((champion) => `
      <div class="selected-chip">
        ${iconHtml(champion)}
        <span>${escapeHtml(champion)}</span>
        <button class="chip-remove" type="button" data-remove="${escapeHtml(champion)}" aria-label="Remove ${escapeHtml(champion)}">×</button>
      </div>`).join("")
    : `<span class="selected-empty">No champions selected.</span>`;

  const query = state.search.trim().toLowerCase();
  const available = champions.filter((champion) =>
    !state.selected.has(champion.name) && champion.name.toLowerCase().includes(query)
  );
  el("available-champions").innerHTML = available.length
    ? available.map((champion) => `
      <div class="available-row">
        ${iconHtml(champion.name)}
        <span class="available-name">${escapeHtml(champion.name)}</span>
        <span class="available-stat">${pct(champion.pickrate)}</span>
        <button class="add-button" type="button" data-add="${escapeHtml(champion.name)}" aria-label="Add ${escapeHtml(champion.name)}">+</button>
      </div>`).join("")
    : `<div class="selected-empty">No matching champions available.</div>`;

  const forceable = champions
    .map((champion) => champion.name)
    .filter((champion) => !state.forced.has(champion))
    .sort((a, b) => a.localeCompare(b));
  el("force-champion-select").innerHTML = forceable.length
    ? forceable.map((champion) =>
      `<option value="${escapeHtml(champion)}">${escapeHtml(champion)}</option>`
    ).join("")
    : `<option value="">No candidates available</option>`;
  el("force-champion-add").disabled = !forceable.length;
  el("forced-champions").innerHTML = forced.length
    ? forced.map((champion) => `
      <div class="selected-chip forced-chip">
        ${iconHtml(champion)}
        <span>${escapeHtml(champion)}</span>
        <button class="chip-remove" type="button" data-unforce="${escapeHtml(champion)}" aria-label="Stop forcing ${escapeHtml(champion)}">×</button>
      </div>`).join("")
    : `<span class="selected-empty">No champions forced.</span>`;
}

function resetResults() {
  el("results").hidden = true;
  el("empty-state").hidden = false;
  el("search-badge").textContent = "Ready";
  el("search-badge").className = "status-badge";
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
  const matchup = new Map();
  const matchupGames = new Map();
  for (const row of state.data.matchups) {
    const key = `${row.champion}\u0000${row.enemy}`;
    matchup.set(key, row.winrate);
    matchupGames.set(key, row.games);
  }
  const frequencies = state.data.frequencies.filter((row) => Number.isFinite(row.frequency));
  return { matchup, matchupGames, frequencies };
}

function scoreChampion(champion, lookups) {
  let weighted = 0;
  let mass = 0;
  for (const enemy of lookups.frequencies) {
    if (champion === enemy.enemy) continue;
    const value = lookups.matchup.get(`${champion}\u0000${enemy.enemy}`);
    if (value == null) continue;
    weighted += enemy.frequency * value;
    mass += enemy.frequency;
  }
  return mass > 0 ? weighted / mass : null;
}

function scorePool(pool, lookups) {
  let weighted = 0;
  let mass = 0;
  for (const enemy of lookups.frequencies) {
    const values = pool
      .filter((champion) => champion !== enemy.enemy)
      .map((champion) => lookups.matchup.get(`${champion}\u0000${enemy.enemy}`))
      .filter((value) => value != null);
    if (!values.length) continue;
    weighted += enemy.frequency * Math.max(...values);
    mass += enemy.frequency;
  }
  return mass > 0 ? weighted / mass : null;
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

function completePool(forced, complement) {
  return [...forced, ...complement].sort((a, b) => a.localeCompare(b));
}

function topPoolsExact(candidates, poolSize, forced, lookups, topN = 5) {
  const optional = candidates.filter((champion) => !forced.includes(champion));
  const complementSize = poolSize - forced.length;
  const best = [];
  for (const complement of combinations(optional, complementSize)) {
    const pool = completePool(forced, complement);
    const score = scorePool(pool, lookups);
    if (score == null) continue;
    best.push({ pool, score, label: pool.join(", ") });
  }
  return best.sort((a, b) => b.score - a.score || a.label.localeCompare(b.label)).slice(0, topN);
}

function topPoolsBeam(candidates, poolSize, forced, lookups, topN = 5) {
  const optional = candidates.filter((champion) => !forced.includes(champion));
  const complementSize = poolSize - forced.length;
  const beamWidth = Math.max(1000, topN * 10);
  let beam = [[]];
  for (let depth = 0; depth < complementSize; depth += 1) {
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
  const candidateBlindScores = candidates
    .map((champion) => ({ champion, score: scoreChampion(champion, lookups) }))
    .filter((row) => row.score != null)
    .sort((a, b) => b.score - a.score || a.champion.localeCompare(b.champion));
  const count = chooseCount(
    candidates.length - forced.length,
    poolSize - forced.length
  );
  const topPools = count <= 250000
    ? topPoolsExact(candidates, poolSize, forced, lookups)
    : topPoolsBeam(candidates, poolSize, forced, lookups);
  if (!topPools.length || !candidateBlindScores.length) throw new Error("No scorable pools could be generated.");

  const bestPool = topPools[0].pool;
  const blindScores = candidateBlindScores.filter((row) =>
    bestPool.includes(row.champion)
  );
  if (!blindScores.length) throw new Error("The best pool has no scorable blind picks.");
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

  const skipped = [];
  let removedMass = 0;
  for (const row of counterRows) {
    for (const item of row.values) {
      if (item.champion === row.enemy) {
        skipped.push({ pool: item.champion, enemy: row.enemy, reason: "self matchup", frequency: row.frequency });
      } else if (item.value == null) {
        skipped.push({ pool: item.champion, enemy: row.enemy, reason: "missing matchup value", frequency: row.frequency });
      }
    }
    if (!row.values.some((item) => item.value != null)) removedMass += row.frequency;
  }

  return {
    lookups,
    candidates,
    poolSize,
    forced,
    blindScores,
    topPools,
    bestPool,
    bestScore: topPools[0].score,
    bestBlind: blindScores[0],
    counterRows,
    responsibility: [...responsibility].map(([champion, mass]) => ({
      champion,
      mass,
      share: coveredMass ? mass / coveredMass : 0,
    })).sort((a, b) => b.share - a.share || a.champion.localeCompare(b.champion)),
    exclusions: { skipped, removedMass },
    searchMethod: count <= 250000
      ? `Exact search, ${count.toLocaleString()} constrained pools`
      : `Beam search, ${count.toLocaleString()} possible constrained pools`,
  };
}

function mixColor(start, end, amount) {
  const channel = (index) => Math.round(
    start[index] + (end[index] - start[index]) * amount
  );
  return `rgb(${channel(0)} ${channel(1)} ${channel(2)})`;
}

function matchupColor(value) {
  if (value == null) return { background: "#20252c", foreground: "#778395" };
  const neutral = [52, 58, 68];
  const endpoint = value < 0.5 ? [239, 66, 77] : [22, 232, 112];
  const intensity = Math.min(Math.abs(value - 0.5) / 0.05, 1);
  return {
    background: mixColor(neutral, endpoint, intensity),
    foreground: intensity >= 0.72 ? "#08110d" : "#f4f6f8",
  };
}

function renderResult() {
  const result = state.result;
  el("empty-state").hidden = true;
  el("results").hidden = false;
  el("best-score").textContent = pct(result.bestScore);
  el("best-blind").textContent = result.bestBlind.champion;
  el("blind-score").textContent = pct(result.bestBlind.score);
  el("result-patch").textContent = state.patch;
  el("result-rank").textContent = state.data.rankLabel || state.rank;
  el("result-candidates").textContent = result.forced.length
    ? `${result.candidates.length} (${result.forced.length} forced)`
    : result.candidates.length;
  setStatus(result.searchMethod, "success");

  el("best-pool").innerHTML = result.bestPool.map((champion) => `
    <div class="pool-item">
      ${iconHtml(champion)}
      <div><strong>${escapeHtml(champion)}${result.forced.includes(champion) ? ` <small class="forced-label">Forced</small>` : ""}</strong><span>${pct(scoreChampion(champion, result.lookups))} blind score</span></div>
    </div>`).join("");

  el("top-pools-body").innerHTML = result.topPools.map((pool, index) => {
    const delta = pool.score - result.bestScore;
    const deltaClass = delta < -1e-12 ? "delta-negative" : delta > 1e-12 ? "delta-positive" : "";
    const display = Math.abs(delta) < 0.0000005 ? "0.00%" : `${delta >= 0 ? "+" : ""}${(delta * 100).toFixed(2)}%`;
    return `<tr><td>${index + 1}</td><td>${escapeHtml(pool.label)}</td><td class="numeric">${pct(pool.score)}</td><td class="numeric ${deltaClass}">${display}</td></tr>`;
  }).join("");

  renderExclusions();
  renderMatrix();
  renderResponsibility();
  renderDiagnosticSelect();
  renderDiagnostics();
}

function renderExclusions() {
  const data = state.result.exclusions;
  el("exclusion-section").hidden = !data.skipped.length;
  if (!data.skipped.length) return;
  const selfCount = data.skipped.filter((row) => row.reason === "self matchup").length;
  const missingCount = data.skipped.filter((row) => row.reason === "missing matchup value").length;
  el("exclusion-details").innerHTML = `
    <div class="exclusion-summary">
      <div><span>Total skipped rows</span><strong>${data.skipped.length}</strong></div>
      <div><span>Self matchups</span><strong>${selfCount}</strong></div>
      <div><span>Missing values</span><strong>${missingCount}</strong></div>
      <div><span>Missing frequencies</span><strong>0</strong></div>
      <div><span>Frequency mass removed</span><strong>${pct(data.removedMass)}</strong></div>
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
        const color = matchupColor(item.value);
        return `<div class="matchup-cell${best ? " best" : ""}${item.value == null ? " missing" : ""}" style="background:${color.background};color:${color.foreground}" title="${escapeHtml(title)}">${item.value == null ? "—" : pct(item.value, 1)}</div>`;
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
  select.innerHTML = state.result.bestPool
    .map((champion) => `<option${champion === state.result.bestBlind.champion ? " selected" : ""}>${escapeHtml(champion)}</option>`)
    .join("");
  if (state.result.bestPool.includes(existing)) select.value = existing;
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
  const forced = [...state.forced].sort((a, b) => a.localeCompare(b));
  const threshold = minimumPickrate();
  if (threshold == null) return setRunStatus("Minimum pickrate must be a non-negative percentage.", true);
  const candidates = eligibleCandidates().sort((a, b) => a.localeCompare(b));
  const poolSize = Number(el("pool-size").value);
  if (!state.selected.size) return setRunStatus("Select at least one candidate champion.", true);
  if (!candidates.length) return setRunStatus("Pickrate filter removed all candidate champions. Lower the minimum pickrate.", true);
  if (!Number.isInteger(poolSize) || poolSize < 1) return setRunStatus("Pool size must be a positive integer.", true);
  if (poolSize > candidates.length) return setRunStatus(`Pool size ${poolSize} is larger than the ${candidates.length} selected candidates.`, true);
  if (forced.length > poolSize) return setRunStatus(`Pool size ${poolSize} cannot contain all ${forced.length} forced champions.`, true);

  const button = el("run-optimizer");
  button.disabled = true;
  button.textContent = "Optimizing...";
  setRunStatus("");
  setStatus("Optimizing...", "busy");
  await new Promise((resolve) => setTimeout(resolve, 20));
  try {
    state.result = buildResult(candidates, poolSize, forced);
    renderResult();
  } catch (error) {
    setRunStatus(`Optimizer could not run: ${error.message}`, true);
    setStatus("Error");
  } finally {
    button.disabled = false;
    button.textContent = "Run optimizer";
  }
}

el("patch-select").addEventListener("change", (event) => {
  const patch = event.target.value;
  const rank = renderRankOptions(patch, state.rank);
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
el("champion-search").addEventListener("input", (event) => {
  state.search = event.target.value;
  renderPicker();
});
el("min-pickrate").addEventListener("input", () => {
  renderPicker();
  resetResults();
  setRunStatus("");
});
el("selected-champions").addEventListener("click", (event) => {
  const button = event.target.closest("[data-remove]");
  if (!button) return;
  state.selected.delete(button.dataset.remove);
  state.forced.delete(button.dataset.remove);
  renderPicker();
});
el("available-champions").addEventListener("click", (event) => {
  const button = event.target.closest("[data-add]");
  if (!button) return;
  state.selected.add(button.dataset.add);
  renderPicker();
});
el("force-champion-add").addEventListener("click", () => {
  const champion = el("force-champion-select").value;
  if (!champion) return;
  state.selected.add(champion);
  state.forced.add(champion);
  renderPicker();
});
el("forced-champions").addEventListener("click", (event) => {
  const button = event.target.closest("[data-unforce]");
  if (!button) return;
  state.forced.delete(button.dataset.unforce);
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

initialize();
