from __future__ import annotations

import heapq
from itertools import combinations
from math import comb
from typing import Iterable, Mapping, Tuple

import pandas as pd

from scoring import ScoringConfig, score_pool


def generate_pools(candidates: Iterable[str], pool_size: int) -> list[tuple[str, ...]]:
    return list(combinations(sorted(candidates), pool_size))


def _rows(pools, frequencies, lookup, config):
    for pool in pools:
        result = score_pool(pool, frequencies, lookup, config)
        if result.valid:
            yield {
                "pool": pool, "pool_label": ", ".join(pool), "pool_score": result.score,
                "direct_coverage": result.direct_coverage,
                "imputed_coverage": result.imputed_coverage,
                "fallback_coverage": result.fallback_coverage,
                "total_enemy_frequency_mass": result.total_enemy_frequency_mass,
                "score_result": result,
            }


def rank_pools(candidates: Iterable[str], pool_size: int, enemy_frequencies: pd.DataFrame,
               matchup_lookup: Mapping[Tuple[str, str], float],
               scoring_config: ScoringConfig | None = None) -> pd.DataFrame:
    candidates = sorted(candidates)
    count = comb(len(candidates), pool_size)
    frame = pd.DataFrame(_rows(combinations(candidates, pool_size), enemy_frequencies,
                               matchup_lookup, scoring_config or ScoringConfig()))
    frame = frame.sort_values(["pool_score", "pool_label"], ascending=[False, True]).reset_index(drop=True)
    frame.attrs.update(search_method="exact_brute_force", evaluated_pool_count=count,
                       scored_candidate_count=count, total_combination_count=count, exact=True)
    return frame


def rank_top_pools(candidates: Iterable[str], pool_size: int, enemy_frequencies: pd.DataFrame,
                   matchup_lookup: Mapping[Tuple[str, str], float], top_n: int,
                   max_exact_combinations: int = 250_000,
                   scoring_config: ScoringConfig | None = None) -> pd.DataFrame:
    if top_n <= 0:
        raise ValueError("top_n must be positive")
    candidates = sorted(candidates)
    total = comb(len(candidates), pool_size)
    config = scoring_config or ScoringConfig()
    if total <= max_exact_combinations:
        all_ranked = rank_pools(candidates, pool_size, enemy_frequencies, matchup_lookup, config)
        attrs = dict(all_ranked.attrs)
        ranked = all_ranked.head(top_n).reset_index(drop=True)
        ranked.attrs.update(attrs)
        return ranked
    width = max(1000, top_n * 10)
    positions = {c: i for i, c in enumerate(candidates)}
    beam = [()]
    states = 0
    for _ in range(pool_size):
        expanded = [partial + (candidate,) for partial in beam
                    for candidate in candidates[(positions[partial[-1]] + 1 if partial else 0):]]
        states += len(expanded)
        ranked = pd.DataFrame(_rows(expanded, enemy_frequencies, matchup_lookup, config))
        ranked = ranked.sort_values(["pool_score", "pool_label"], ascending=[False, True]).head(width)
        beam = ranked["pool"].tolist()
    ranked = ranked.head(top_n).reset_index(drop=True)
    ranked.attrs.update(search_method=f"beam_search_width_{width}", evaluated_pool_count=len(expanded),
                        scored_candidate_count=states, total_combination_count=total, exact=False)
    return ranked


def epsilon_optimal_pools(ranked: pd.DataFrame, epsilon: float) -> pd.DataFrame:
    if epsilon < 0 or ranked.empty:
        if epsilon < 0: raise ValueError("epsilon must be non-negative")
        return ranked.copy()
    best = float(ranked.iloc[0].pool_score)
    tier = ranked[best - ranked.pool_score <= epsilon + 1e-15].copy()
    tier["rank"] = range(1, len(tier) + 1)
    tier["gap_from_best"] = best - tier.pool_score
    tier["epsilon"] = epsilon
    return tier


def champion_tier_summary(tier: pd.DataFrame, candidates: Iterable[str]) -> pd.DataFrame:
    rows=[]
    for champion in sorted(candidates):
        containing=tier[tier.pool.map(lambda p: champion in p)]
        excluding=tier[tier.pool.map(lambda p: champion not in p)]
        rows.append({"champion":champion,"epsilon_pool_fraction":len(containing)/len(tier),
                     "in_every_epsilon_pool":len(containing)==len(tier),
                     "best_score_containing":containing.pool_score.max() if len(containing) else None,
                     "worst_score_containing":containing.pool_score.min() if len(containing) else None,
                     "minimum_gap_excluding":excluding.gap_from_best.min() if len(excluding) else None})
    return pd.DataFrame(rows)
