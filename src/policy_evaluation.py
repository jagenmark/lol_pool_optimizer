from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Tuple

import pandas as pd

from scoring import PolicyDecision, ScoreResult, ScoringConfig, score_pool


@dataclass(frozen=True)
class FixedPolicy:
    pool: tuple[str, ...]
    decisions: dict[str, str | None]
    training_result: ScoreResult


def build_policy(pool: Iterable[str], training_enemy_universe: pd.DataFrame,
                 training_matchup_values: Mapping[Tuple[str, str], float],
                 scoring_config: ScoringConfig | None = None) -> FixedPolicy:
    """Lock choices using training values only."""
    pool = tuple(pool)
    result = score_pool(pool, training_enemy_universe, training_matchup_values, scoring_config)
    return FixedPolicy(pool, {row.enemy: row.selected_champion for row in result.policy_rows}, result)


def evaluate_policy(policy: FixedPolicy, evaluation_frequencies: pd.DataFrame,
                    evaluation_matchup_values: Mapping[Tuple[str, str], float],
                    scoring_config: ScoringConfig | None = None) -> ScoreResult:
    config = scoring_config or ScoringConfig()
    total = float(evaluation_frequencies.freq_j.sum())
    direct = imputed = fallback = weighted = 0.0
    rows=[]
    for item in evaluation_frequencies.itertuples(index=False):
        enemy, freq = str(item.champion_j), float(item.freq_j)
        champion = policy.decisions.get(enemy)
        key = (champion, enemy) if champion is not None else None
        if champion is None or champion == enemy:
            value, provenance = config.fallback_value, "fallback"
            fallback += freq
        elif key in evaluation_matchup_values:
            value, provenance = float(evaluation_matchup_values[key]), "direct"
            direct += freq
        elif config.missing_strategy == "error":
            raise ValueError(f"Missing evaluation matchup value for {champion} vs {enemy}")
        else:
            # Evaluation never uses test outcomes to choose another champion.
            value, provenance = config.fallback_value, "imputed"
            imputed += freq
        weighted += freq * value
        rows.append(PolicyDecision(enemy, champion, value, freq, provenance))
    result=ScoreResult(weighted/total, direct, imputed, fallback, total, rows,
                       configuration={**config.__dict__, "policy": "fixed_training"})
    if result.direct_coverage + 1e-15 < config.minimum_direct_coverage:
        result.valid=False
        result.invalid_reason="fixed policy direct coverage below configured minimum"
    return result


def cross_patch_evaluation(pool: tuple[str, ...], candidates: list[str], pool_size: int,
                           train_frequencies: pd.DataFrame, train_values,
                           test_frequencies: pd.DataFrame, test_values,
                           scoring_config: ScoringConfig | None = None) -> dict:
    from optimizer import rank_top_pools
    config=scoring_config or ScoringConfig()
    policy=build_policy(pool, train_frequencies, train_values, config)
    fixed=evaluate_policy(policy, test_frequencies, test_values, config)
    adaptive=score_pool(pool, test_frequencies, test_values, config)
    oracle_ranked=rank_top_pools(candidates, pool_size, test_frequencies, test_values, 1,
                                 scoring_config=config)
    oracle=float(oracle_ranked.iloc[0].pool_score)
    return {"policy":policy,"training_score":policy.training_result.score,
            "fixed_policy_test_score":fixed.score,
            "adaptive_within_pool_test_score":adaptive.score,
            "full_test_oracle_score":oracle,
            "train_to_test_score_loss":policy.training_result.score-fixed.score,
            "fixed_policy_regret":oracle-fixed.score,
            "policy_direct_coverage":fixed.direct_coverage,
            "policy_imputed_coverage":fixed.imputed_coverage,
            "policy_fallback_coverage":fixed.fallback_coverage}
