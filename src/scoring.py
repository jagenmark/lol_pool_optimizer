from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, Iterable, Literal, Mapping, Tuple

import pandas as pd


MissingStrategy = Literal["error", "neutral", "champion_baseline"]


@dataclass(frozen=True)
class ScoringConfig:
    """Inspectable scoring semantics for a fixed enemy universe."""

    missing_strategy: MissingStrategy = "neutral"
    fallback_value: float = 0.50
    minimum_direct_coverage: float = 0.0
    legacy_skip_and_renormalize: bool = False

    def __post_init__(self) -> None:
        if self.missing_strategy not in {"error", "neutral", "champion_baseline"}:
            raise ValueError(f"Unsupported missing strategy: {self.missing_strategy}")
        if not 0 <= self.fallback_value <= 1:
            raise ValueError("fallback_value must be in [0, 1]")
        if not 0 <= self.minimum_direct_coverage <= 1:
            raise ValueError("minimum_direct_coverage must be in [0, 1]")


@dataclass(frozen=True)
class MatchupValue:
    champion: str | None
    enemy: str
    value: float
    provenance: Literal["direct", "imputed", "fallback", "self", "missing"]


@dataclass(frozen=True)
class PolicyDecision:
    enemy: str
    selected_champion: str | None
    value: float
    enemy_frequency: float
    provenance: str


@dataclass
class ScoreResult:
    score: float
    selected_direct_frequency_mass: float
    selected_imputed_frequency_mass: float
    fallback_frequency_mass: float
    total_enemy_frequency_mass: float
    policy_rows: list[PolicyDecision] = field(default_factory=list)
    configuration: dict = field(default_factory=dict)
    valid: bool = True
    invalid_reason: str | None = None

    @property
    def direct_coverage(self) -> float:
        return self.selected_direct_frequency_mass / self.total_enemy_frequency_mass

    @property
    def imputed_coverage(self) -> float:
        return self.selected_imputed_frequency_mass / self.total_enemy_frequency_mass

    @property
    def fallback_coverage(self) -> float:
        return self.fallback_frequency_mass / self.total_enemy_frequency_mass

    def metadata(self) -> dict:
        return {
            "score": self.score,
            "direct_coverage": self.direct_coverage,
            "imputed_coverage": self.imputed_coverage,
            "fallback_coverage": self.fallback_coverage,
            "total_enemy_frequency_mass": self.total_enemy_frequency_mass,
            "valid": self.valid,
            "invalid_reason": self.invalid_reason,
            "scoring_config": self.configuration,
        }


def _weighted_average(parts: list[tuple[float, float]]) -> float:
    if not parts:
        raise ValueError("No scorable matchups remain after exclusions")
    mass = sum(weight for weight, _ in parts)
    if mass <= 0:
        raise ValueError("Total usable enemy frequency is zero")
    return sum(weight * value for weight, value in parts) / mass


def _champion_baselines(
    matchup_lookup: Mapping[Tuple[str, str], float],
    config: ScoringConfig,
    supplied: Mapping[str, float] | None,
) -> dict[str, float]:
    if supplied is not None:
        return dict(supplied)
    grouped: dict[str, list[float]] = {}
    for (champion, enemy), value in matchup_lookup.items():
        if champion != enemy:
            grouped.setdefault(champion, []).append(float(value))
    return {
        champion: sum(values) / len(values) if values else config.fallback_value
        for champion, values in grouped.items()
    }


def _value_for(
    champion: str,
    enemy: str,
    lookup: Mapping[Tuple[str, str], float],
    config: ScoringConfig,
    baselines: Mapping[str, float],
) -> MatchupValue:
    if champion == enemy:
        return MatchupValue(champion, enemy, config.fallback_value, "self")
    value = lookup.get((champion, enemy))
    if value is not None:
        return MatchupValue(champion, enemy, float(value), "direct")
    if config.missing_strategy == "error":
        raise ValueError(f"Missing matchup value for {champion} vs {enemy}")
    if config.missing_strategy == "champion_baseline":
        return MatchupValue(
            champion, enemy, float(baselines.get(champion, config.fallback_value)), "imputed"
        )
    return MatchupValue(champion, enemy, config.fallback_value, "imputed")


def score_pool(
    pool: Iterable[str],
    enemy_frequencies: pd.DataFrame,
    matchup_lookup: Mapping[Tuple[str, str], float],
    config: ScoringConfig | None = None,
    champion_baselines: Mapping[str, float] | None = None,
) -> ScoreResult:
    config = config or ScoringConfig()
    pool = tuple(pool)
    if not pool:
        raise ValueError("pool must not be empty")
    baselines = _champion_baselines(matchup_lookup, config, champion_baselines)
    total_mass = float(enemy_frequencies["freq_j"].sum())
    if total_mass <= 0:
        raise ValueError("Total enemy frequency is zero")

    rows: list[PolicyDecision] = []
    direct = imputed = fallback = weighted = legacy_mass = 0.0
    for row in enemy_frequencies.itertuples(index=False):
        enemy, frequency = str(row.champion_j), float(row.freq_j)
        available = [c for c in pool if c != enemy]
        values = [_value_for(c, enemy, matchup_lookup, config, baselines) for c in available]
        if config.legacy_skip_and_renormalize:
            values = [v for v in values if v.provenance == "direct"]
            if not values:
                continue
        if not values:
            decision = PolicyDecision(enemy, None, config.fallback_value, frequency, "fallback")
        else:
            best = max(values, key=lambda item: (item.value, item.champion or ""))
            decision = PolicyDecision(enemy, best.champion, best.value, frequency, best.provenance)
        rows.append(decision)
        weighted += frequency * decision.value
        legacy_mass += frequency
        if decision.provenance == "direct":
            direct += frequency
        elif decision.provenance == "imputed":
            imputed += frequency
        else:
            fallback += frequency

    denominator = legacy_mass if config.legacy_skip_and_renormalize else total_mass
    if denominator <= 0:
        raise ValueError("No scorable matchups remain after exclusions")
    result = ScoreResult(
        score=weighted / denominator,
        selected_direct_frequency_mass=direct,
        selected_imputed_frequency_mass=imputed,
        fallback_frequency_mass=fallback,
        total_enemy_frequency_mass=denominator,
        policy_rows=rows,
        configuration=asdict(config),
    )
    if result.direct_coverage + 1e-15 < config.minimum_direct_coverage:
        result.valid = False
        result.invalid_reason = (
            f"direct coverage {result.direct_coverage:.6f} is below minimum "
            f"{config.minimum_direct_coverage:.6f}"
        )
    return result


def pool_score(
    pool: Tuple[str, ...], enemy_frequencies: pd.DataFrame,
    matchup_lookup: Dict[Tuple[str, str], float], config: ScoringConfig | None = None,
) -> float:
    """Compatibility float wrapper; fixed-universe neutral scoring is the default."""
    return score_pool(pool, enemy_frequencies, matchup_lookup, config).score


def blind_score(champion: str, enemy_frequencies: pd.DataFrame,
                matchup_lookup: Dict[Tuple[str, str], float],
                config: ScoringConfig | None = None) -> float:
    return score_pool((champion,), enemy_frequencies, matchup_lookup, config).score


def compute_blind_scores(candidates: Iterable[str], enemy_frequencies: pd.DataFrame,
                         matchup_lookup: Dict[Tuple[str, str], float],
                         config: ScoringConfig | None = None) -> pd.DataFrame:
    rows = [{"champion": c, "blind_score": blind_score(c, enemy_frequencies, matchup_lookup, config)}
            for c in candidates]
    return pd.DataFrame(rows).sort_values(["blind_score", "champion"], ascending=[False, True]).reset_index(drop=True)


def build_counterpick_table(pool: Tuple[str, ...], enemy_frequencies: pd.DataFrame,
                            matchup_lookup: Dict[Tuple[str, str], float],
                            config: ScoringConfig | None = None) -> pd.DataFrame:
    result = score_pool(pool, enemy_frequencies, matchup_lookup, config)
    return pd.DataFrame([{
        "enemy_champion": row.enemy, "recommended_pick": row.selected_champion,
        "matchup_value": row.value, "enemy_frequency": row.enemy_frequency,
        "provenance": row.provenance,
    } for row in result.policy_rows]).sort_values(
        ["enemy_frequency", "enemy_champion"], ascending=[False, True]
    ).reset_index(drop=True)
