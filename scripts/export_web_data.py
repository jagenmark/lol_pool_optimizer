from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from scope_stability import (  # noqa: E402
    RANK_ORDER,
    ScopeFiles,
    discover_scope_files,
    load_scope,
)

SITE_DIR = ROOT / "site"
ARTIFACT_SCHEMA_VERSION = "2.0.0"
SCORING_SCHEMA_VERSION = "fixed-universe-v2"
RANK_LABELS = {
    "plat_plus": "Platinum+",
    "emerald_plus": "Emerald+",
    "diamond_plus": "Diamond+",
    "master_plus": "Master+",
}


def normalized_icon_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.lower())


def checksum(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_commit() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip()
    except Exception:
        return None


def patch_sort_key(patch: str) -> tuple[int, ...]:
    return tuple(int(part) for part in patch.split("."))


def summary_frequencies(summary_df: pd.DataFrame) -> pd.DataFrame:
    frequencies = summary_df[
        ["champion_name", "pickrate", "total_games"]
    ].dropna(subset=["pickrate"]).copy()
    frequencies = frequencies[frequencies["pickrate"] > 0]
    total = float(frequencies["pickrate"].sum())
    if total <= 0:
        raise ValueError("Champion-summary pick rates must have positive mass")
    frequencies["freq_j"] = frequencies["pickrate"] / total
    return frequencies.rename(
        columns={"champion_name": "champion_j", "total_games": "count_j"}
    )


def frequency_data(scope: ScopeFiles, loaded) -> tuple[pd.DataFrame, str]:
    if scope.frequency_path is not None:
        return loaded.frequency_df, "prepared_enemy_frequency_file"
    return summary_frequencies(loaded.summary_df), "normalized_champion_pickrates"


def export_scope(
    scope: ScopeFiles, icons: dict[str, str]
) -> tuple[str, set[str], dict]:
    loaded = load_scope(scope)
    frequencies, frequency_method = frequency_data(scope, loaded)
    summary = {
        str(row.champion_name): row
        for row in loaded.summary_df.itertuples(index=False)
    }
    champions = []
    for name in sorted(loaded.matchup_df.champion_i.unique()):
        row = summary.get(str(name))
        champions.append(
            {
                "name": str(name),
                "icon": icons.get(normalized_icon_key(str(name))),
                "winrate": float(row.winrate) if row is not None else None,
                "pickrate": float(row.pickrate) if row is not None else None,
                "banrate": (
                    float(row.banrate)
                    if row is not None and hasattr(row, "banrate")
                    else None
                ),
                "total_games": (
                    float(row.total_games)
                    if row is not None and hasattr(row, "total_games")
                    else None
                ),
            }
        )
    matchups = [
        {
            "champion": str(row.champion_i),
            "enemy": str(row.champion_j),
            "raw_winrate": float(row.raw_winrate),
            "eb_winrate": float(row.shrinked_winrate),
            "games": float(row.games_ij),
            "inferred_wins": float(row.wins_i),
            "provenance": getattr(row, "matchup_provenance", "direct"),
        }
        for row in loaded.matchup_df.itertuples(index=False)
    ]
    source_files = [scope.matchup_path, scope.summary_path]
    if scope.frequency_path is not None:
        source_files.append(scope.frequency_path)
    source = {
        "files": [
            {
                "path": str(path.relative_to(ROOT)).replace("\\", "/"),
                "sha256": checksum(path),
            }
            for path in source_files
        ],
        "frequency_method": frequency_method,
        "git_commit": git_commit(),
    }
    payload = {
        "artifact_schema_version": ARTIFACT_SCHEMA_VERSION,
        "scoring_schema_version": SCORING_SCHEMA_VERSION,
        "patch": scope.patch,
        "rank_scope": scope.rank_scope,
        "rank_label": RANK_LABELS.get(scope.rank_scope, scope.rank_scope),
        "rank_scope_type": "cumulative",
        "estimator": {
            "default": "eb",
            "eb_alpha": 100.0,
            "prior_mean": loaded.eb_mu,
            "raw_available": True,
            "rounded_source_rates": True,
            "fractional_inferred_wins": True,
        },
        "champions": champions,
        "frequencies": [
            {
                "enemy": str(row.champion_j),
                "frequency": float(row.freq_j),
                "games": (
                    None
                    if pd.isna(getattr(row, "count_j", None))
                    else float(row.count_j)
                ),
            }
            for row in frequencies.itertuples(index=False)
        ],
        "matchups": matchups,
        "source": source,
    }
    filename = f"patch-{scope.patch}--{scope.rank_scope}.v2.json"
    output = SITE_DIR / "data" / filename
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, ensure_ascii=True, separators=(",", ":")),
        encoding="utf-8",
    )
    return (
        filename,
        {champion["icon"] for champion in champions if champion["icon"]},
        source,
    )


def main() -> None:
    scopes = discover_scope_files(ROOT / "data", ROOT / "data" / "external")
    if not scopes:
        raise ValueError("No patch/rank datasets were discovered")
    icons = {
        normalized_icon_key(path.stem): path.name
        for path in (ROOT / "assets" / "champion_icons").glob("*.png")
    }
    data_dir = SITE_DIR / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    for old_artifact in data_dir.glob("patch-*.v2.json"):
        old_artifact.unlink()
    datasets: dict[str, dict[str, dict]] = {}
    used_icons: set[str] = set()
    sources: dict[str, dict[str, dict]] = {}
    for scope in scopes:
        filename, scope_icons, source = export_scope(scope, icons)
        datasets.setdefault(scope.patch, {})[scope.rank_scope] = {
            "file": filename,
            "label": RANK_LABELS.get(scope.rank_scope, scope.rank_scope),
            "scope_type": "cumulative",
        }
        sources.setdefault(scope.patch, {})[scope.rank_scope] = source
        used_icons.update(scope_icons)

    patches = sorted(datasets, key=patch_sort_key)
    default_patch = patches[-1]
    default_rank = sorted(
        datasets[default_patch],
        key=lambda rank: (RANK_ORDER.get(rank, 99), rank),
    )[0]
    artifacts = {
        patch: rank_data[
            sorted(
                rank_data,
                key=lambda rank: (RANK_ORDER.get(rank, 99), rank),
            )[0]
        ]["file"]
        for patch, rank_data in datasets.items()
    }
    manifest = {
        "artifact_schema_version": ARTIFACT_SCHEMA_VERSION,
        "scoring_schema_version": SCORING_SCHEMA_VERSION,
        "available_patches": patches,
        "default_patch": default_patch,
        "default_rank": default_rank,
        "datasets": datasets,
        "artifacts": artifacts,
        "default_estimator": "eb",
        "scoring_defaults": {
            "missing_strategy": "neutral",
            "fallback_value": 0.5,
            "minimum_direct_coverage": 0.0,
            "legacy_skip_and_renormalize": False,
        },
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(),
        "sources": sources,
    }
    (data_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    target = SITE_DIR / "assets" / "champion_icons"
    target.mkdir(parents=True, exist_ok=True)
    for filename in sorted(used_icons):
        shutil.copy2(ROOT / "assets" / "champion_icons" / filename, target / filename)
    print(
        f"Exported {sum(len(ranks) for ranks in datasets.values())} "
        f"versioned EB patch/rank artifacts to {SITE_DIR}"
    )


if __name__ == "__main__":
    main()
