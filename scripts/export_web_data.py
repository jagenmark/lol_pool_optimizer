from __future__ import annotations

import csv
import json
import re
import shutil
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SITE_DIR = ROOT / "site"

RANK_LABELS = {
    "plat_plus": "Platinum+",
    "emerald_plus": "Emerald+",
    "diamond_plus": "Diamond+",
    "master_plus": "Master+",
}


@dataclass(frozen=True)
class Dataset:
    patch: str
    rank: str
    summary_path: Path
    matchup_path: Path
    frequency_path: Path | None = None

    @property
    def output_name(self) -> str:
        return f"{self.patch}__{self.rank}.json"


def dataset_catalog() -> tuple[Dataset, ...]:
    datasets = [
        Dataset(
            patch=patch,
            rank="plat_plus",
            summary_path=ROOT / "data" / patch / "opgg_mid_champion_summary.csv",
            matchup_path=ROOT / "data" / patch / "opgg_mid_matchups_clean.csv",
            frequency_path=ROOT / "data" / patch / "enemy_freq_df.csv",
        )
        for patch in ("16.05", "16.06", "16.07")
    ]
    for patch in ("16.10", "16.11"):
        for rank in RANK_LABELS:
            datasets.append(
                Dataset(
                    patch=patch,
                    rank=rank,
                    summary_path=(
                        ROOT
                        / "data"
                        / "external"
                        / f"opgg_mid_champion_summary__{rank}__{patch}.csv"
                    ),
                    matchup_path=(
                        ROOT
                        / "data"
                        / "external"
                        / f"opgg_mid_matchups__{rank}__{patch}.csv"
                    ),
                )
            )
    return tuple(datasets)


def normalized_icon_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.lower())


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def optional_number(value: object) -> float | int | None:
    if value is None or str(value).strip() == "":
        return None
    number = float(value)
    return int(number) if number.is_integer() else number


def rate_divisor(rows: list[dict[str, str]], column: str) -> float:
    values = [
        float(value)
        for row in rows
        if (value := row.get(column)) is not None and value.strip() != ""
    ]
    return 100.0 if values and max(values) > 1 else 1.0


def normalized_rate(value: object, divisor: float) -> float | None:
    number = optional_number(value)
    if number is None:
        return None
    return float(number) / divisor


def build_icon_lookup() -> dict[str, str]:
    icon_dir = ROOT / "assets" / "champion_icons"
    return {
        normalized_icon_key(path.stem): path.name
        for path in icon_dir.glob("*.png")
    }


def frequencies_from_matchups(
    matchups: list[dict[str, str]],
) -> list[dict[str, float | int | str]]:
    enemy_games: defaultdict[str, float] = defaultdict(float)
    for row in matchups:
        if row["champion_i"] == row["champion_j"]:
            continue
        games = optional_number(row.get("matchup_games"))
        if games is not None:
            enemy_games[row["champion_j"]] += float(games)

    total_games = sum(enemy_games.values())
    if total_games <= 0:
        raise ValueError("Matchup-derived enemy frequency total must be positive")
    return [
        {
            "enemy": enemy,
            "frequency": games / total_games,
            "games": int(games) if games.is_integer() else games,
        }
        for enemy, games in sorted(
            enemy_games.items(), key=lambda item: (-item[1], item[0])
        )
    ]


def frequencies_from_file(path: Path) -> list[dict[str, float | int | str | None]]:
    frequencies = read_csv(path)
    frequencies.sort(key=lambda row: (-float(row["f_j"]), row["champion_j"]))
    return [
        {
            "enemy": row["champion_j"],
            "frequency": float(row["f_j"]),
            "games": optional_number(row.get("enemy_total_games")),
        }
        for row in frequencies
    ]


def export_dataset(dataset: Dataset, icon_lookup: dict[str, str]) -> set[str]:
    summary = read_csv(dataset.summary_path)
    matchups = read_csv(dataset.matchup_path)
    summary_divisors = {
        column: rate_divisor(summary, column)
        for column in ("winrate", "pickrate", "banrate")
    }
    matchup_divisor = rate_divisor(matchups, "matchup_winrate_i_vs_j")

    champions = []
    for row in sorted(summary, key=lambda item: item["champion_name"]):
        name = row["champion_name"]
        champions.append(
            {
                "name": name,
                "icon": icon_lookup.get(normalized_icon_key(name)),
                "winrate": normalized_rate(
                    row.get("winrate"), summary_divisors["winrate"]
                ),
                "pickrate": normalized_rate(
                    row.get("pickrate"), summary_divisors["pickrate"]
                ),
                "banrate": normalized_rate(
                    row.get("banrate"), summary_divisors["banrate"]
                ),
                "total_games": optional_number(row.get("total_games")),
            }
        )

    frequencies = (
        frequencies_from_file(dataset.frequency_path)
        if dataset.frequency_path is not None
        else frequencies_from_matchups(matchups)
    )
    payload = {
        "patch": dataset.patch,
        "rank": dataset.rank,
        "rankLabel": RANK_LABELS[dataset.rank],
        "champions": champions,
        "frequencies": frequencies,
        "matchups": [
            {
                "champion": row["champion_i"],
                "enemy": row["champion_j"],
                "winrate": normalized_rate(
                    row["matchup_winrate_i_vs_j"], matchup_divisor
                ),
                "games": optional_number(row.get("matchup_games")),
            }
            for row in matchups
            if normalized_rate(
                row.get("matchup_winrate_i_vs_j"), matchup_divisor
            )
            is not None
        ],
    }

    output = SITE_DIR / "data" / dataset.output_name
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(payload, ensure_ascii=True, separators=(",", ":")),
        encoding="utf-8",
    )
    return {
        champion["icon"]
        for champion in champions
        if champion["icon"] is not None
    }


def write_catalog(datasets: tuple[Dataset, ...]) -> None:
    patches: dict[str, list[dict[str, str]]] = {}
    for dataset in datasets:
        patches.setdefault(dataset.patch, []).append(
            {
                "id": dataset.rank,
                "label": RANK_LABELS[dataset.rank],
                "file": dataset.output_name,
            }
        )
    payload = {
        "defaultPatch": "16.11",
        "defaultRank": "plat_plus",
        "patches": [
            {"id": patch, "ranks": ranks}
            for patch, ranks in patches.items()
        ],
    }
    (SITE_DIR / "data" / "catalog.json").write_text(
        json.dumps(payload, ensure_ascii=True, separators=(",", ":")),
        encoding="utf-8",
    )


def main() -> None:
    SITE_DIR.mkdir(parents=True, exist_ok=True)
    data_dir = SITE_DIR / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    for old_output in data_dir.glob("*.json"):
        old_output.unlink()

    datasets = dataset_catalog()
    icon_lookup = build_icon_lookup()
    used_icons: set[str] = set()
    for dataset in datasets:
        used_icons.update(export_dataset(dataset, icon_lookup))
    write_catalog(datasets)

    source_icons = ROOT / "assets" / "champion_icons"
    target_icons = SITE_DIR / "assets" / "champion_icons"
    if target_icons.exists():
        shutil.rmtree(target_icons)
    target_icons.mkdir(parents=True)
    for filename in sorted(used_icons):
        shutil.copy2(source_icons / filename, target_icons / filename)
    print(f"Exported {len(datasets)} patch/rank datasets to {SITE_DIR}")


if __name__ == "__main__":
    main()
