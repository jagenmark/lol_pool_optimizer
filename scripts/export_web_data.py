from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data_loader import load_patch_data  # noqa: E402

SITE_DIR = ROOT / "site"
ARTIFACT_SCHEMA_VERSION = "2.0.0"
SCORING_SCHEMA_VERSION = "fixed-universe-v2"


def normalized_icon_key(value: str) -> str:
    return re.sub(r"[^a-z0-9]", "", value.lower())


def checksum(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_commit() -> str | None:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    except Exception:
        return None


def available_patches() -> list[str]:
    return sorted(path.name for path in (ROOT / "data").iterdir()
                  if path.is_dir() and (path / "opgg_mid_matchups_clean.csv").exists())


def export_patch(patch: str, icons: dict[str, str]) -> tuple[str, set[str], dict]:
    loaded = load_patch_data(patch, ROOT / "data", estimator="eb")
    summary = {str(r.champion_name): r for r in loaded.summary_df.itertuples(index=False)}
    champions=[]
    for name in sorted(loaded.matchup_df.champion_i.unique()):
        row=summary.get(str(name))
        champions.append({"name":str(name),"icon":icons.get(normalized_icon_key(str(name))),
                          "winrate":float(row.winrate) if row is not None else None,
                          "pickrate":float(row.pickrate) if row is not None else None,
                          "banrate":float(row.banrate) if row is not None and hasattr(row,"banrate") else None,
                          "total_games":float(row.total_games) if row is not None and hasattr(row,"total_games") else None})
    matchups=[{"champion":str(r.champion_i),"enemy":str(r.champion_j),
               "raw_winrate":float(r.raw_winrate),"eb_winrate":float(r.shrinked_winrate),
               "games":float(r.games_ij),"inferred_wins":float(r.wins_i),
               "provenance":getattr(r,"matchup_provenance","direct")}
              for r in loaded.matchup_df.itertuples(index=False)]
    source_files=[ROOT/"data"/patch/name for name in
                  ("opgg_mid_matchups_clean.csv","enemy_freq_df.csv","opgg_mid_champion_summary.csv")]
    payload={"artifact_schema_version":ARTIFACT_SCHEMA_VERSION,
             "scoring_schema_version":SCORING_SCHEMA_VERSION,"patch":patch,
             "rank_scope":str(loaded.summary_df.iloc[0].get("elo","unknown")) if len(loaded.summary_df) else "unknown",
             "estimator":{"default":"eb","eb_alpha":loaded.eb_alpha,"prior_mean":loaded.eb_mu,
                          "raw_available":True,"rounded_source_rates":True,"fractional_inferred_wins":True},
             "champions":champions,
             "frequencies":[{"enemy":str(r.champion_j),"frequency":float(r.freq_j),
                             "games":None if str(r.count_j)=="<NA>" else float(r.count_j)}
                            for r in loaded.frequency_df.itertuples(index=False)],
             "matchups":matchups,"source":{"files":[{"path":str(p.relative_to(ROOT)).replace("\\","/"),
                                                        "sha256":checksum(p)} for p in source_files],
                                                "git_commit":git_commit()}}
    filename=f"patch-{patch}.v2.json"
    output=SITE_DIR/"data"/filename
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(payload,ensure_ascii=True,separators=(",",":")),encoding="utf-8")
    return filename,{c["icon"] for c in champions if c["icon"]},payload["source"]


def main() -> None:
    patches=available_patches(); icons={normalized_icon_key(p.stem):p.name for p in (ROOT/"assets"/"champion_icons").glob("*.png")}
    artifacts={}; used=set(); sources={}
    for patch in patches:
        filename,patch_icons,source=export_patch(patch,icons)
        artifacts[patch]=filename; used.update(patch_icons); sources[patch]=source
    manifest={"artifact_schema_version":ARTIFACT_SCHEMA_VERSION,"scoring_schema_version":SCORING_SCHEMA_VERSION,
              "available_patches":patches,"default_patch":patches[-1],"artifacts":artifacts,
              "default_estimator":"eb","scoring_defaults":{"missing_strategy":"neutral","fallback_value":0.5,
                                                               "minimum_direct_coverage":0.0,"legacy_skip_and_renormalize":False},
              "generated_at":datetime.now(timezone.utc).isoformat(),"git_commit":git_commit(),"sources":sources}
    (SITE_DIR/"data"/"manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    target=SITE_DIR/"assets"/"champion_icons"; target.mkdir(parents=True,exist_ok=True)
    for filename in sorted(used): shutil.copy2(ROOT/"assets"/"champion_icons"/filename,target/filename)
    print(f"Exported {len(patches)} versioned EB artifacts and manifest to {SITE_DIR}")


if __name__ == "__main__": main()
