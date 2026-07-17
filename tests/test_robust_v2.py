from __future__ import annotations

import json
import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))

from matchup_estimator import estimate_global_prior_mean
from optimizer import epsilon_optimal_pools, rank_pools, rank_top_pools
from policy_evaluation import build_policy, cross_patch_evaluation, evaluate_policy
from scoring import ScoringConfig, score_pool
from selection_sensitivity import best_with_without, champion_tipping_point


@pytest.fixture
def frequencies():
    return pd.DataFrame({"champion_j":["X","Y","A"],"freq_j":[.5,.3,.2]})


@pytest.fixture
def values():
    return {("A","X"):.6,("A","Y"):.4,("B","X"):.55,("B","Y"):.55,
            ("B","A"):.52,("C","X"):.5,("C","Y"):.6,("C","A"):.51}


def test_fixed_denominator_missing_invariance_and_coverage(frequencies, values):
    complete=score_pool(("A","B"),frequencies,values)
    deleted=dict(values); del deleted[("A","X")]
    missing=score_pool(("A","B"),frequencies,deleted)
    assert missing.total_enemy_frequency_mass == complete.total_enemy_frequency_mass == 1
    assert missing.score <= complete.score
    assert np.isclose(missing.direct_coverage+missing.imputed_coverage+missing.fallback_coverage,1)
    ranked=rank_pools(["A","B","C"],2,frequencies,deleted)
    assert ranked.total_enemy_frequency_mass.nunique()==1


def test_missing_strategies_and_self_unavailable(frequencies, values):
    missing={k:v for k,v in values.items() if k != ("A","Y")}
    with pytest.raises(ValueError,match="A vs Y"):
        score_pool(("A",),frequencies,missing,ScoringConfig(missing_strategy="error"))
    neutral=score_pool(("A",),frequencies,missing)
    baseline=score_pool(("A",),frequencies,missing,
                        ScoringConfig(missing_strategy="champion_baseline"),{"A":.57})
    assert baseline.score > neutral.score
    assert all(row.selected_champion != row.enemy for row in score_pool(("A","B"),frequencies,values).policy_rows)


def test_legacy_parity():
    freq=pd.DataFrame({"champion_j":["X","Y"],"freq_j":[.8,.2]})
    lookup={("A","X"):.6}
    result=score_pool(("A",),freq,lookup,ScoringConfig(legacy_skip_and_renormalize=True))
    assert result.score == pytest.approx(.6)
    assert result.total_enemy_frequency_mass == pytest.approx(.8)


def test_fixed_policy_does_not_read_test_for_construction_and_ordering(values):
    train_freq=pd.DataFrame({"champion_j":["X","Y"],"freq_j":[.5,.5]})
    test_freq=pd.DataFrame({"champion_j":["X","Y","Z"],"freq_j":[.4,.4,.2]})
    policy=build_policy(("A","B"),train_freq,values)
    changed={k:1-v for k,v in values.items()}
    assert policy.decisions == build_policy(("A","B"),train_freq,values).decisions
    fixed=evaluate_policy(policy,test_freq,changed)
    assert fixed.fallback_coverage == pytest.approx(.2)
    result=cross_patch_evaluation(("A","B"),["A","B","C"],2,train_freq,values,test_freq,changed)
    assert result["full_test_oracle_score"]+1e-12 >= result["adaptive_within_pool_test_score"]
    assert result["adaptive_within_pool_test_score"]+1e-12 >= result["fixed_policy_test_score"]


def test_epsilon_set_is_exact_and_deterministic(frequencies, values):
    ranked=rank_pools(["C","B","A"],2,frequencies,values)
    tier=epsilon_optimal_pools(ranked,.02)
    assert tuple(tier.iloc[0].pool)==tuple(ranked.iloc[0].pool)
    assert (tier.gap_from_best <= .02+1e-15).all()
    omitted=ranked.loc[~ranked.pool_label.isin(tier.pool_label)]
    assert omitted.empty or ((ranked.iloc[0].pool_score-omitted.pool_score)>.02).all()
    assert tier.pool_label.tolist()==sorted(tier.pool_label.tolist(),key=lambda label:(-float(ranked.set_index('pool_label').loc[label].pool_score),label))


def test_tipping_point_monotonic_and_bracketed(frequencies, values):
    scores=[]
    for bias in (0,.01,.03):
        _,with_score,_,without=best_with_without(["A","B","C"],2,"A",frequencies,values,bias)
        scores.append(with_score)
        assert without == pytest.approx(best_with_without(["A","B","C"],2,"A",frequencies,values,0)[3])
    assert scores == sorted(scores,reverse=True)
    result=champion_tipping_point(["A","B","C"],2,"A",frequencies,values,.5,1e-5)
    if result["tipping_point_found"] and result["tipping_point"]:
        _,low,_,without=best_with_without(["A","B","C"],2,"A",frequencies,values,result["bracket_low"])
        _,high,_,_=best_with_without(["A","B","C"],2,"A",frequencies,values,result["bracket_high"])
        assert low > without+1e-5
        assert high <= without+1e-5+1e-12


def test_exact_optimizer_and_prior_excludes_self(frequencies, values):
    ranked=rank_top_pools(["A","B","C"],2,frequencies,values,3)
    exhaustive=sorted(((score_pool(p,frequencies,values).score,p) for p in [("A","B"),("A","C"),("B","C")]),
                      key=lambda row:(-row[0],", ".join(row[1])))
    assert ranked.pool.tolist()==[row[1] for row in exhaustive]
    frame=pd.DataFrame({"champion_i":["A","A"],"champion_j":["X","A"],
                        "games_ij":[10,100000],"wins_i":[6,0]})
    assert estimate_global_prior_mean(frame)==pytest.approx(.6)


def test_browser_python_parity(tmp_path):
    artifact={"frequencies":[{"enemy":"X","frequency":.6},{"enemy":"Y","frequency":.4}],
              "matchups":[{"champion":"A","enemy":"X","raw_winrate":.7,"eb_winrate":.6,"games":10,"provenance":"direct"},
                          {"champion":"B","enemy":"Y","raw_winrate":.8,"eb_winrate":.65,"games":10,"provenance":"direct"}]}
    path=tmp_path/"artifact.json"; path.write_text(json.dumps(artifact))
    js=("const s=require("+json.dumps(str(ROOT/"site"/"scoring.js"))+ ");"
        +"const a=require("+json.dumps(str(path))+ ");"
        +"console.log(JSON.stringify(s.scorePool(['A','B'],s.buildLookups(a,'eb'),{missing_strategy:'neutral',fallback_value:.5})));" )
    output=subprocess.check_output(["node","-e",js],text=True)
    browser=json.loads(output)
    python=score_pool(("A","B"),pd.DataFrame({"champion_j":["X","Y"],"freq_j":[.6,.4]}),
                      {("A","X"):.6,("B","Y"):.65})
    assert browser["score"]==pytest.approx(python.score)
    assert browser["direct_coverage"]==pytest.approx(python.direct_coverage)


def test_cli_and_results_defaults_and_artifact_metadata():
    import main as primary
    spec=importlib.util.spec_from_file_location("generate_results_module",ROOT/"scripts"/"generate_results.py")
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    primary_args=primary.build_parser().parse_args(["--patch","16.07"])
    results_args=module.build_parser().parse_args([])
    assert (primary_args.estimator,primary_args.missing_strategy)==("eb","neutral")
    assert (results_args.estimator,results_args.missing_strategy)==("eb","neutral")
    manifest=json.loads((ROOT/"site"/"data"/"manifest.json").read_text())
    assert manifest["artifact_schema_version"]=="2.0.0"
    assert manifest["default_estimator"]=="eb"
    assert manifest["scoring_defaults"]["legacy_skip_and_renormalize"] is False
    assert manifest["default_rank"] in manifest["datasets"][manifest["default_patch"]]
    artifact=json.loads((ROOT/"site"/"data"/manifest["artifacts"][manifest["default_patch"]]).read_text())
    assert artifact["scoring_schema_version"]=="fixed-universe-v2"
    assert artifact["rank_scope"] == manifest["default_rank"]
    assert artifact["rank_scope_type"] == "cumulative"
    assert artifact["source"]["frequency_method"] in {
        "prepared_enemy_frequency_file",
        "normalized_champion_pickrates",
    }
    assert {"raw_winrate","eb_winrate","games","inferred_wins","provenance"} <= set(artifact["matchups"][0])
