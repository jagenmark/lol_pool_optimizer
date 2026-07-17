from __future__ import annotations

from itertools import combinations
from typing import Iterable, Mapping

import numpy as np
import pandas as pd

from scoring import ScoringConfig, score_pool


def adjusted_lookup(values: Mapping[tuple[str, str], float], champion: str, bias: float):
    return {key: max(0.0, min(1.0, value-bias if key[0] == champion and key[0] != key[1] else value))
            for key, value in values.items()}


def best_with_without(candidates: Iterable[str], pool_size: int, champion: str,
                      frequencies: pd.DataFrame, values, bias: float = 0.0,
                      config: ScoringConfig | None = None) -> tuple[tuple, float, tuple, float]:
    config=config or ScoringConfig()
    adjusted=adjusted_lookup(values, champion, bias)
    pools=list(combinations(sorted(candidates), pool_size))
    with_scores=[(p, score_pool(p, frequencies, adjusted, config).score) for p in pools if champion in p]
    without_scores=[(p, score_pool(p, frequencies, values, config).score) for p in pools if champion not in p]
    best_with=max(with_scores, key=lambda x:(x[1], tuple(reversed(x[0])))) if with_scores else ((), float("-inf"))
    best_without=max(without_scores, key=lambda x:(x[1], tuple(reversed(x[0])))) if without_scores else ((), float("-inf"))
    return best_with[0], best_with[1], best_without[0], best_without[1]


def champion_tipping_point(candidates: Iterable[str], pool_size: int, champion: str,
                           frequencies: pd.DataFrame, values, max_bias: float = .05,
                           tolerance: float = 1e-6, config: ScoringConfig | None = None) -> dict:
    candidates=sorted(candidates); config=config or ScoringConfig()
    base_pool, base_with, without_pool, without=best_with_without(
        candidates,pool_size,champion,frequencies,values,0,config)
    baseline_rank=max((score_pool(p,frequencies,values,config).score,p)
                      for p in combinations(candidates,pool_size))
    row={"champion":champion,"baseline_best_pool":", ".join(baseline_rank[1]),
         "baseline_best_score":baseline_rank[0],"best_pool_containing_champion":", ".join(base_pool),
         "best_score_containing_champion":base_with,"best_pool_excluding_champion":", ".join(without_pool),
         "best_score_excluding_champion":without,"baseline_exclusion_loss":baseline_rank[0]-without,
         "search_interval_max":max_bias,"numerical_tolerance":tolerance}
    if base_with <= without+tolerance:
        return {**row,"tipping_point":0.0,"tipping_point_found":True}
    _, at_max, _, _=best_with_without(candidates,pool_size,champion,frequencies,values,max_bias,config)
    if at_max > without+tolerance:
        return {**row,"tipping_point":np.nan,"tipping_point_found":False}
    low,high=0.0,max_bias
    while high-low > tolerance:
        mid=(low+high)/2
        _, score, _, _=best_with_without(candidates,pool_size,champion,frequencies,values,mid,config)
        if score <= without+tolerance: high=mid
        else: low=mid
    return {**row,"tipping_point":high,"tipping_point_found":True,
            "bracket_low":low,"bracket_high":high}


def selection_bias_tipping_points(candidates, pool_size, frequencies, values,
                                  max_bias=.05, tolerance=1e-6, config=None) -> pd.DataFrame:
    """Vectorized exact tipping points for every candidate."""
    config=config or ScoringConfig()
    if config.legacy_skip_and_renormalize:
        raise ValueError("Tipping points require fixed-universe scoring")
    candidates=sorted(candidates); enemies=[str(x) for x in frequencies.champion_j]
    weights=frequencies.freq_j.to_numpy(float); total=weights.sum()
    matrix=np.full((len(candidates),len(enemies)),config.fallback_value,float)
    for i,champion in enumerate(candidates):
        direct_values=[float(v) for (c,e),v in values.items() if c==champion and c!=e]
        champion_fallback=(sum(direct_values)/len(direct_values) if direct_values else config.fallback_value)
        if config.missing_strategy=="champion_baseline": matrix[i,:]=champion_fallback
        for j,enemy in enumerate(enemies):
            if champion==enemy: matrix[i,j]=np.nan
            elif (champion,enemy) in values: matrix[i,j]=values[(champion,enemy)]
            elif config.missing_strategy=="error": raise ValueError(f"Missing matchup value for {champion} vs {enemy}")
    pools=list(combinations(range(len(candidates)),pool_size)); pool_indices=np.asarray(pools,int)
    selected=matrix[pool_indices,:]
    base_values=np.nanmax(selected,axis=1)
    base_values[np.all(np.isnan(selected),axis=1)]=config.fallback_value
    base_scores=base_values@weights/total
    labels=[tuple(candidates[i] for i in pool) for pool in pools]
    best_index=int(np.lexsort((np.array([", ".join(p) for p in labels]),-base_scores))[0])
    rows=[]
    for c_index,champion in enumerate(candidates):
        contains=np.any(pool_indices==c_index,axis=1)
        with_indices=np.flatnonzero(contains); without_indices=np.flatnonzero(~contains)
        without_idx=without_indices[np.argmax(base_scores[without_indices])] if len(without_indices) else None
        without=float(base_scores[without_idx]) if without_idx is not None else float("-inf")
        with_pool_indices=pool_indices[with_indices]
        other_mask=with_pool_indices!=c_index
        others=with_pool_indices[other_mask].reshape(len(with_indices),pool_size-1)
        other_values=matrix[others,:]
        other_max=np.nanmax(other_values,axis=1) if pool_size>1 else np.full((len(with_indices),len(enemies)),np.nan)
        champion_values=matrix[c_index]
        def scores_at(bias):
            adjusted=np.where(np.isnan(champion_values),np.nan,np.clip(champion_values-bias,0,1))
            best=np.fmax(other_max,adjusted[None,:])
            best[np.all(np.isnan(np.concatenate([other_values, np.broadcast_to(adjusted,(len(with_indices),1,len(enemies)))],axis=1)),axis=1)]=config.fallback_value
            return best@weights/total
        zero_scores=scores_at(0); local=int(np.argmax(zero_scores)); base_with=float(zero_scores[local])
        row={"champion":champion,"baseline_best_pool":", ".join(labels[best_index]),
             "baseline_best_score":float(base_scores[best_index]),
             "best_pool_containing_champion":", ".join(labels[with_indices[local]]),
             "best_score_containing_champion":base_with,
             "best_pool_excluding_champion":", ".join(labels[without_idx]) if without_idx is not None else "",
             "best_score_excluding_champion":without,
             "baseline_exclusion_loss":float(base_scores[best_index])-without,
             "search_interval_max":max_bias,"numerical_tolerance":tolerance}
        if base_with<=without+tolerance:
            rows.append({**row,"tipping_point":0.0,"tipping_point_found":True}); continue
        if float(scores_at(max_bias).max())>without+tolerance:
            rows.append({**row,"tipping_point":np.nan,"tipping_point_found":False}); continue
        low,high=0.,max_bias
        while high-low>tolerance:
            mid=(low+high)/2
            if float(scores_at(mid).max())<=without+tolerance: high=mid
            else: low=mid
        rows.append({**row,"tipping_point":high,"tipping_point_found":True,
                     "bracket_low":low,"bracket_high":high})
    return pd.DataFrame(rows)
