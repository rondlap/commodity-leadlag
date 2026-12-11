"""Lead-lag network: who leads whom across a whole set of series.

Every ordered pair (i, j) gets a directed edge i -> j weighted by the Geweke
measure of linear feedback from i to j,

    F(i -> j) = ln( residual variance of j without i's lags
                    / residual variance of j with i's lags ),

estimated in the y-equation of the pair model with the lagged controls, and a
robust Granger p-value. P-values are adjusted for false discoveries across all
edges. A series' NET LEAD score is what it sends minus what it receives, so
the ranking shows which markets tend to move first.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from . import stats as S


def lead_lag_network(returns: pd.DataFrame, series: list, controls: pd.DataFrame | None = None,
                     max_lag: int = 5, min_obs: int = 250, q_level: float = 0.10, progress=None):
    """Returns (edges, nodes). An edge row reads 'leader -> follower'."""
    rows = []
    series = [s for s in series if s in returns.columns]
    for a, lead in enumerate(series):
        for foll in series:
            if foll == lead:
                continue
            ctrl = None
            if controls is not None:
                keep = [c for c in controls.columns if c not in (lead, foll)]
                ctrl = controls[keep] if keep else None
            if pd.concat([returns[lead], returns[foll]], axis=1).dropna().shape[0] < min_obs:
                continue
            try:
                g = S.granger(returns[foll], returns[lead], max_lag, ctrl)
            except Exception:
                g = None
            if not g:
                continue
            f = math.log(max(1 - g["r2_r"], 1e-12) / max(1 - g["r2_u"], 1e-12))
            rows.append(dict(leader=lead, follower=foll, f=max(f, 0.0), p=g["p_robust"], lag=g["lag"],
                             sum_beta=g["sum_beta"], n=g["n"],
                             top_lag=int(np.argmax(np.abs(g["t"])) + 1)))
        if progress:
            progress((a + 1) / len(series))
    edges = pd.DataFrame(rows)
    if not len(edges):
        return edges, pd.DataFrame()
    edges["q"] = S.fdr_bh(edges["p"])
    edges["significant"] = (edges["q"] < q_level).astype(int)
    nodes = []
    for s in series:
        out, inn = edges[edges["leader"] == s], edges[edges["follower"] == s]
        if not len(out) and not len(inn):
            continue
        nodes.append(dict(series=s, out_strength=float(out["f"].sum()), in_strength=float(inn["f"].sum()),
                          net_lead=float(out["f"].sum() - inn["f"].sum()),
                          leads=int(out["significant"].sum()), follows=int(inn["significant"].sum()),
                          partners=int(len(out))))
    nodes = pd.DataFrame(nodes).sort_values("net_lead", ascending=False).reset_index(drop=True)
    nodes["rank"] = np.arange(1, len(nodes) + 1)
    return edges, nodes
