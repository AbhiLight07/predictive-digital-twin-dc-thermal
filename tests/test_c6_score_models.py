"""Unit and synthetic-causality tests for C6 load-aware score models."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO / "src"))

from ttwin.alerting.crc import compute_episode_critical_margins, crc_episode_margin  # noqa: E402
from ttwin.alerting.score_models import (  # noqa: E402
    build_c6_features,
    get_c6_feature_cols,
    prob_to_gap,
    train_lgbm_hotspot_classifier,
)


def _make_synthetic_host(n_steps: int = 1200, load_causes_heat: bool = True, seed: int = 42) -> pd.DataFrame:
    rng = np.random.RandomState(seed)
    times = pd.date_range("2020-01-01 00:00:00", periods=n_steps, freq="10min")
    load = rng.uniform(10.0, 35.0, size=n_steps)
    # Inject distinct CPU-load bursts
    for start in range(50, n_steps - 20, 40):
        load[start : start + 4] = 88.0 + rng.uniform(0.0, 10.0, size=4)

    temp = np.full(n_steps, 62.0, dtype=np.float64)
    for t in range(3, n_steps):
        if load_causes_heat:
            # Load spike causes heat peak 3 steps later while T(t) is still cool
            burst = 14.0 if load[t - 3] > 80.0 else 0.0
        else:
            # Independent thermal random walk / spikes unlinked to load
            burst = 14.0 if (t % 40 == 3) else 0.0
        temp[t] = 62.0 + burst + rng.normal(0.0, 0.4)

    return pd.DataFrame({
        "Series": "host-0",
        "Time": times,
        "CPU1_Temperature": temp,
        "CPU2_Temperature": temp - 0.5,
        "CPU_Load": load,
        "Ram": 64.0,
        "Ram_Used": 20.0 + 0.2 * load,
        "CPU_cores_used": 0.6 * load,
        "No_Of_Running_vms": 4.0 + (load > 70).astype(float) * 3.0,
        "Network_RX": 100000.0 + load * 500.0,
        "Network_TX": 80000.0 + load * 300.0,
        "Power": 120.0 + 1.5 * load,
        "Fan_speed1": 7000.0,
        "Fan_speed2": 7000.0,
        "Fan_speed3": 7000.0,
        "Fan_speed4": 7000.0,
        "Inlet_Temperature": 20.0,
    })


def test_c6_features_strictly_causal():
    df = _make_synthetic_host(n_steps=200, load_causes_heat=True, seed=7)
    base_feats = build_c6_features(df)

    cutoff_idx = 100
    df_pert = df.copy()
    # Wildly perturb all telemetry strictly after cutoff_idx
    df_pert.loc[cutoff_idx + 1 :, ["CPU1_Temperature", "CPU2_Temperature", "CPU_Load", "Power"]] = 999.0
    pert_feats = build_c6_features(df_pert)

    cols = get_c6_feature_cols("F2", "d1")
    np.testing.assert_allclose(
        base_feats.loc[:cutoff_idx, cols].to_numpy(dtype=np.float64),
        pert_feats.loc[:cutoff_idx, cols].to_numpy(dtype=np.float64),
        equal_nan=True,
    )


def test_prob_to_gap_monotone_and_crc_runs():
    probs = np.array([0.05, 0.2, 0.5, 0.8, 0.95])
    gaps = prob_to_gap(probs)
    assert np.all(np.diff(gaps) < 0)

    df = pd.DataFrame({
        "host": ["h1"] * 12,
        "time": pd.date_range("2020-01-01", periods=12, freq="30min"),
        "prob": [0.1, 0.7, 0.2, 0.1, 0.1, 0.85, 0.1, 0.1, 0.1, 0.1, 0.9, 0.1],
        "eligible": [True] * 12,
        "event": [False, True, False, False, False, True, False, False, False, False, True, False],
    })
    eps, row_gaps = compute_episode_critical_margins(df, score_col="prob", threshold=1.0, k=1, m=1, gap_hours=1.5)
    assert len(eps) == 3
    np.testing.assert_allclose(row_gaps, prob_to_gap(df["prob"].to_numpy()))
    lam = crc_episode_margin(eps["tau_e"].to_numpy(), delta=0.25)
    assert 0.0 <= lam <= 1.0


def test_synthetic_causality_f1_vs_f0():
    from sklearn.metrics import roc_auc_score

    def _eval_auc(load_causes_heat: bool) -> tuple[float, float]:
        raw = _make_synthetic_host(n_steps=1600, load_causes_heat=load_causes_heat, seed=42)
        feat = build_c6_features(raw)
        W = 70.0
        h = 3
        feat["future_temp"] = feat["CPU_Temperature"].shift(-h)
        feat = feat[(feat["CPU_Temperature"] < W) & feat["future_temp"].notna()].reset_index(drop=True)
        feat["y"] = (feat["future_temp"] >= W).astype(int)

        tr = feat.iloc[:900]
        va = feat.iloc[920:1150]
        te = feat.iloc[1180:]

        aucs = {}
        for tier in ("F0", "F1"):
            cols = get_c6_feature_cols(tier, "d1")
            booster = train_lgbm_hotspot_classifier(
                tr[cols].to_numpy(dtype=np.float64),
                tr["y"].to_numpy(dtype=np.int32),
                va[cols].to_numpy(dtype=np.float64),
                va["y"].to_numpy(dtype=np.int32),
                seed=42,
            )
            preds = booster.predict(te[cols].to_numpy(dtype=np.float64))
            aucs[tier] = float(roc_auc_score(te["y"], preds))
        return aucs["F0"], aucs["F1"]

    auc_f0_causal, auc_f1_causal = _eval_auc(load_causes_heat=True)
    assert auc_f1_causal > auc_f0_causal + 0.15

    auc_f0_indep, auc_f1_indep = _eval_auc(load_causes_heat=False)
    assert abs(auc_f1_indep - auc_f0_indep) < 0.05
