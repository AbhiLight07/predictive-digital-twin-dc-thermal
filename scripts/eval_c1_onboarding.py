#!/usr/bin/env python3
"""Single-shot C1 evaluation: Few-Shot Onboarding via Empirical-Bayes Shrinkage & Local CQR.

Strictly follows docs/prereg_c1_onboarding.md:
- Scenario 1: D1 -> D1 (Within-cluster 5-fold GroupKFold, chronological test)
- Scenario 2: C1 -> C2 (Saved D1 planning models -> all D2 TEST hosts)
- Scenario 3: C2 -> C1 (Saved D2 planning models -> all D1 TEST hosts)
- Common post-(168h + 6h) future TEST window across all budgets H in {1,3,6,12,24,72,168} h.
- Zero test-set tuning.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO / "src"))

from ttwin.clean import fill_missing_timestamps  # noqa: E402
from ttwin.features import add_calendar_features, add_rolling_features, compute_effective_cpu_temp  # noqa: E402
from ttwin.onboarding.shrinkage import (  # noqa: E402
    SourcePrior,
    apply_eb_onboarding,
    estimate_source_prior,
    fit_eb_onboarding,
)
from ttwin.splits import get_group_kfold_splits  # noqa: E402
from ttwin.twin.engine import TwinEngine  # noqa: E402

_OUT_DIR = _REPO / "experiments" / "c1_onboarding_20261208"
_DOC_PATH = _REPO / "docs" / "c1_onboarding_evaluation.md"

_ROLL_COLS = ["CPU_Load", "Ram_Used", "No_Of_Running_vms", "Network_RX", "Network_TX"]
_ROLL_WINS = [6, 36]
_BUDGETS_H = [1, 3, 6, 12, 24, 72, 168]
_EMBARGO_H = 6
_MODES = ["zero_shot", "raw_offset", "eb_fixed", "eb_adaptive", "local_mean"]


def _load_cluster_planning_df(cluster: str, feat_names: List[str]) -> pd.DataFrame:
    dataset = "dataset1" if cluster == "d1" else "dataset2"
    data_dir = _REPO / "data" / "interim" / dataset
    frames = []
    unique_raw = ["Series", "Time", "CPU1_Temperature", "CPU2_Temperature", "CPU_Load", "Ram", "Ram_Used", "CPU_cores", "CPU_cores_used", "Network_RX", "Network_TX", "No_Of_Running_vms"]
    for p in sorted(data_dir.glob("*.parquet")):
        if p.name.startswith("_"):
            continue
        df = pd.read_parquet(p)
        keep = [c for c in unique_raw if c in df.columns]
        df = df[keep].copy()
        df["Series"] = df["Series"].astype(str).str.strip()
        df["Time"] = pd.to_datetime(df["Time"])
        df = fill_missing_timestamps(df, host_col="Series", time_col="Time", freq="10min")
        df = compute_effective_cpu_temp(df)
        df = add_calendar_features(df, "Time")
        df = add_rolling_features(df, _ROLL_COLS, _ROLL_WINS, "Series")
        # Subset valid planning rows & rename cleanly
        req = list(dict.fromkeys(feat_names + ["CPU_Temperature", "Series", "Time"]))
        sub = df[req].dropna().copy()
        if len(sub) > 0:
            frames.append(sub)
    out = pd.concat(frames, ignore_index=True)
    return out.sort_values(["Series", "Time"]).reset_index(drop=True)


def _predict_saved_planning(cluster_src: str, eng_src: TwinEngine, df: pd.DataFrame, feat_names: List[str]) -> pd.DataFrame:
    X = df[feat_names].to_numpy(dtype=np.float64)
    m_pt = eng_src._models[f"{cluster_src}_planning_0_point"]
    m_lo = eng_src._models[f"{cluster_src}_planning_0_lower"]
    m_hi = eng_src._models[f"{cluster_src}_planning_0_upper"]
    pred = m_pt.predict(X)
    lo = m_lo.predict(X)
    hi = m_hi.predict(X)
    lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)

    out = pd.DataFrame({
        "host": df["Series"].to_numpy(),
        "time": pd.to_datetime(df["Time"]).to_numpy(),
        "y": df["CPU_Temperature"].to_numpy(dtype=np.float64),
        "pred": pred,
        "lo": lo,
        "hi": hi,
    })
    out["resid"] = out["y"] - out["pred"]
    out["conf_score"] = np.maximum(out["lo"] - out["y"], out["y"] - out["hi"])
    return out


def _bootstrap_hosts(host_rows: List[dict], baseline_rows: Dict[str, dict], n_boot: int = 2000, seed: int = 42) -> dict:
    """Pooled MAE, coverage, width & paired relative gain vs zero_shot with 95% host bootstrap CI."""
    if not host_rows:
        return {}
    df = pd.DataFrame(host_rows)
    n_h = len(df)
    n_tot = float(df["n_eval"].sum())
    mae_pooled = float(df["sum_abs_err"].sum() / n_tot)
    cov_pooled = float(df["sum_cov"].sum() / n_tot)
    width_pooled = float(df["sum_width"].sum() / n_tot)

    # Align baseline per host
    base_err = np.array([baseline_rows[h]["sum_abs_err"] for h in df["host"]], dtype=np.float64)
    base_n = np.array([baseline_rows[h]["n_eval"] for h in df["host"]], dtype=np.float64)
    base_mae = float(base_err.sum() / base_n.sum())
    rel_gain_pct = (1.0 - mae_pooled / base_mae) * 100.0 if base_mae > 0 else 0.0

    rng = np.random.RandomState(seed)
    s_ae = df["sum_abs_err"].to_numpy(dtype=np.float64)
    s_cov = df["sum_cov"].to_numpy(dtype=np.float64)
    s_w = df["sum_width"].to_numpy(dtype=np.float64)
    s_n = df["n_eval"].to_numpy(dtype=np.float64)

    b_mae, b_cov, b_gain = [], [], []
    for _ in range(n_boot):
        idx = rng.randint(0, n_h, size=n_h)
        sn = s_n[idx].sum()
        m_i = s_ae[idx].sum() / sn
        bm_i = base_err[idx].sum() / base_n[idx].sum()
        b_mae.append(m_i)
        b_cov.append(s_cov[idx].sum() / sn)
        b_gain.append((1.0 - m_i / bm_i) * 100.0 if bm_i > 0 else 0.0)

    return {
        "n_hosts": int(n_h),
        "n_eval_rows": int(n_tot),
        "mae": round(mae_pooled, 4),
        "mae_ci_lo": round(float(np.percentile(b_mae, 2.5)), 4),
        "mae_ci_hi": round(float(np.percentile(b_mae, 97.5)), 4),
        "gain_vs_zs_pct": round(rel_gain_pct, 2),
        "gain_ci_lo": round(float(np.percentile(b_gain, 2.5)), 2),
        "gain_ci_hi": round(float(np.percentile(b_gain, 97.5)), 2),
        "coverage_pct": round(cov_pooled * 100.0, 2),
        "cov_ci_lo": round(float(np.percentile(b_cov, 2.5)) * 100.0, 2),
        "cov_ci_hi": round(float(np.percentile(b_cov, 97.5)) * 100.0, 2),
        "mean_width": round(width_pooled, 3),
    }


def _evaluate_scenario(
    scenario: str,
    target_preds: pd.DataFrame,
    prior_per_host: Dict[str, SourcePrior],
    common_cutoff_h: int = 168 + _EMBARGO_H,
) -> Tuple[List[dict], List[dict]]:
    """Evaluate all budgets and modes over fixed post-174h common TEST window."""
    # Pre-slice each host's burn-in start & common future test slice
    host_slices = {}
    for h, grp in target_preds.groupby("host", sort=False):
        grp = grp.sort_values("time").reset_index(drop=True)
        t0 = grp["time"].iloc[0]
        burn1 = grp[grp["time"] < t0 + pd.Timedelta(hours=1)]
        fut = grp[grp["time"] >= t0 + pd.Timedelta(hours=common_cutoff_h)]
        if len(burn1) >= 4 and len(fut) >= 72:
            host_slices[h] = (t0, grp, fut)

    # First collect zero-shot baseline per host
    zs_by_host: Dict[str, dict] = {}
    for h, (t0, grp, fut) in host_slices.items():
        pr = prior_per_host[h]
        fit_zs = fit_eb_onboarding(np.empty(0), np.empty(0), np.empty(0), np.empty(0), pr, mode="zero_shot")
        p_z, lo_z, hi_z = apply_eb_onboarding(fut["pred"].to_numpy(), fut["lo"].to_numpy(), fut["hi"].to_numpy(), fit_zs)
        y_f = fut["y"].to_numpy()
        zs_by_host[h] = {
            "host": h,
            "n_eval": len(y_f),
            "sum_abs_err": float(np.sum(np.abs(y_f - p_z))),
            "sum_cov": float(np.sum((y_f >= lo_z) & (y_f <= hi_z))),
            "sum_width": float(np.sum(hi_z - lo_z)),
        }

    metric_rows: List[dict] = []
    fp_rows: List[dict] = []

    for H in _BUDGETS_H:
        by_mode: Dict[str, List[dict]] = {m: [] for m in _MODES}
        for h, (t0, grp, fut) in host_slices.items():
            pr = prior_per_host[h]
            burn = grp[grp["time"] < t0 + pd.Timedelta(hours=H)]
            y_b = burn["y"].to_numpy()
            p_b = burn["pred"].to_numpy()
            lo_b = burn["lo"].to_numpy()
            hi_b = burn["hi"].to_numpy()

            y_f = fut["y"].to_numpy()
            p_f = fut["pred"].to_numpy()
            lo_f = fut["lo"].to_numpy()
            hi_f = fut["hi"].to_numpy()
            true_future_bias = float(np.mean(y_f - p_f))

            for mode in _MODES:
                fit = fit_eb_onboarding(y_b, p_b, lo_b, hi_b, pr, mode=mode)
                p_hat, lo_hat, hi_hat = apply_eb_onboarding(p_f, lo_f, hi_f, fit)
                cov = float(np.sum((y_f >= lo_hat) & (y_f <= hi_hat))) if mode != "local_mean" else 0.0
                wid = float(np.sum(hi_hat - lo_hat)) if mode != "local_mean" else 0.0
                by_mode[mode].append({
                    "host": h,
                    "n_eval": len(y_f),
                    "sum_abs_err": float(np.sum(np.abs(y_f - p_hat))),
                    "sum_cov": cov,
                    "sum_width": wid,
                })
                if mode == "eb_adaptive" and H in (6, 24, 168):
                    fp_rows.append({
                        "scenario": scenario,
                        "host": h,
                        "budget_h": H,
                        "beta_hat": round(fit["beta_hat"], 4),
                        "raw_mean_resid": fit["raw_mean_resid"],
                        "w_shrink": fit["w_shrink"],
                        "q_hat": round(fit["q_hat"], 4),
                        "fingerprint_z": fit["fingerprint_zscore"],
                        "health_status": fit["health_status"],
                        "true_future_bias": round(true_future_bias, 4),
                    })

        for mode in _MODES:
            stats = _bootstrap_hosts(by_mode[mode], zs_by_host, n_boot=2000, seed=42)
            metric_rows.append({"scenario": scenario, "budget_h": H, "mode": mode, **stats})

    return metric_rows, fp_rows


def _run_d1_split_b(d1_df: pd.DataFrame, feat_names: List[str], bounds: dict) -> Tuple[pd.DataFrame, Dict[str, SourcePrior]]:
    """Train within-cluster 5-fold GroupKFold planning quantile models cleanly inside D1."""
    # Deduplicate column names cleanly when training LightGBM while preserving predict order
    uniq_feats = list(dict.fromkeys(feat_names))
    tr_end = pd.Timestamp(bounds["train_end"])
    vs_s, vs_e = pd.Timestamp(bounds["val_sel_start"]), pd.Timestamp(bounds["val_sel_end"])
    vc_s, vc_e = pd.Timestamp(bounds["val_cal_start"]), pd.Timestamp(bounds["val_cal_end"])
    te_s, te_e = pd.Timestamp(bounds["test_start"]), pd.Timestamp(bounds["test_end"])

    splits = get_group_kfold_splits(d1_df, n_splits=5, seed=42)
    test_parts: List[pd.DataFrame] = []
    priors_by_host: Dict[str, SourcePrior] = {}

    for fold_idx, (tr_hosts, te_hosts) in enumerate(splits, 1):
        print(f"  [D1->D1 Fold {fold_idx}/5] train_hosts={len(tr_hosts)}, test_hosts={len(te_hosts)}", flush=True)
        src = d1_df[d1_df["Series"].isin(tr_hosts)]
        tgt = d1_df[d1_df["Series"].isin(te_hosts)]

        s_tr = src[src["Time"] <= tr_end]
        s_vs = src[(src["Time"] >= vs_s) & (src["Time"] <= vs_e)]
        s_vc = src[(src["Time"] >= vc_s) & (src["Time"] <= vc_e)]
        t_te = tgt[(tgt["Time"] >= te_s) & (tgt["Time"] <= te_e)]

        X_tr, y_tr = s_tr[uniq_feats].to_numpy(dtype=np.float64), s_tr["CPU_Temperature"].to_numpy(dtype=np.float64)
        X_vs, y_vs = s_vs[uniq_feats].to_numpy(dtype=np.float64), s_vs["CPU_Temperature"].to_numpy(dtype=np.float64)
        X_vc, y_vc = s_vc[uniq_feats].to_numpy(dtype=np.float64), s_vc["CPU_Temperature"].to_numpy(dtype=np.float64)
        X_te = t_te[uniq_feats].to_numpy(dtype=np.float64)

        def _fit(obj: str, alpha: float | None = None) -> lgb.Booster:
            params = {
                "objective": obj,
                "metric": "mae" if obj == "regression_l1" else "quantile",
                "learning_rate": 0.05,
                "num_leaves": 63,
                "verbosity": -1,
                "seed": 42,
            }
            if alpha is not None:
                params["alpha"] = alpha
            return lgb.train(
                params,
                lgb.Dataset(X_tr, label=y_tr),
                num_boost_round=500,
                valid_sets=[lgb.Dataset(X_vs, label=y_vs)],
                callbacks=[lgb.early_stopping(30, verbose=False), lgb.log_evaluation(period=0)],
            )

        m_pt = _fit("regression_l1")
        m_lo = _fit("quantile", alpha=0.05)
        m_hi = _fit("quantile", alpha=0.95)

        vc_pred = m_pt.predict(X_vc)
        vc_lo = m_lo.predict(X_vc)
        vc_hi = m_hi.predict(X_vc)
        vc_lo, vc_hi = np.minimum(vc_lo, vc_hi), np.maximum(vc_lo, vc_hi)
        vc_df = pd.DataFrame({
            "host": s_vc["Series"].to_numpy(),
            "time": s_vc["Time"].to_numpy(),
            "resid": y_vc - vc_pred,
            "conf_score": np.maximum(vc_lo - y_vc, y_vc - vc_hi),
        })
        fold_prior = estimate_source_prior(vc_df, alpha=0.10)

        te_pred = m_pt.predict(X_te)
        te_lo = m_lo.predict(X_te)
        te_hi = m_hi.predict(X_te)
        te_lo, te_hi = np.minimum(te_lo, te_hi), np.maximum(te_lo, te_hi)
        fold_out = pd.DataFrame({
            "host": t_te["Series"].to_numpy(),
            "time": t_te["Time"].to_numpy(),
            "y": t_te["CPU_Temperature"].to_numpy(dtype=np.float64),
            "pred": te_pred,
            "lo": te_lo,
            "hi": te_hi,
        })
        test_parts.append(fold_out)
        for h in te_hosts:
            priors_by_host[h] = fold_prior

    return pd.concat(test_parts, ignore_index=True), priors_by_host


def main() -> None:
    t0 = time.time()
    _OUT_DIR.mkdir(parents=True, exist_ok=True)
    eng_d1 = TwinEngine("d1")
    eng_d2 = TwinEngine("d2")

    b1 = eng_d1._models_info["planning_0"]["boundaries"]
    b2 = eng_d2._models_info["planning_0"]["boundaries"]
    feats = eng_d1._models_info["planning_0"]["feature_names"]

    print("Loading D1 & D2 planning grids...", flush=True)
    d1_df = _load_cluster_planning_df("d1", feats)
    d2_df = _load_cluster_planning_df("d2", feats)

    # Source priors on frozen val_cal using saved planning models
    d1_vc = d1_df[(d1_df["Time"] >= pd.Timestamp(b1["val_cal_start"])) & (d1_df["Time"] <= pd.Timestamp(b1["val_cal_end"]))]
    d2_vc = d2_df[(d2_df["Time"] >= pd.Timestamp(b2["val_cal_start"])) & (d2_df["Time"] <= pd.Timestamp(b2["val_cal_end"]))]
    prior_d1 = estimate_source_prior(_predict_saved_planning("d1", eng_d1, d1_vc, feats), alpha=0.10)
    prior_d2 = estimate_source_prior(_predict_saved_planning("d2", eng_d2, d2_vc, feats), alpha=0.10)
    print("Source prior D1:", prior_d1, flush=True)
    print("Source prior D2:", prior_d2, flush=True)

    # Scenario 1: D1 -> D1 Split B
    print("\nRunning Scenario 1: D1 -> D1 (Split B)...", flush=True)
    d1_b_preds, d1_b_priors = _run_d1_split_b(d1_df, feats, b1)
    m_d1, fp_d1 = _evaluate_scenario("D1->D1 (Split B)", d1_b_preds, d1_b_priors)

    # Scenario 2: C1 -> C2 (saved D1 model -> D2 TEST)
    print("\nRunning Scenario 2: C1 -> C2 (D1 saved -> D2 TEST)...", flush=True)
    d2_test_raw = d2_df[(d2_df["Time"] >= pd.Timestamp(b2["test_start"])) & (d2_df["Time"] <= pd.Timestamp(b2["test_end"]))]
    c1_to_c2_preds = _predict_saved_planning("d1", eng_d1, d2_test_raw, feats)
    m_12, fp_12 = _evaluate_scenario("C1->C2", c1_to_c2_preds, {h: prior_d1 for h in c1_to_c2_preds["host"].unique()})

    # Scenario 3: C2 -> C1 (saved D2 model -> D1 TEST)
    print("\nRunning Scenario 3: C2 -> C1 (D2 saved -> D1 TEST)...", flush=True)
    d1_test_raw = d1_df[(d1_df["Time"] >= pd.Timestamp(b1["test_start"])) & (d1_df["Time"] <= pd.Timestamp(b1["test_end"]))]
    c2_to_c1_preds = _predict_saved_planning("d2", eng_d2, d1_test_raw, feats)
    m_21, fp_21 = _evaluate_scenario("C2->C1", c2_to_c1_preds, {h: prior_d2 for h in c2_to_c1_preds["host"].unique()})

    mdf = pd.DataFrame(m_d1 + m_12 + m_21)
    fpdf = pd.DataFrame(fp_d1 + fp_12 + fp_21)
    mdf.to_csv(_OUT_DIR / "metrics.csv", index=False)
    fpdf.to_csv(_OUT_DIR / "fingerprints.csv", index=False)

    # Fingerprint Spearman stability
    corr_rows = []
    for scen in ("D1->D1 (Split B)", "C1->C2", "C2->C1"):
        for bh in (6, 24):
            sub = fpdf[(fpdf["scenario"] == scen) & (fpdf["budget_h"] == bh)]
            rho_s, p_s = spearmanr(sub["beta_hat"], sub["true_future_bias"])
            corr_rows.append({"scenario": scen, "budget_h": bh, "n_hosts": len(sub), "spearman_rho": round(float(rho_s), 4), "p_value": float(p_s)})

    # Programmatic checks against pre-registered S1-S4 & K1-K2
    def _row(sc: str, bh: int, md: str) -> pd.Series:
        return mdf[(mdf["scenario"] == sc) & (mdf["budget_h"] == bh) & (mdf["mode"] == md)].iloc[0]

    s1_checks = []
    for bh in (1, 3, 6):
        zs = _row("D1->D1 (Split B)", bh, "zero_shot")
        rw = _row("D1->D1 (Split B)", bh, "raw_offset")
        eb = _row("D1->D1 (Split B)", bh, "eb_adaptive")
        s1_checks.append((eb["mae"] <= zs["mae"] + 0.05) and (eb["mae"] < rw["mae"]))
    s1_met = all(s1_checks)
    k1_trig = any(_row("D1->D1 (Split B)", bh, "eb_adaptive")["mae"] > _row("D1->D1 (Split B)", bh, "zero_shot")["mae"] + 0.15 for bh in (1, 6))

    r12_6 = _row("C1->C2", 6, "eb_adaptive")
    r21_6 = _row("C2->C1", 6, "eb_adaptive")
    s2_met = (r12_6["gain_vs_zs_pct"] >= 35.0 and r12_6["gain_ci_lo"] > 0) and (r21_6["gain_vs_zs_pct"] >= 35.0 and r21_6["gain_ci_lo"] > 0)

    cov_ok = [85.0 <= _row(sc, 72, "eb_adaptive")["coverage_pct"] <= 95.0 for sc in ("D1->D1 (Split B)", "C1->C2", "C2->C1")]
    cov_24 = [85.0 <= _row(sc, 24, "eb_adaptive")["coverage_pct"] <= 95.0 for sc in ("D1->D1 (Split B)", "C1->C2", "C2->C1")]
    s3_met = all(cov_ok) or all(cov_24)
    k2_cov = any(_row(sc, 72, "eb_adaptive")["coverage_pct"] < 82.0 for sc in ("D1->D1 (Split B)", "C1->C2", "C2->C1"))
    k2_gain = (r12_6["gain_vs_zs_pct"] < 25.0) or (r21_6["gain_vs_zs_pct"] < 25.0)
    k2_trig = k2_cov or k2_gain

    c12_24 = next(c for c in corr_rows if c["scenario"] == "C1->C2" and c["budget_h"] == 24)
    c21_24 = next(c for c in corr_rows if c["scenario"] == "C2->C1" and c["budget_h"] == 24)
    s4_met = (c12_24["spearman_rho"] >= 0.60 and c12_24["p_value"] < 0.001) and (c21_24["spearman_rho"] >= 0.60 and c21_24["p_value"] < 0.001)

    verdict = "KILL" if (k1_trig or k2_trig) else ("PASS" if (s1_met and s2_met and s3_met and s4_met) else "PARTIAL")

    summary = {
        "elapsed_sec": round(time.time() - t0, 1),
        "priors": {"d1": prior_d1.to_dict(), "d2": prior_d2.to_dict()},
        "fingerprint_correlations": corr_rows,
        "criteria": {
            "s1_within_cluster_no_harm": bool(s1_met),
            "s2_cross_cluster_bidirectional_6h_ge_35pct": bool(s2_met),
            "s3_coverage_85_95_by_24_72h": bool(s3_met),
            "s4_fingerprint_spearman_ge_0_60": bool(s4_met),
            "k1_triggered": bool(k1_trig),
            "k2_triggered": bool(k2_trig),
        },
        "verdict": verdict,
    }
    (_OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # Export frozen sidecar for twin3d API on branch
    if verdict != "KILL":
        sidecar = {
            "version": "c1-20261208",
            "verdict": verdict,
            "priors": {"d1": prior_d1.to_dict(), "d2": prior_d2.to_dict()},
            "fingerprint_correlations": corr_rows,
            "host_fingerprints": {
                "d1_within_24h": fpdf[(fpdf["scenario"] == "D1->D1 (Split B)") & (fpdf["budget_h"] == 24)].to_dict(orient="records"),
                "c1_to_c2_24h": fpdf[(fpdf["scenario"] == "C1->C2") & (fpdf["budget_h"] == 24)].to_dict(orient="records"),
            },
        }
        (_REPO / "models" / "twin" / "onboarding_priors_c1.json").write_text(json.dumps(sidecar, indent=2), encoding="utf-8")

    print("\n=== VERDICT:", verdict, "===", flush=True)
    print(json.dumps(summary["criteria"], indent=2), flush=True)
    print(json.dumps(corr_rows, indent=2), flush=True)


if __name__ == "__main__":
    main()
