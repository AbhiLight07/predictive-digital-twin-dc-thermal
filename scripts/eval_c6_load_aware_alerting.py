#!/usr/bin/env python3
"""Single-shot P6 evaluation: Load-Aware Hotspot Alert Classifiers under CRC (C6).

Strictly follows docs/prereg_c6_load_aware_alerting.md:
- Trains LGBM binary classifiers (F0 temp-only, F1 +workload, F2 +power/fans/inlet)
  and LogReg-F1 on `train`, early-stops on `val_sel`, calibrates CRC on `val_cal`
  episodes (6h gap), and evaluates ONCE on chronological `TEST` (30-min stride).
- Reuses P3 baselines and src/ttwin/alerting/crc.py directly.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import average_precision_score, roc_auc_score

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO / "src"))

from ttwin.alerting.crc import (  # noqa: E402
    _to_epoch_seconds,
    causal_rolling_crc_margins,
    compute_aurc,
    compute_episode_critical_margins,
    compute_hysteresis_gaps_dataframe,
    crc_episode_margin,
    evaluate_alert_metrics,
)
from ttwin.alerting.score_models import (  # noqa: E402
    _build_single_host_c6_features,
    get_c6_feature_cols,
    train_lgbm_hotspot_classifier,
    train_logreg_hotspot_classifier,
)
from ttwin.twin.engine import TwinEngine  # noqa: E402

_OUT_DIR = _REPO / "experiments" / "c6_load_aware_alerting_20261208"
_MAIN_DELTAS = [0.05, 0.10, 0.20]
_PARETO_DELTAS = [0.02, 0.05, 0.08, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50]
_PARETO_MAX_BUDGET = {"d1": 3.0, "d2": 5.0}


def _prepare_cluster_horizon(
    cluster: str,
    engine: TwinEngine,
    horizon: int,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build strictly partitioned train, val_sel, val_cal (30m), and TEST (30m) frames."""
    info = engine._models_info[f"monitoring_{horizon}"]
    b = info["boundaries"]
    tr_end = pd.Timestamp(b["train_end"])
    vs_start = pd.Timestamp(b["val_sel_start"])
    vs_end = pd.Timestamp(b["val_sel_end"])
    vc_start = pd.Timestamp(b["val_cal_start"])
    vc_end = pd.Timestamp(b["val_cal_end"])
    te_start = pd.Timestamp(b["test_start"])
    te_end = pd.Timestamp(b["test_end"])

    stride_steps = int(engine._config["replay"]["stride_minutes"]) // 10
    p3_feats = info["feature_names"]
    q_hat = float(info.get("q_hat", 0.0))
    m_pt = engine._models[f"{cluster}_monitoring_{horizon}_point"]
    m_hi = engine._models[f"{cluster}_monitoring_{horizon}_upper"]

    W = float(engine._warn_thresh)
    h_hours = horizon / 6.0
    h_delta = pd.Timedelta(minutes=horizon * 10)

    c6_cols_f2 = get_c6_feature_cols("F2", cluster)

    cache = pd.read_parquet(_REPO / "data" / "twin_cache" / f"{cluster}_forecasts.parquet")
    sub_cache = cache[cache["horizon"] == horizon][["host", "time", "point", "upper", "actual_future"]].copy()
    sub_cache["time"] = pd.to_datetime(sub_cache["time"])

    tr_parts, vs_parts, vc_parts, te_parts = [], [], [], []

    for host in engine.hosts():
        hdata = engine._data[engine._data["Series"] == host]
        if len(hdata) < 2:
            continue
        fdf_p3 = engine._build_monitoring_features(hdata).sort_values("Time").reset_index(drop=True)
        fdf_c6 = _build_single_host_c6_features(hdata).sort_values("Time").reset_index(drop=True)

        # Merge causal C6 columns onto exact P3 grid timeline
        extra_c6 = [c for c in c6_cols_f2 if c not in fdf_p3.columns]
        merged = pd.concat([fdf_p3, fdf_c6[extra_c6]], axis=1)
        merged["actual_future"] = merged["CPU_Temperature"].shift(-horizon)
        merged["ewma_slope_1h"] = merged["CPU_Temperature"].diff().ewm(span=6, min_periods=1).mean() * 6.0

        # Train rows: features <= t and future target t + h <= train_end
        tr = merged[(merged["Time"] + h_delta <= tr_end) & (merged["CPU_Temperature"] < W) & merged["actual_future"].notna()].copy()
        if len(tr) > 0:
            tr["y"] = (tr["actual_future"] >= W).astype(np.int32)
            tr_parts.append(tr[["Series", "Time", "y"] + c6_cols_f2])

        # val_sel rows: val_sel_start <= t and t + h <= val_sel_end
        vs = merged[
            (merged["Time"] >= vs_start)
            & (merged["Time"] + h_delta <= vs_end)
            & (merged["CPU_Temperature"] < W)
            & merged["actual_future"].notna()
        ].copy()
        if len(vs) > 0:
            vs["y"] = (vs["actual_future"] >= W).astype(np.int32)
            vs_parts.append(vs[["Series", "Time", "y"] + c6_cols_f2])

        # val_cal 30-min stride identical to P3
        v = merged[(merged["Time"] >= vc_start) & (merged["Time"] <= vc_end)].iloc[::stride_steps].copy()
        if len(v) > 0:
            valid_x = v[p3_feats].notna().all(axis=1) & v["CPU_Temperature"].notna()
            v["point"] = np.nan
            v["upper"] = np.nan
            if valid_x.any():
                Xv = v.loc[valid_x, p3_feats].to_numpy(dtype=np.float64)
                base_c = v.loc[valid_x, "CPU_Temperature"].to_numpy(dtype=np.float64)
                v.loc[valid_x, "point"] = base_c + m_pt.predict(Xv)
                v.loc[valid_x, "upper"] = base_c + m_hi.predict(Xv) + q_hat
            v = v.rename(columns={"Series": "host", "Time": "time", "CPU_Temperature": "curr_temp"})
            # Align CPU_Temperature feature alias cleanly
            v["CPU_Temperature"] = v["curr_temp"]
            v["ewma_proj"] = v["curr_temp"] + v["ewma_slope_1h"] * h_hours
            v["eligible"] = (
                v["curr_temp"].notna()
                & (v["curr_temp"] < W)
                & v["actual_future"].notna()
                & v["upper"].notna()
                & v["point"].notna()
                & v["ewma_slope_1h"].notna()
            )
            v["event"] = v["eligible"] & (v["actual_future"] >= W)
            v["split"] = "val_cal"
            vc_parts.append(
                v[["host", "time", "curr_temp", "point", "upper", "ewma_proj", "actual_future", "eligible", "event", "split"] + c6_cols_f2]
            )

        # TEST 30-min stride merged to twin_cache identically to P3
        t = merged[(merged["Time"] >= te_start) & (merged["Time"] <= te_end)].copy()
        if len(t) > 0:
            t = t.rename(columns={"Series": "host", "Time": "time", "CPU_Temperature": "curr_temp"})
            t["CPU_Temperature"] = t["curr_temp"]
            hc = sub_cache[sub_cache["host"] == host]
            if len(hc) > 0:
                tm = hc.merge(
                    t[["host", "time", "curr_temp", "ewma_slope_1h"] + c6_cols_f2],
                    on=["host", "time"],
                    how="inner",
                ).sort_values("time")
                tm["ewma_proj"] = tm["curr_temp"] + tm["ewma_slope_1h"] * h_hours
                tm["eligible"] = (
                    tm["curr_temp"].notna()
                    & (tm["curr_temp"] < W)
                    & tm["actual_future"].notna()
                    & tm["upper"].notna()
                    & tm["point"].notna()
                    & tm["ewma_slope_1h"].notna()
                )
                tm["event"] = tm["eligible"] & (tm["actual_future"] >= W)
                tm["split"] = "TEST"
                te_parts.append(
                    tm[["host", "time", "curr_temp", "point", "upper", "ewma_proj", "actual_future", "eligible", "event", "split"] + c6_cols_f2]
                )

    tr_df = pd.concat(tr_parts, ignore_index=True)
    vs_df = pd.concat(vs_parts, ignore_index=True)
    vc_df = pd.concat(vc_parts, ignore_index=True).sort_values(["host", "time"]).reset_index(drop=True)
    te_df = pd.concat(te_parts, ignore_index=True).sort_values(["host", "time"]).reset_index(drop=True)
    return tr_df, vs_df, vc_df, te_df


def _plot_pareto(pdf: pd.DataFrame, out_path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), dpi=150)
    styles = [
        ("LGBM-F1-CRC", "#1f77b4", "-", "o"),
        ("LGBM-F0-CRC", "#2ca02c", "--", "s"),
        ("LGBM-F2-CRC", "#9467bd", ":", "^"),
        ("CRC-CQR (1/1)", "#d62728", "-", "D"),
        ("Persistence + CRC", "#ff7f0e", "-.", "v"),
        ("EWMA Trend + CRC", "#7f7f7f", ":", "x"),
    ]
    for ri, cl in enumerate(("D1", "D2")):
        bmax = _PARETO_MAX_BUDGET[cl.lower()]
        for ci, hz in enumerate(("+1h", "+6h")):
            ax = axes[ri, ci]
            sub = pdf[(pdf["cluster"] == cl) & (pdf["horizon"] == hz)]
            for det, col, ls, mk in styles:
                d = sub[sub["detector"] == det].sort_values("alerts_per_host_day")
                if len(d) > 0:
                    ax.plot(d["alerts_per_host_day"], d["episode_recall"], color=col, linestyle=ls, marker=mk, markersize=4, label=det)
            ax.axvline(bmax, color="#444", linestyle="--", linewidth=0.9, label=f"Cap ({bmax})")
            ax.set_xlim(0, max(bmax * 2.0, 6.0))
            ax.set_ylim(0.0, 1.03)
            ax.set_title(f"{cl} {hz}")
            ax.set_xlabel("Alerts / host / day")
            ax.set_ylabel("Episode Recall")
            ax.grid(alpha=0.25)
            if ri == 0 and ci == 0:
                ax.legend(fontsize=7, loc="lower right")
    fig.suptitle("P6 (C6): Load-Aware Hotspot Classifiers vs P3 Baselines under CRC", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    _OUT_DIR.mkdir(parents=True, exist_ok=True)
    metric_rows: List[dict] = []
    pareto_rows: List[dict] = []
    weekly_rows: List[dict] = []
    rank_rows: List[dict] = []
    fi_rows: List[dict] = []
    shap_rows: List[dict] = []

    engines = {"d1": TwinEngine("d1"), "d2": TwinEngine("d2")}

    for cluster in ("d1", "d2"):
        engine = engines[cluster]
        W = float(engine._warn_thresh)
        for horizon in (6, 36):
            horizon_label = f"+{horizon // 6}h"
            horizon_min = horizon * 10
            print(f"[{cluster.upper()} {horizon_label}] Preparing frames & training classifiers...", flush=True)
            tr_df, vs_df, val_df, test_df = _prepare_cluster_horizon(cluster, engine, horizon)

            # Train F0, F1, F2 LightGBM classifiers + LogReg-F1
            models = {}
            for tier in ("F0", "F1", "F2"):
                cols = get_c6_feature_cols(tier, cluster)
                booster = train_lgbm_hotspot_classifier(
                    tr_df[cols].to_numpy(dtype=np.float64),
                    tr_df["y"].to_numpy(dtype=np.int32),
                    vs_df[cols].to_numpy(dtype=np.float64),
                    vs_df["y"].to_numpy(dtype=np.int32),
                    seed=42,
                )
                models[tier] = (cols, booster)
                val_df[f"prob_{tier}"] = booster.predict(val_df[cols].to_numpy(dtype=np.float64))
                test_df[f"prob_{tier}"] = booster.predict(test_df[cols].to_numpy(dtype=np.float64))

            f1_cols = get_c6_feature_cols("F1", cluster)
            logreg = train_logreg_hotspot_classifier(
                tr_df[f1_cols].to_numpy(dtype=np.float64),
                tr_df["y"].to_numpy(dtype=np.int32),
                seed=42,
            )
            val_df["prob_LR_F1"] = logreg.predict_proba(val_df[f1_cols].to_numpy(dtype=np.float64))[:, 1]
            test_df["prob_LR_F1"] = logreg.predict_proba(test_df[f1_cols].to_numpy(dtype=np.float64))[:, 1]

            # D1 F1 feature importance + TreeSHAP summary
            if cluster == "d1":
                _, f1_booster = models["F1"]
                gains = f1_booster.feature_importance(importance_type="gain")
                splits = f1_booster.feature_importance(importance_type="split")
                for fname, gval, sval in zip(f1_cols, gains, splits):
                    fi_rows.append({
                        "cluster": "D1", "horizon": horizon_label, "feature": fname,
                        "gain": round(float(gval), 2), "splits": int(sval),
                    })
                rng = np.random.RandomState(42)
                elig_te = test_df[test_df["eligible"]].reset_index(drop=True)
                samp_idx = rng.choice(len(elig_te), size=min(2000, len(elig_te)), replace=False)
                X_samp = elig_te.iloc[samp_idx][f1_cols].to_numpy(dtype=np.float64)
                explainer = shap.TreeExplainer(f1_booster)
                sv = explainer.shap_values(X_samp)
                if isinstance(sv, list):
                    sv = sv[-1]
                mean_abs = np.mean(np.abs(np.asarray(sv, dtype=np.float64)), axis=0)
                for fname, mval in zip(f1_cols, mean_abs):
                    shap_rows.append({
                        "cluster": "D1", "horizon": horizon_label, "feature": fname,
                        "mean_abs_shap": round(float(mval), 5),
                    })

            full_df = pd.concat([val_df, test_df], ignore_index=True).sort_values(["host", "time"]).reset_index(drop=True)
            is_test_mask = (full_df["split"] == "TEST").to_numpy()
            test_in_full = full_df[is_test_mask].reset_index(drop=True)

            # Descriptive AUROC / AUPRC on eligible TEST rows
            elig_mask = test_in_full["eligible"].to_numpy(dtype=bool)
            y_test_row = test_in_full.loc[elig_mask, "event"].to_numpy(dtype=int)
            for name, col in [
                ("LGBM-F0", "prob_F0"),
                ("LGBM-F1", "prob_F1"),
                ("LGBM-F2", "prob_F2"),
                ("LogReg-F1", "prob_LR_F1"),
                ("Persistence", "curr_temp"),
            ]:
                s = test_in_full.loc[elig_mask, col].to_numpy(dtype=np.float64)
                rank_rows.append({
                    "cluster": cluster.upper(), "horizon": horizon_label, "model": name,
                    "n_elig_rows": int(elig_mask.sum()), "n_pos_rows": int(y_test_row.sum()),
                    "auroc": round(float(roc_auc_score(y_test_row, s)), 4),
                    "auprc": round(float(average_precision_score(y_test_row, s)), 4),
                })

            # Episode tables and gaps for all detectors
            det_configs = [
                ("LGBM-F0-CRC", "prob_F0", 1.0),
                ("LGBM-F1-CRC", "prob_F1", 1.0),
                ("LGBM-F2-CRC", "prob_F2", 1.0),
                ("LogReg-F1-CRC", "prob_LR_F1", 1.0),
                ("CRC-CQR (1/1)", "upper", W),
                ("Persistence + CRC", "curr_temp", W),
                ("EWMA Trend + CRC", "ewma_proj", W),
            ]
            ep_val: Dict[str, pd.DataFrame] = {}
            ep_full: Dict[str, pd.DataFrame] = {}
            hg_test: Dict[str, np.ndarray] = {}
            for dname, scol, thr in det_configs:
                ev, _ = compute_episode_critical_margins(val_df, scol, thr, k=1, m=1)
                ef, hg_f = compute_episode_critical_margins(full_df, scol, thr, k=1, m=1)
                ep_val[dname] = ev
                ep_full[dname] = ef
                hg_test[dname] = hg_f[is_test_mask]

            n_cal_ep = len(ep_val["LGBM-F1-CRC"])
            # Evaluate Pareto grid
            for delta in _PARETO_DELTAS:
                is_main = delta in _MAIN_DELTAS
                n_boot = 2000 if is_main else 100
                specs = []
                for dname, _, _ in det_configs:
                    lam = crc_episode_margin(ep_val[dname]["tau_e"].to_numpy(), delta)
                    specs.append((dname, hg_test[dname] <= lam, lam))

                if is_main:
                    roll_f1 = causal_rolling_crc_margins(
                        ep_val["LGBM-F1-CRC"], ep_full["LGBM-F1-CRC"], test_in_full["time"],
                        delta=delta, horizon_minutes=horizon_min, window_days=14.0,
                    )
                    roll_cqr = causal_rolling_crc_margins(
                        ep_val["CRC-CQR (1/1)"], ep_full["CRC-CQR (1/1)"], test_in_full["time"],
                        delta=delta, horizon_minutes=horizon_min, window_days=14.0,
                    )
                    specs.append(("Rolling-LGBM-F1-CRC", hg_test["LGBM-F1-CRC"] <= roll_f1, float(np.median(roll_f1))))
                    specs.append(("Rolling-CRC-CQR (1/1)", hg_test["CRC-CQR (1/1)"] <= roll_cqr, float(np.median(roll_cqr))))

                for dname, alerts, lam_val in specs:
                    m_res = evaluate_alert_metrics(test_in_full, alerts, n_boot=n_boot, seed=42)
                    if is_main:
                        metric_rows.append({
                            "cluster": cluster.upper(), "horizon": horizon_label, "horizon_steps": horizon,
                            "delta": delta, "detector": dname, "lambda_hat": round(float(lam_val), 4),
                            "n_cal_episodes": n_cal_ep, **m_res,
                        })
                    if not dname.startswith("Rolling-"):
                        pareto_rows.append({
                            "cluster": cluster.upper(), "horizon": horizon_label, "delta": delta,
                            "detector": dname, "lambda_hat": round(float(lam_val), 4),
                            "alerts_per_host_day": m_res["alerts_per_host_day"],
                            "episode_recall": m_res["episode_recall"],
                            "episode_fnr": m_res["episode_fnr"],
                            "step_precision": m_res["step_precision"],
                        })

            # Weekly drift at delta = 0.10 for LGBM-F1-CRC vs Rolling-LGBM-F1-CRC vs CRC-CQR
            t0_w = test_in_full["time"].min()
            test_in_full["week_idx"] = ((_to_epoch_seconds(test_in_full["time"]) - float(_to_epoch_seconds(pd.Series([t0_w]))[0])) // (7.0 * 86400.0)).astype(int) + 1
            lam_f1_10 = crc_episode_margin(ep_val["LGBM-F1-CRC"]["tau_e"].to_numpy(), 0.10)
            roll_f1_10 = causal_rolling_crc_margins(ep_val["LGBM-F1-CRC"], ep_full["LGBM-F1-CRC"], test_in_full["time"], 0.10, horizon_min, 14.0)
            lam_cqr_10 = crc_episode_margin(ep_val["CRC-CQR (1/1)"]["tau_e"].to_numpy(), 0.10)
            for wk, wdf in test_in_full.groupby("week_idx"):
                idx_w = wdf.index.to_numpy()
                for dname, al_w in [
                    ("LGBM-F1-CRC", hg_test["LGBM-F1-CRC"][idx_w] <= lam_f1_10),
                    ("Rolling-LGBM-F1-CRC", hg_test["LGBM-F1-CRC"][idx_w] <= roll_f1_10[idx_w]),
                    ("CRC-CQR (1/1)", hg_test["CRC-CQR (1/1)"][idx_w] <= lam_cqr_10),
                ]:
                    wm = evaluate_alert_metrics(wdf.reset_index(drop=True), al_w, n_boot=50, seed=42)
                    weekly_rows.append({
                        "cluster": cluster.upper(), "horizon": horizon_label, "week": int(wk),
                        "detector": dname, "n_episodes": wm["n_episodes"],
                        "episode_fnr": wm["episode_fnr"], "alerts_per_host_day": wm["alerts_per_host_day"],
                        "step_precision": wm["step_precision"],
                    })

    mdf = pd.DataFrame(metric_rows)
    pdf = pd.DataFrame(pareto_rows)
    wdf_out = pd.DataFrame(weekly_rows)
    rdf = pd.DataFrame(rank_rows)
    fidf = pd.DataFrame(fi_rows)
    shapdf = pd.DataFrame(shap_rows)

    mdf.to_csv(_OUT_DIR / "metrics.csv", index=False)
    pdf.to_csv(_OUT_DIR / "pareto.csv", index=False)
    wdf_out.to_csv(_OUT_DIR / "weekly_drift.csv", index=False)
    rdf.to_csv(_OUT_DIR / "ranking_metrics.csv", index=False)
    fidf.to_csv(_OUT_DIR / "feature_importance_f1_d1.csv", index=False)
    shapdf.to_csv(_OUT_DIR / "shap_summary_f1_d1.csv", index=False)
    _plot_pareto(pdf, _OUT_DIR / "pareto_c6.png")

    # AURC Summary
    aurc_dets = ["LGBM-F0-CRC", "LGBM-F1-CRC", "LGBM-F2-CRC", "LogReg-F1-CRC", "CRC-CQR (1/1)", "Persistence + CRC", "EWMA Trend + CRC"]
    aurc_rows = []
    for cl in ("D1", "D2"):
        bmax = _PARETO_MAX_BUDGET[cl.lower()]
        for hz in ("+1h", "+6h"):
            sub = pdf[(pdf["cluster"] == cl) & (pdf["horizon"] == hz)]
            row_a = {"cluster": cl, "horizon": hz, "max_budget": bmax}
            for det in aurc_dets:
                sd = sub[sub["detector"] == det]
                row_a[det] = round(compute_aurc(sd["alerts_per_host_day"].to_numpy(), sd["episode_recall"].to_numpy(), bmax), 4)
            aurc_rows.append(row_a)
    aurc_df = pd.DataFrame(aurc_rows)
    aurc_df.to_csv(_OUT_DIR / "aurc_summary.csv", index=False)

    # Evaluate pre-registered S1, S2', S3', K1, K2
    f1_static = mdf[mdf["detector"] == "LGBM-F1-CRC"]
    f1_roll = mdf[mdf["detector"] == "Rolling-LGBM-F1-CRC"]
    s1_static = int((f1_static["episode_fnr"] <= f1_static["delta"] + 0.05).sum())
    s1_roll = int((f1_roll["episode_fnr"] <= f1_roll["delta"] + 0.05).sum())
    s1_met = (s1_static >= 9) or (s1_roll >= 10)
    k1_trig = ((12 - s1_static) >= 6) and ((12 - s1_roll) >= 6)

    wins_vs_both = int(((aurc_df["LGBM-F1-CRC"] > aurc_df["CRC-CQR (1/1)"]) & (aurc_df["LGBM-F1-CRC"] > aurc_df["Persistence + CRC"])).sum())
    wins_vs_pers = int((aurc_df["LGBM-F1-CRC"] > aurc_df["Persistence + CRC"]).sum())
    wins_vs_f0 = int((aurc_df["LGBM-F1-CRC"] > aurc_df["LGBM-F0-CRC"]).sum())

    # >= 20% alert reduction vs Persistence+CRC at matched delta in {0.10, 0.20}
    red_20_settings = 0
    red_details = []
    for cl in ("D1", "D2"):
        for hz in ("+1h", "+6h"):
            ok_d = False
            per_d_ratios = {}
            for dl in (0.10, 0.20):
                rf1 = mdf[(mdf["cluster"] == cl) & (mdf["horizon"] == hz) & (mdf["delta"] == dl) & (mdf["detector"] == "LGBM-F1-CRC")].iloc[0]
                rpr = mdf[(mdf["cluster"] == cl) & (mdf["horizon"] == hz) & (mdf["delta"] == dl) & (mdf["detector"] == "Persistence + CRC")].iloc[0]
                red = 1.0 - (rf1["alerts_per_host_day"] / rpr["alerts_per_host_day"])
                per_d_ratios[str(dl)] = {
                    "f1_aphd": rf1["alerts_per_host_day"],
                    "pers_aphd": rpr["alerts_per_host_day"],
                    "reduction_pct": round(float(red * 100.0), 2),
                }
                if red >= 0.20:
                    ok_d = True
            if ok_d:
                red_20_settings += 1
            red_details.append({"cluster": cl, "horizon": hz, **per_d_ratios, "met_20pct": ok_d})

    s2p_met = (wins_vs_both >= 3) and (red_20_settings >= 2)
    s3p_met = wins_vs_f0 >= 3
    k2_trig = wins_vs_pers < 2  # fails to beat Persistence+CRC on AURC in >= 3/4 settings

    ep_counts = mdf[mdf["delta"] == 0.10][["cluster", "horizon", "n_episodes"]].drop_duplicates().to_dict(orient="records")
    inconclusive = any(int(r["n_episodes"]) < 30 for r in ep_counts)

    verdict = "INCONCLUSIVE" if inconclusive else ("KILL" if (k1_trig or k2_trig) else ("PASS" if (s1_met and s2p_met and s3p_met) else "PARTIAL"))

    summary = {
        "elapsed_sec": round(time.time() - t0, 1),
        "test_episodes": ep_counts,
        "s1_calibration": {"static_f1_within_tol": s1_static, "rolling_f1_within_tol": s1_roll, "met": bool(s1_met)},
        "s2_prime": {
            "aurc_wins_vs_both": wins_vs_both,
            "aurc_wins_vs_persistence": wins_vs_pers,
            "settings_ge_20pct_reduction": red_20_settings,
            "details": red_details,
            "met": bool(s2p_met),
        },
        "s3_prime": {"aurc_wins_f1_over_f0": wins_vs_f0, "met": bool(s3p_met)},
        "k1_triggered": bool(k1_trig),
        "k2_triggered": bool(k2_trig),
        "verdict": verdict,
    }
    (_OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\n=== AURC SUMMARY ===")
    print(aurc_df.to_string(index=False))
    print("\n=== RANKING DIAGNOSTICS ===")
    print(rdf.to_string(index=False))
    print("\n=== VERDICT SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
