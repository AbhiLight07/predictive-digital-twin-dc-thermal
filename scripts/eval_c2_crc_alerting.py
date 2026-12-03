#!/usr/bin/env python3
"""Single-shot P3 C2 evaluation: Conformal Risk-Controlled Server Hotspot Alerting.

Strictly follows the frozen pre-registration in docs/prereg_c2_crc_alerting.md:
- Calibration split: val_cal only (frozen boundaries from models/twin/{d1,d2}_metadata.json)
- Evaluation split: chronological TEST (one run, zero test tuning)
- Zero retraining of LightGBM models.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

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
from ttwin.twin.engine import TwinEngine  # noqa: E402

_OUT_DIR = _REPO / "experiments" / "c2_crc_alerting_20261203"
_MAIN_DELTAS = [0.05, 0.10, 0.20]
_PARETO_DELTAS = [0.02, 0.05, 0.08, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50]
_PARETO_MAX_BUDGET = {"d1": 3.0, "d2": 5.0}


def _build_full_horizon_frame(cluster: str, engine: TwinEngine, horizon: int) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Build causal 30-min strided frames for `val_cal` and `TEST`, preserving host timeline continuity."""
    info = engine._models_info[f"monitoring_{horizon}"]
    b = info["boundaries"]
    val_start = pd.Timestamp(b["val_cal_start"])
    val_end = pd.Timestamp(b["val_cal_end"])
    test_start = pd.Timestamp(b["test_start"])
    test_end = pd.Timestamp(b["test_end"])

    stride_steps = int(engine._config["replay"]["stride_minutes"]) // 10
    feat_names = info["feature_names"]
    q_hat = float(info.get("q_hat", 0.0))
    m_pt = engine._models[f"{cluster}_monitoring_{horizon}_point"]
    m_hi = engine._models[f"{cluster}_monitoring_{horizon}_upper"]

    W = float(engine._warn_thresh)
    h_hours = horizon / 6.0

    cache = pd.read_parquet(_REPO / "data" / "twin_cache" / f"{cluster}_forecasts.parquet")
    sub_cache = cache[cache["horizon"] == horizon][["host", "time", "point", "upper", "actual_future"]].copy()
    sub_cache["time"] = pd.to_datetime(sub_cache["time"])

    val_parts: List[pd.DataFrame] = []
    test_parts: List[pd.DataFrame] = []

    for host in engine.hosts():
        hdata = engine._data[engine._data["Series"] == host]
        if len(hdata) < 2:
            continue
        fdf = engine._build_monitoring_features(hdata).sort_values("Time").reset_index(drop=True)
        # Future target & causal EWMA 1h temperature slope on 10-min grid
        fdf["actual_future"] = fdf["CPU_Temperature"].shift(-horizon)
        # EWMA over 10-min diffs scaled to degC/hour
        fdf["ewma_slope_1h"] = fdf["CPU_Temperature"].diff().ewm(span=6, min_periods=1).mean() * 6.0

        # val_cal slice at 30-min stride anchored at val_cal_start
        v = fdf[(fdf["Time"] >= val_start) & (fdf["Time"] <= val_end)].iloc[::stride_steps].copy()
        if len(v) > 0:
            valid_x = v[feat_names].notna().all(axis=1) & v["CPU_Temperature"].notna()
            v["point"] = np.nan
            v["upper"] = np.nan
            if valid_x.any():
                Xv = v.loc[valid_x, feat_names].to_numpy(dtype=np.float64)
                base_c = v.loc[valid_x, "CPU_Temperature"].to_numpy(dtype=np.float64)
                v.loc[valid_x, "point"] = base_c + m_pt.predict(Xv)
                v.loc[valid_x, "upper"] = base_c + m_hi.predict(Xv) + q_hat
            v = v.rename(columns={"Series": "host", "Time": "time", "CPU_Temperature": "curr_temp"})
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
            val_parts.append(v[["host", "time", "curr_temp", "point", "upper", "ewma_proj", "actual_future", "eligible", "event", "split"]])

        # TEST slice aligned directly to twin_cache + grid features
        t = fdf[(fdf["Time"] >= test_start) & (fdf["Time"] <= test_end)].copy()
        if len(t) > 0:
            t = t.rename(columns={"Series": "host", "Time": "time", "CPU_Temperature": "curr_temp"})
            hc = sub_cache[sub_cache["host"] == host]
            if len(hc) > 0:
                tm = hc.merge(t[["host", "time", "curr_temp", "ewma_slope_1h"]], on=["host", "time"], how="inner").sort_values("time")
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
                test_parts.append(tm[["host", "time", "curr_temp", "point", "upper", "ewma_proj", "actual_future", "eligible", "event", "split"]])

    val_df = pd.concat(val_parts, ignore_index=True).sort_values(["host", "time"]).reset_index(drop=True)
    test_df = pd.concat(test_parts, ignore_index=True).sort_values(["host", "time"]).reset_index(drop=True)
    return val_df, test_df


def _naive_rolling_split_conformal_alerts(
    full_df: pd.DataFrame,
    test_len: int,
    W: float,
    delta: float,
    horizon: int,
    window_days: float = 7.0,
) -> np.ndarray:
    """Kotla (2026) comparator: causal 7-day rolling |actual - point| quantile without episode CRC."""
    test_part = full_df.iloc[-test_len:].copy()
    sub = full_df.dropna(subset=["point", "actual_future"]).copy()
    sub["resid"] = np.abs(sub["actual_future"] - sub["point"])
    sub["avail_s"] = _to_epoch_seconds(sub["time"]) + horizon * 600.0
    sub = sub.sort_values("avail_s", kind="mergesort").reset_index(drop=True)

    avail_s = sub["avail_s"].to_numpy()
    resids = sub["resid"].to_numpy()

    q_times_s = _to_epoch_seconds(test_part["time"])
    uniq_t, inv = np.unique(q_times_s, return_inverse=True)
    win_s = window_days * 86400.0

    # Static fallback from val_cal realized residuals before test_start
    val_sub = full_df[full_df["split"] == "val_cal"].dropna(subset=["point", "actual_future"])
    fallback_q = float(np.quantile(np.abs(val_sub["actual_future"] - val_sub["point"]), 1.0 - delta))

    uniq_q = np.empty(len(uniq_t), dtype=np.float64)
    for idx, t_s in enumerate(uniq_t):
        hi = int(np.searchsorted(avail_s, t_s, side="right"))
        lo = int(np.searchsorted(avail_s, t_s - win_s, side="left"))
        if hi - lo < 50:
            uniq_q[idx] = fallback_q
        else:
            r_win = resids[lo:hi]
            n = len(r_win)
            k = min(n, int(np.ceil((n + 1) * (1.0 - delta))))
            uniq_q[idx] = float(np.sort(r_win)[k - 1])

    q_per_row = uniq_q[inv]
    elig = test_part["eligible"].to_numpy(dtype=bool)
    pts = test_part["point"].to_numpy(dtype=np.float64)
    return elig & ((pts + q_per_row) >= W)


def main() -> None:
    _OUT_DIR.mkdir(parents=True, exist_ok=True)
    metric_rows: List[dict] = []
    pareto_rows: List[dict] = []
    weekly_rows: List[dict] = []

    engines = {"d1": TwinEngine("d1"), "d2": TwinEngine("d2")}

    for cluster in ("d1", "d2"):
        engine = engines[cluster]
        W = float(engine._warn_thresh)
        for horizon in (6, 36):
            horizon_label = f"+{horizon // 6}h"
            horizon_min = horizon * 10
            print(f"[{cluster.upper()} {horizon_label}] Preparing frames...")
            val_df, test_df = _build_full_horizon_frame(cluster, engine, horizon)
            full_df = pd.concat([val_df, test_df], ignore_index=True).sort_values(["host", "time"]).reset_index(drop=True)
            is_test_mask = (full_df["split"] == "TEST").to_numpy()
            test_in_full = full_df[is_test_mask].reset_index(drop=True)

            # Precompute critical episode tables and per-row hysteresis gaps
            ep_val_11, _ = compute_episode_critical_margins(val_df, "upper", W, k=1, m=1)
            ep_val_23, _ = compute_episode_critical_margins(val_df, "upper", W, k=2, m=3)
            ep_val_22, _ = compute_episode_critical_margins(val_df, "upper", W, k=2, m=2)
            ep_val_pers, _ = compute_episode_critical_margins(val_df, "curr_temp", W, k=1, m=1)
            ep_val_ewma, _ = compute_episode_critical_margins(val_df, "ewma_proj", W, k=1, m=1)

            ep_full_11, hg_full_11 = compute_episode_critical_margins(full_df, "upper", W, k=1, m=1)
            ep_full_23, hg_full_23 = compute_episode_critical_margins(full_df, "upper", W, k=2, m=3)

            hg_test_11 = hg_full_11[is_test_mask]
            hg_test_23 = hg_full_23[is_test_mask]
            hg_test_22 = compute_hysteresis_gaps_dataframe(full_df, "upper", W, k=2, m=2)[is_test_mask]
            hg_test_pers = compute_hysteresis_gaps_dataframe(full_df, "curr_temp", W, k=1, m=1)[is_test_mask]
            hg_test_ewma = compute_hysteresis_gaps_dataframe(full_df, "ewma_proj", W, k=1, m=1)[is_test_mask]

            # Naive rolling split-conformal needs ordered full_df with TEST slice aligned by host/time
            # Build exact naive mapping on test_in_full
            test_times_sorted = test_in_full.copy()

            # Baseline: Fixed-CQR (lambda=0) evaluated once per (cluster, horizon)
            fixed_alerts = hg_test_11 <= 0.0
            fixed_m = evaluate_alert_metrics(test_in_full, fixed_alerts, n_boot=2000, seed=42)
            n_cal_ep = len(ep_val_11)
            print(
                f"  val_cal episodes={n_cal_ep}, TEST rows={fixed_m['n_rows']}, "
                f"events={fixed_m['n_events']}, TEST episodes={fixed_m['n_episodes']}"
            )

            # Record Fixed-CQR under all three main deltas for uniform table comparison
            for delta in _MAIN_DELTAS:
                metric_rows.append({
                    "cluster": cluster.upper(), "horizon": horizon_label, "horizon_steps": horizon,
                    "delta": delta, "detector": "Fixed-CQR (lambda=0)", "lambda_hat": 0.0,
                    "n_cal_episodes": n_cal_ep, **fixed_m,
                })

            # Evaluate all Pareto deltas across the main curve detectors
            for delta in _PARETO_DELTAS:
                is_main = delta in _MAIN_DELTAS
                n_boot = 2000 if is_main else 100

                lam_11 = crc_episode_margin(ep_val_11["tau_e"].to_numpy(), delta)
                lam_23 = crc_episode_margin(ep_val_23["tau_e"].to_numpy(), delta)
                lam_22 = crc_episode_margin(ep_val_22["tau_e"].to_numpy(), delta)
                lam_pers = crc_episode_margin(ep_val_pers["tau_e"].to_numpy(), delta)
                lam_ewma = crc_episode_margin(ep_val_ewma["tau_e"].to_numpy(), delta)

                det_specs = [
                    ("CRC-CQR (1/1)", hg_test_11 <= lam_11, lam_11),
                    ("CRC-CQR + Hyst (2/3)", hg_test_23 <= lam_23, lam_23),
                    ("CRC-CQR + Hyst (2/2)", hg_test_22 <= lam_22, lam_22),
                    ("Persistence + CRC", hg_test_pers <= lam_pers, lam_pers),
                    ("EWMA Trend + CRC", hg_test_ewma <= lam_ewma, lam_ewma),
                ]

                if is_main:
                    roll_lam_11 = causal_rolling_crc_margins(
                        ep_val_11, ep_full_11, test_in_full["time"], delta=delta, horizon_minutes=horizon_min, window_days=14.0
                    )
                    roll_lam_23 = causal_rolling_crc_margins(
                        ep_val_23, ep_full_23, test_in_full["time"], delta=delta, horizon_minutes=horizon_min, window_days=14.0
                    )
                    # Causal naive rolling split-conformal comparator (Kotla 2026)
                    avail_src = full_df.dropna(subset=["point", "actual_future"]).copy()
                    avail_src["resid"] = np.abs(avail_src["actual_future"] - avail_src["point"])
                    avail_src["avail_s"] = _to_epoch_seconds(avail_src["time"]) + horizon_min * 60.0
                    avail_src = avail_src.sort_values("avail_s", kind="mergesort")
                    av_s = avail_src["avail_s"].to_numpy()
                    av_r = avail_src["resid"].to_numpy()
                    val_r = avail_src[avail_src["split"] == "val_cal"]["resid"].to_numpy()
                    fb_q = float(np.quantile(val_r, 1.0 - delta))
                    qt_s = _to_epoch_seconds(test_in_full["time"])
                    uqt, invt = np.unique(qt_s, return_inverse=True)
                    uqq = np.empty(len(uqt))
                    for ii, ts_val in enumerate(uqt):
                        hi = int(np.searchsorted(av_s, ts_val, side="right"))
                        lo = int(np.searchsorted(av_s, ts_val - 7.0 * 86400.0, side="left"))
                        if hi - lo < 50:
                            uqq[ii] = fb_q
                        else:
                            rw = av_r[lo:hi]
                            nn = len(rw)
                            kk = min(nn, int(np.ceil((nn + 1) * (1.0 - delta))))
                            uqq[ii] = float(np.sort(rw)[kk - 1])
                    q_row = uqq[invt]
                    naive_alerts = test_in_full["eligible"].to_numpy(dtype=bool) & (
                        (test_in_full["point"].to_numpy() + q_row) >= W
                    )

                    det_specs.extend([
                        ("Rolling-CRC-CQR (1/1)", hg_test_11 <= roll_lam_11, float(np.median(roll_lam_11))),
                        ("Rolling-CRC-CQR (2/3)", hg_test_23 <= roll_lam_23, float(np.median(roll_lam_23))),
                        ("Naive Rolling Split-Conf", naive_alerts, float(np.median(q_row))),
                    ])

                for det_name, alerts, lam_val in det_specs:
                    m_res = evaluate_alert_metrics(test_in_full, alerts, n_boot=n_boot, seed=42)
                    if is_main:
                        metric_rows.append({
                            "cluster": cluster.upper(), "horizon": horizon_label, "horizon_steps": horizon,
                            "delta": delta, "detector": det_name, "lambda_hat": round(float(lam_val), 4),
                            "n_cal_episodes": n_cal_ep, **m_res,
                        })
                    if det_name in ("CRC-CQR (1/1)", "CRC-CQR + Hyst (2/3)", "Persistence + CRC", "EWMA Trend + CRC"):
                        pareto_rows.append({
                            "cluster": cluster.upper(), "horizon": horizon_label, "delta": delta,
                            "detector": det_name, "lambda_hat": round(float(lam_val), 4),
                            "alerts_per_host_day": m_res["alerts_per_host_day"],
                            "episode_recall": m_res["episode_recall"],
                            "episode_fnr": m_res["episode_fnr"],
                            "step_precision": m_res["step_precision"],
                            "step_recall": m_res["step_recall"],
                        })

            # Weekly rolling-origin drift diagnostic at delta = 0.10
            t0 = test_in_full["time"].min()
            test_in_full["week_idx"] = ((_to_epoch_seconds(test_in_full["time"]) - float(_to_epoch_seconds(pd.Series([t0]))[0])) // (7.0 * 86400.0)).astype(int) + 1
            lam_11_d10 = crc_episode_margin(ep_val_11["tau_e"].to_numpy(), 0.10)
            lam_23_d10 = crc_episode_margin(ep_val_23["tau_e"].to_numpy(), 0.10)
            roll_11_d10 = causal_rolling_crc_margins(ep_val_11, ep_full_11, test_in_full["time"], 0.10, horizon_min, 14.0)
            roll_23_d10 = causal_rolling_crc_margins(ep_val_23, ep_full_23, test_in_full["time"], 0.10, horizon_min, 14.0)
            for wk, wdf in test_in_full.groupby("week_idx"):
                idx_w = wdf.index.to_numpy()
                for dname, al_w in [
                    ("CRC-CQR (1/1)", hg_test_11[idx_w] <= lam_11_d10),
                    ("CRC-CQR + Hyst (2/3)", hg_test_23[idx_w] <= lam_23_d10),
                    ("Rolling-CRC-CQR (1/1)", hg_test_11[idx_w] <= roll_11_d10[idx_w]),
                    ("Rolling-CRC-CQR (2/3)", hg_test_23[idx_w] <= roll_23_d10[idx_w]),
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
    mdf.to_csv(_OUT_DIR / "metrics.csv", index=False)
    pdf.to_csv(_OUT_DIR / "pareto.csv", index=False)
    wdf_out.to_csv(_OUT_DIR / "weekly_drift.csv", index=False)

    # Compute AURC and programmatic verdict against S1, S2, S3, K1, K2
    aurc_rows = []
    for cluster in ("D1", "D2"):
        bmax = _PARETO_MAX_BUDGET[cluster.lower()]
        for horizon in ("+1h", "+6h"):
            sub = pdf[(pdf["cluster"] == cluster) & (pdf["horizon"] == horizon)]
            row_a = {"cluster": cluster, "horizon": horizon, "max_budget": bmax}
            for det in ("CRC-CQR (1/1)", "CRC-CQR + Hyst (2/3)", "Persistence + CRC", "EWMA Trend + CRC"):
                sd = sub[sub["detector"] == det]
                row_a[det] = round(compute_aurc(sd["alerts_per_host_day"].to_numpy(), sd["episode_recall"].to_numpy(), bmax), 4)
            aurc_rows.append(row_a)
    aurc_df = pd.DataFrame(aurc_rows)
    aurc_df.to_csv(_OUT_DIR / "aurc_summary.csv", index=False)

    # S1: FNR <= delta + 0.05 in >=9/12 cells for static OR >=10/12 for rolling
    s1_static_11 = int((mdf[mdf["detector"] == "CRC-CQR (1/1)"]["episode_fnr"] <= mdf[mdf["detector"] == "CRC-CQR (1/1)"]["delta"] + 0.05).sum())
    s1_static_23 = int((mdf[mdf["detector"] == "CRC-CQR + Hyst (2/3)"]["episode_fnr"] <= mdf[mdf["detector"] == "CRC-CQR + Hyst (2/3)"]["delta"] + 0.05).sum())
    s1_roll_11 = int((mdf[mdf["detector"] == "Rolling-CRC-CQR (1/1)"]["episode_fnr"] <= mdf[mdf["detector"] == "Rolling-CRC-CQR (1/1)"]["delta"] + 0.05).sum())
    s1_roll_23 = int((mdf[mdf["detector"] == "Rolling-CRC-CQR (2/3)"]["episode_fnr"] <= mdf[mdf["detector"] == "Rolling-CRC-CQR (2/3)"]["delta"] + 0.05).sum())
    s1_met = (max(s1_static_11, s1_static_23) >= 9) or (max(s1_roll_11, s1_roll_23) >= 10)
    k1_trig = (max(s1_static_11, s1_static_23) <= 6) and (max(s1_roll_11, s1_roll_23) <= 6)

    # S2: AURC beats both Persistence+CRC and EWMA+CRC in >=3/4 settings AND >=20% alert reduction (or >=1.25x precision) in >=2/4 settings
    wins_11 = int(((aurc_df["CRC-CQR (1/1)"] > aurc_df["Persistence + CRC"]) & (aurc_df["CRC-CQR (1/1)"] > aurc_df["EWMA Trend + CRC"])).sum())
    wins_23 = int(((aurc_df["CRC-CQR + Hyst (2/3)"] > aurc_df["Persistence + CRC"]) & (aurc_df["CRC-CQR + Hyst (2/3)"] > aurc_df["EWMA Trend + CRC"])).sum())
    best_det = "CRC-CQR + Hyst (2/3)" if wins_23 >= wins_11 else "CRC-CQR (1/1)"
    wins_pers_11 = int((aurc_df["CRC-CQR (1/1)"] > aurc_df["Persistence + CRC"]).sum())
    wins_pers_23 = int((aurc_df["CRC-CQR + Hyst (2/3)"] > aurc_df["Persistence + CRC"]).sum())
    k2_trig = (wins_pers_11 <= 1) and (wins_pers_23 <= 1)

    # Matched-recall burden reduction / precision gain check at delta=0.10 & across settings
    eff_wins = 0
    eff_details = []
    for cluster in ("D1", "D2"):
        for horizon in ("+1h", "+6h"):
            # Check if any delta for CRC (1/1 or 2/3) beats or matches Persistence+CRC@delta=0.10/0.20 with >=20% lower aphd or >=1.25x precision
            pers_sub = mdf[(mdf["cluster"] == cluster) & (mdf["horizon"] == horizon) & (mdf["detector"] == "Persistence + CRC") & (mdf["delta"] == 0.10)].iloc[0]
            crc_sub = pdf[(pdf["cluster"] == cluster) & (pdf["horizon"] == horizon) & (pdf["detector"] == best_det)]
            better = crc_sub[crc_sub["episode_recall"] >= pers_sub["episode_recall"] - 0.005]
            if len(better) > 0:
                best_row = better.sort_values("alerts_per_host_day").iloc[0]
                red = 1.0 - (best_row["alerts_per_host_day"] / pers_sub["alerts_per_host_day"])
                prat = best_row["step_precision"] / pers_sub["step_precision"]
                ok = (red >= 0.20) or (prat >= 1.25)
                if ok:
                    eff_wins += 1
                eff_details.append({"cluster": cluster, "horizon": horizon, "aphd_reduction": round(float(red), 4), "prec_ratio": round(float(prat), 4), "ok": bool(ok)})
            else:
                eff_details.append({"cluster": cluster, "horizon": horizon, "ok": False})

    s2_met = (max(wins_11, wins_23) >= 3) and (eff_wins >= 2)

    # S3: Hysteresis lowers alerts/host/day vs CRC (1/1) at delta in {0.10, 0.20} with <= +0.03 FNR increase
    s3_cells = 0
    for cluster in ("D1", "D2"):
        for horizon in ("+1h", "+6h"):
            for delta in (0.10, 0.20):
                r11 = mdf[(mdf["cluster"] == cluster) & (mdf["horizon"] == horizon) & (mdf["delta"] == delta) & (mdf["detector"] == "CRC-CQR (1/1)")].iloc[0]
                r23 = mdf[(mdf["cluster"] == cluster) & (mdf["horizon"] == horizon) & (mdf["delta"] == delta) & (mdf["detector"] == "CRC-CQR + Hyst (2/3)")].iloc[0]
                if (r23["alerts_per_host_day"] < r11["alerts_per_host_day"]) and ((r23["episode_fnr"] - r11["episode_fnr"]) <= 0.03):
                    s3_cells += 1
    s3_met = s3_cells >= 5

    verdict = "KILL" if (k1_trig or k2_trig) else ("PASS" if (s1_met and s2_met) else "PARTIAL")

    summary = {
        "s1_counts_within_tol": {
            "static_1_1": s1_static_11, "static_2_3": s1_static_23,
            "rolling_1_1": s1_roll_11, "rolling_2_3": s1_roll_23,
        },
        "s1_met": s1_met,
        "k1_triggered": k1_trig,
        "aurc_wins_vs_both_baselines": {"1_1": wins_11, "2_3": wins_23, "best_det": best_det},
        "aurc_wins_vs_persistence": {"1_1": wins_pers_11, "2_3": wins_pers_23},
        "s2_eff_wins_at_matched_recall": eff_wins,
        "s2_eff_details": eff_details,
        "s2_met": s2_met,
        "k2_triggered": k2_trig,
        "s3_hyst_beneficial_cells_of_8": s3_cells,
        "s3_met": s3_met,
        "verdict": verdict,
    }
    (_OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== AURC SUMMARY ===")
    print(aurc_df.to_string(index=False))
    print("\n=== VERDICT SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
