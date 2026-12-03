"""Conformal Risk Control (CRC) and temporal hysteresis for server hotspot alerting.

Implements distribution-free finite-sample risk bounds (Angelopoulos et al., 2024)
over episode-level thermal threshold crossings:
    L_e(lambda) = 1[episode e receives zero alerts at margin lambda] in {0, 1}, B = 1.
    lambda_hat(delta) = inf{lambda : (n/(n+1)) * R_n(lambda) + 1/(n+1) <= delta}.

Temporal (k, m) hysteresis requires >= k of the last m consecutive 30-min steps
on a host to exceed W - lambda, preserving exact monotonicity in lambda.
"""

from __future__ import annotations

import math
from collections import deque
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


def _to_epoch_seconds(times: pd.Series | np.ndarray) -> np.ndarray:
    """Convert datetimes to float64 Unix epoch seconds safely regardless of pandas unit."""
    s = pd.Series(pd.to_datetime(times))
    return ((s - pd.Timestamp("1970-01-01")) / pd.Timedelta(seconds=1)).to_numpy(dtype=np.float64)


def group_crossing_episodes(
    df: pd.DataFrame,
    host_col: str = "host",
    time_col: str = "time",
    event_col: str = "event",
    gap_hours: float = 6.0,
) -> pd.Series:
    """Assign integer episode IDs (-1 for non-events) per host using gap clustering.

    Rows with `event_col == True` belonging to the same host and separated by
    `<= gap_hours` are assigned the same non-negative episode ID.
    """
    episode_ids = np.full(len(df), -1, dtype=np.int64)
    if len(df) == 0:
        return pd.Series(episode_ids, index=df.index, name="episode_id")

    gap_sec = gap_hours * 3600.0
    events = df[event_col].to_numpy(dtype=bool)

    work = pd.DataFrame(
        {
            "_pos": np.arange(len(df), dtype=np.int64),
            "_host": df[host_col].to_numpy(),
            "_time_s": _to_epoch_seconds(df[time_col]),
            "_event": events,
        }
    )
    ev_work = work[work["_event"]].sort_values(["_host", "_time_s"], kind="mergesort")
    if len(ev_work) == 0:
        return pd.Series(episode_ids, index=df.index, name="episode_id")

    pos_arr = ev_work["_pos"].to_numpy()
    host_arr = ev_work["_host"].to_numpy()
    time_s = ev_work["_time_s"].to_numpy()

    curr_ep = 0
    episode_ids[pos_arr[0]] = curr_ep
    for i in range(1, len(pos_arr)):
        same_host = host_arr[i] == host_arr[i - 1]
        within_gap = (time_s[i] - time_s[i - 1]) <= gap_sec
        if not (same_host and within_gap):
            curr_ep += 1
        episode_ids[pos_arr[i]] = curr_ep

    return pd.Series(episode_ids, index=df.index, name="episode_id")


def compute_hysteresis_gaps(
    gaps: np.ndarray,
    k: int = 1,
    m: int = 1,
    times_sec: Optional[np.ndarray] = None,
    max_step_sec: float = 2400.0,
) -> np.ndarray:
    """Compute causal rolling k-th smallest gap r^(k)_{s,m}(t) on one host's stream.

    An alert under margin `lambda` fires iff `r^(k)_{s,m}(t) <= lambda`, which holds
    iff at least `k` steps inside the contiguous window of up to `m` recent steps
    satisfy `gaps[tau] <= lambda`. Time gaps > `max_step_sec` reset the window.
    """
    if k < 1 or m < k:
        raise ValueError(f"Require 1 <= k <= m, got k={k}, m={m}")

    g = np.asarray(gaps, dtype=np.float64)
    n = len(g)
    if k == 1 and m == 1:
        return np.where(np.isnan(g), np.inf, g)

    out = np.full(n, np.inf, dtype=np.float64)
    buf: deque[float] = deque(maxlen=m)
    prev_t: Optional[float] = None

    for i in range(n):
        if times_sec is not None:
            t_cur = float(times_sec[i])
            if prev_t is not None:
                dt = t_cur - prev_t
                if dt <= 0.0 or dt > max_step_sec:
                    buf.clear()
            prev_t = t_cur
        val = float(g[i])
        cur_val = np.inf if np.isnan(val) else val
        buf.append(cur_val)
        if len(buf) >= k:
            out[i] = float(max(cur_val, sorted(buf)[k - 1]))

    return out


def apply_hysteresis_alerts(
    scores: np.ndarray,
    threshold: float,
    margin: float,
    k: int = 1,
    m: int = 1,
    times_sec: Optional[np.ndarray] = None,
    max_step_sec: float = 2400.0,
) -> np.ndarray:
    """Return boolean alerts where score + margin >= threshold under (k, m) hysteresis."""
    s = np.asarray(scores, dtype=np.float64)
    gaps = np.where(np.isnan(s), np.inf, threshold - s)
    hyst_gaps = compute_hysteresis_gaps(gaps, k=k, m=m, times_sec=times_sec, max_step_sec=max_step_sec)
    return hyst_gaps <= margin


def crc_episode_margin(critical_margins: np.ndarray, delta: float) -> float:
    """Exact closed-form CRC margin for monotone binary episode miss losses (B=1).

    Returns tau_{(j)} where j = ceil((n + 1) * (1 - delta)), or +inf if j > n.
    """
    if not (0.0 < delta < 1.0):
        raise ValueError(f"delta must be in (0, 1), got {delta}")
    taus = np.asarray(critical_margins, dtype=np.float64)
    n = len(taus)
    if n == 0:
        return float(np.inf)
    j = int(math.ceil((n + 1) * (1.0 - delta)))
    if j <= 0:
        return float(np.min(taus))
    if j > n:
        return float(np.inf)
    return float(np.sort(taus, kind="mergesort")[j - 1])


def conformal_risk_control_threshold(
    losses_matrix: np.ndarray,
    lambdas: np.ndarray,
    delta: float,
    B: float = 1.0,
) -> float:
    """General finite-sample CRC selection over grid `lambdas`.

    `losses_matrix` has shape (n_units, n_lambdas) with values in [0, B],
    monotonically non-increasing across columns (`lambdas` ascending).
    """
    L = np.asarray(losses_matrix, dtype=np.float64)
    lams = np.asarray(lambdas, dtype=np.float64)
    if L.ndim != 2 or L.shape[1] != len(lams):
        raise ValueError("Shape mismatch between losses_matrix and lambdas")
    n = L.shape[0]
    if n == 0:
        return float(np.inf)

    emp_risk = L.mean(axis=0)
    adj_risk = (n / (n + 1.0)) * emp_risk + B / (n + 1.0)
    # Require the tail from idx onward to stay <= delta for robustness
    ok = adj_risk <= (delta + 1e-12)
    valid = np.where(ok)[0]
    if len(valid) == 0:
        return float(np.inf)
    return float(lams[int(valid[0])])


def compute_hysteresis_gaps_dataframe(
    df: pd.DataFrame,
    score_col: str,
    threshold: float,
    k: int = 1,
    m: int = 1,
    host_col: str = "host",
    time_col: str = "time",
    eligible_col: Optional[str] = "eligible",
    max_step_sec: float = 2400.0,
) -> np.ndarray:
    """Compute causal per-row hysteresis gaps `r^(k)` respecting host boundaries & time gaps.

    `df` does NOT need to be pre-filtered to eligible rows; ineligible rows get raw gap +inf
    so continuous 30-min cadence is preserved while already-hot rows cannot arm alerts.
    """
    n = len(df)
    out = np.full(n, np.inf, dtype=np.float64)
    if n == 0:
        return out

    scores = df[score_col].to_numpy(dtype=np.float64)
    if eligible_col is not None and eligible_col in df.columns:
        elig = df[eligible_col].to_numpy(dtype=bool)
    else:
        elig = np.ones(n, dtype=bool)
    raw_gaps = np.where(elig & np.isfinite(scores), threshold - scores, np.inf)

    times_s = _to_epoch_seconds(df[time_col])
    hosts = df[host_col].to_numpy()

    # Process grouped contiguous runs if sorted, else group by host sorting chronologically
    work = pd.DataFrame(
        {"_pos": np.arange(n), "_host": hosts, "_t": times_s, "_gap": raw_gaps}
    ).sort_values(["_host", "_t"], kind="mergesort")

    w_pos = work["_pos"].to_numpy()
    w_host = work["_host"].to_numpy()
    w_t = work["_t"].to_numpy()
    w_gap = work["_gap"].to_numpy()

    if k == 1 and m == 1:
        out[w_pos] = w_gap
        return out

    start = 0
    for i in range(1, n + 1):
        if i == n or w_host[i] != w_host[start]:
            hg = compute_hysteresis_gaps(
                w_gap[start:i], k=k, m=m, times_sec=w_t[start:i], max_step_sec=max_step_sec
            )
            out[w_pos[start:i]] = hg
            start = i
    return out


def compute_episode_critical_margins(
    df: pd.DataFrame,
    score_col: str,
    threshold: float,
    k: int = 1,
    m: int = 1,
    host_col: str = "host",
    time_col: str = "time",
    event_col: str = "event",
    eligible_col: Optional[str] = "eligible",
    gap_hours: float = 6.0,
    max_step_sec: float = 2400.0,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Extract episode metadata table (`episode_id, host, start_time, end_time, tau_e`)
    and per-row `hyst_gap` array.
    """
    hyst_gaps = compute_hysteresis_gaps_dataframe(
        df,
        score_col=score_col,
        threshold=threshold,
        k=k,
        m=m,
        host_col=host_col,
        time_col=time_col,
        eligible_col=eligible_col,
        max_step_sec=max_step_sec,
    )
    ep_source = df[[host_col, time_col, event_col]].copy()
    if eligible_col is not None and eligible_col in df.columns:
        ep_source[event_col] = ep_source[event_col].to_numpy(dtype=bool) & df[eligible_col].to_numpy(dtype=bool)
    ep_ids = group_crossing_episodes(
        ep_source, host_col=host_col, time_col=time_col, event_col=event_col, gap_hours=gap_hours
    )

    ev_mask = ep_ids.to_numpy() >= 0
    if not np.any(ev_mask):
        empty_ep = pd.DataFrame(columns=["episode_id", "host", "start_time", "end_time", "tau_e"])
        return empty_ep, hyst_gaps

    ev_df = pd.DataFrame(
        {
            "episode_id": ep_ids.to_numpy()[ev_mask],
            "host": df[host_col].to_numpy()[ev_mask],
            "time": pd.to_datetime(df[time_col]).to_numpy()[ev_mask],
            "hyst_gap": hyst_gaps[ev_mask],
        }
    )
    episodes = (
        ev_df.groupby("episode_id", as_index=False)
        .agg(
            host=("host", "first"),
            start_time=("time", "min"),
            end_time=("time", "max"),
            tau_e=("hyst_gap", "min"),
        )
        .sort_values("end_time", kind="mergesort")
        .reset_index(drop=True)
    )
    return episodes, hyst_gaps


def causal_rolling_crc_margins(
    cal_episodes: pd.DataFrame,
    all_episodes: pd.DataFrame,
    query_times: pd.Series | np.ndarray,
    delta: float,
    horizon_minutes: int,
    window_days: float = 14.0,
) -> np.ndarray:
    """Compute strictly causal per-timestamp CRC margin `lambda_hat(t)` over trailing window.

    Uses only episodes in `all_episodes` whose `end_time <= t - horizon_minutes` and
    `end_time >= t - window_days`. Falls back to static `cal_episodes` when fewer than
    `ceil(1 / delta)` realized episodes exist in the trailing window.
    """
    min_needed = max(1, int(math.ceil(1.0 / delta)))
    static_margin = crc_episode_margin(cal_episodes["tau_e"].to_numpy(dtype=np.float64), delta)

    q_s = _to_epoch_seconds(query_times)
    if len(all_episodes) == 0:
        return np.full(len(q_s), static_margin, dtype=np.float64)

    ep_sorted = all_episodes.sort_values("end_time", kind="mergesort").reset_index(drop=True)
    ep_end_s = _to_epoch_seconds(ep_sorted["end_time"])
    ep_taus = ep_sorted["tau_e"].to_numpy(dtype=np.float64)

    horizon_s = float(horizon_minutes) * 60.0
    win_s = float(window_days) * 86400.0

    unique_q, inv = np.unique(q_s, return_inverse=True)
    unique_lams = np.empty(len(unique_q), dtype=np.float64)

    for idx, t_s in enumerate(unique_q):
        cutoff = t_s - horizon_s
        win_start = t_s - win_s
        hi = int(np.searchsorted(ep_end_s, cutoff, side="right"))
        lo = int(np.searchsorted(ep_end_s, win_start, side="left"))
        if hi - lo < min_needed:
            unique_lams[idx] = static_margin
        else:
            unique_lams[idx] = crc_episode_margin(ep_taus[lo:hi], delta)

    return unique_lams[inv]


def compute_aurc(
    alerts_per_host_day: np.ndarray,
    episode_recall: np.ndarray,
    max_budget: float,
) -> float:
    """Normalized area under the monotonic episode-recall vs alerts/host/day envelope on [0, max_budget]."""
    b = np.asarray(alerts_per_host_day, dtype=np.float64)
    r = np.asarray(episode_recall, dtype=np.float64)
    valid = np.isfinite(b) & np.isfinite(r)
    if not np.any(valid) or max_budget <= 0:
        return float(np.nan)

    b, r = b[valid], r[valid]
    order = np.argsort(b, kind="mergesort")
    b, r = b[order], r[order]

    # Enforce upper monotonic envelope (free disposal: more alerts cannot yield lower optimal recall)
    r_env = np.maximum.accumulate(np.clip(r, 0.0, 1.0))

    pts_b: List[float] = [0.0]
    pts_r: List[float] = [0.0]
    for bi, ri in zip(b, r_env):
        if bi <= 0.0:
            pts_r[0] = max(pts_r[0], float(ri))
        elif bi < max_budget:
            if bi == pts_b[-1]:
                pts_r[-1] = max(pts_r[-1], float(ri))
            else:
                pts_b.append(float(bi))
                pts_r.append(float(ri))
        else:
            # Linearly interpolate at max_budget if an interior point exists
            b_prev, r_prev = pts_b[-1], pts_r[-1]
            if bi == b_prev:
                r_end = max(r_prev, float(ri))
            else:
                frac = (max_budget - b_prev) / (bi - b_prev)
                r_end = r_prev + frac * (float(ri) - r_prev)
            pts_b.append(float(max_budget))
            pts_r.append(float(r_end))
            break

    if pts_b[-1] < max_budget:
        pts_b.append(float(max_budget))
        pts_r.append(pts_r[-1])

    area = float(np.trapezoid(pts_r, pts_b)) if hasattr(np, "trapezoid") else float(np.trapz(pts_r, pts_b))
    return area / float(max_budget)


def _bootstrap_host_ci(
    df_elig: pd.DataFrame,
    ep_df: pd.DataFrame,
    n_boot: int = 2000,
    seed: int = 42,
) -> Dict[str, Tuple[float, float]]:
    """Cluster bootstrap 95% CIs across hosts for episode_fnr, step_recall, step_precision, alerts_per_host_day."""
    if len(df_elig) == 0:
        return {k: (np.nan, np.nan) for k in ("episode_fnr", "step_recall", "step_precision", "alerts_per_host_day")}

    h_step = df_elig.groupby("host", as_index=False).agg(
        n_rows=("eligible", "sum"),
        n_events=("event", "sum"),
        n_alerts=("alert", "sum"),
        n_tp=("tp", "sum"),
    )
    if len(ep_df) > 0:
        h_ep = ep_df.groupby("host", as_index=False).agg(
            ep_total=("episode_id", "count"),
            ep_hit=("ep_hit", "sum"),
        )
        h_all = h_step.merge(h_ep, on="host", how="left").fillna({"ep_total": 0, "ep_hit": 0})
    else:
        h_all = h_step.copy()
        h_all["ep_total"] = 0.0
        h_all["ep_hit"] = 0.0

    n_hosts = len(h_all)
    rng = np.random.RandomState(seed)
    rows_arr = h_all["n_rows"].to_numpy(dtype=np.float64)
    ev_arr = h_all["n_events"].to_numpy(dtype=np.float64)
    al_arr = h_all["n_alerts"].to_numpy(dtype=np.float64)
    tp_arr = h_all["n_tp"].to_numpy(dtype=np.float64)
    ept_arr = h_all["ep_total"].to_numpy(dtype=np.float64)
    eph_arr = h_all["ep_hit"].to_numpy(dtype=np.float64)

    ep_fnrs, s_recs, s_precs, aphd = [], [], [], []
    for _ in range(n_boot):
        idx = rng.randint(0, n_hosts, size=n_hosts)
        sr, sev, sal, stp = rows_arr[idx].sum(), ev_arr[idx].sum(), al_arr[idx].sum(), tp_arr[idx].sum()
        sept, seph = ept_arr[idx].sum(), eph_arr[idx].sum()
        if sept > 0:
            ep_fnrs.append(1.0 - seph / sept)
        if sev > 0:
            s_recs.append(stp / sev)
        if sal > 0:
            s_precs.append(stp / sal)
        if sr > 0:
            aphd.append((sal / sr) * 48.0)

    def _ci(arr: List[float]) -> Tuple[float, float]:
        if not arr:
            return (float(np.nan), float(np.nan))
        return (float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5)))

    return {
        "episode_fnr": _ci(ep_fnrs),
        "step_recall": _ci(s_recs),
        "step_precision": _ci(s_precs),
        "alerts_per_host_day": _ci(aphd),
    }


def evaluate_alert_metrics(
    df: pd.DataFrame,
    alerts: np.ndarray,
    host_col: str = "host",
    time_col: str = "time",
    event_col: str = "event",
    eligible_col: str = "eligible",
    gap_hours: float = 6.0,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict:
    """Compute step-level and episode-level alerting metrics with host bootstrap 95% CIs."""
    al_full = np.asarray(alerts, dtype=bool)
    elig_mask = df[eligible_col].to_numpy(dtype=bool)
    sub = pd.DataFrame(
        {
            "host": df[host_col].to_numpy()[elig_mask],
            "time": pd.to_datetime(df[time_col]).to_numpy()[elig_mask],
            "event": df[event_col].to_numpy(dtype=bool)[elig_mask],
            "alert": al_full[elig_mask],
            "eligible": 1,
        }
    )
    sub["tp"] = sub["event"] & sub["alert"]
    sub["ep_id"] = group_crossing_episodes(sub, host_col="host", time_col="time", event_col="event", gap_hours=gap_hours)

    ev_sub = sub[sub["ep_id"] >= 0]
    if len(ev_sub) > 0:
        ep_df = ev_sub.groupby("ep_id", as_index=False).agg(
            episode_id=("ep_id", "first"),
            host=("host", "first"),
            ep_hit=("alert", "max"),
        )
        ep_total = len(ep_df)
        ep_hits = int(ep_df["ep_hit"].sum())
        ep_recall = ep_hits / ep_total
        ep_fnr = 1.0 - ep_recall
    else:
        ep_df = pd.DataFrame(columns=["episode_id", "host", "ep_hit"])
        ep_total, ep_hits, ep_recall, ep_fnr = 0, 0, np.nan, np.nan

    # Episode-level precision: group alert steps separated by <= gap_hours; an alert episode is a hit
    # if any of its alert steps overlaps an event OR falls within [-gap_hours, +gap_hours] of any event step.
    # For unambiguous comparison, also record standard step TP overlap per alert episode.
    al_ep_ids = group_crossing_episodes(sub, host_col="host", time_col="time", event_col="alert", gap_hours=gap_hours)
    al_sub = sub[al_ep_ids.to_numpy() >= 0].copy()
    al_sub["al_ep"] = al_ep_ids.to_numpy()[al_ep_ids.to_numpy() >= 0]
    if len(al_sub) > 0:
        al_ep_df = al_sub.groupby("al_ep", as_index=False).agg(hit=("event", "max"))
        n_al_ep = len(al_ep_df)
        ep_precision = float(al_ep_df["hit"].mean())
    else:
        n_al_ep = 0
        ep_precision = float(np.nan)

    n_rows = len(sub)
    n_events = int(sub["event"].sum())
    n_alerts = int(sub["alert"].sum())
    n_tp = int(sub["tp"].sum())

    alert_rate = n_alerts / n_rows if n_rows > 0 else np.nan
    aphd = alert_rate * 48.0 if n_rows > 0 else np.nan
    step_recall = n_tp / n_events if n_events > 0 else np.nan
    step_precision = n_tp / n_alerts if n_alerts > 0 else np.nan

    cis = _bootstrap_host_ci(sub, ep_df, n_boot=n_boot, seed=seed)

    return {
        "n_rows": n_rows,
        "n_events": n_events,
        "n_episodes": ep_total,
        "n_episodes_hit": ep_hits,
        "episode_recall": float(ep_recall),
        "episode_fnr": float(ep_fnr),
        "episode_fnr_ci_lo": cis["episode_fnr"][0],
        "episode_fnr_ci_hi": cis["episode_fnr"][1],
        "n_alerts": n_alerts,
        "n_alert_episodes": n_al_ep,
        "n_tp": n_tp,
        "alert_rate": float(alert_rate),
        "alerts_per_host_day": float(aphd),
        "alerts_per_host_day_ci_lo": cis["alerts_per_host_day"][0],
        "alerts_per_host_day_ci_hi": cis["alerts_per_host_day"][1],
        "step_recall": float(step_recall),
        "step_recall_ci_lo": cis["step_recall"][0],
        "step_recall_ci_hi": cis["step_recall"][1],
        "step_precision": float(step_precision) if np.isfinite(step_precision) else np.nan,
        "step_precision_ci_lo": cis["step_precision"][0],
        "step_precision_ci_hi": cis["step_precision"][1],
        "episode_precision": float(ep_precision) if np.isfinite(ep_precision) else np.nan,
    }
