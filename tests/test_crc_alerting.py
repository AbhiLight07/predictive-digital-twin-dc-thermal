"""Unit and synthetic validity tests for ttwin.alerting.crc."""

import numpy as np
import pandas as pd
import pytest

from ttwin.alerting.crc import (
    apply_hysteresis_alerts,
    causal_rolling_crc_margins,
    compute_aurc,
    compute_episode_critical_margins,
    compute_hysteresis_gaps,
    conformal_risk_control_threshold,
    crc_episode_margin,
    evaluate_alert_metrics,
    group_crossing_episodes,
)
from ttwin.alerting.crc import _to_epoch_seconds


def test_crc_exact_formula_and_grid_match():
    taus = np.array([0.1, 0.4, 0.9, 1.2, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0])
    # n = 10 -> delta=0.20 => ceil(11 * 0.80) = 9 => taus[8] = 3.5
    lam_closed = crc_episode_margin(taus, delta=0.20)
    assert lam_closed == pytest.approx(3.5)

    # n=10, delta=0.05 => ceil(11 * 0.95) = 11 > 10 => +inf
    assert np.isinf(crc_episode_margin(taus, delta=0.05))

    # Compare closed form against dense general CRC grid
    grid = np.linspace(0.0, 4.5, 451)
    losses = (taus[:, None] > grid[None, :]).astype(float)
    lam_grid = conformal_risk_control_threshold(losses, grid, delta=0.20, B=1.0)
    assert abs(lam_grid - lam_closed) <= 0.011

    # Smaller delta demands larger or equal margin
    assert crc_episode_margin(taus, delta=0.10) >= crc_episode_margin(taus, delta=0.25)


def test_hysteresis_monotonicity_gap_reset_and_debounce():
    scores = np.array([70.0, 74.5, 69.0, 74.2, 74.3, 68.0, 74.8, 74.9])
    thresh = 74.0
    times = np.arange(len(scores)) * 1800.0  # 30-min cadence

    # (1, 1) triggers on isolated spike at idx=1
    a11 = apply_hysteresis_alerts(scores, thresh, margin=0.0, k=1, m=1, times_sec=times)
    assert a11.tolist() == [False, True, False, True, True, False, True, True]

    # Active-confirmed (2, 3): current step must trigger AND >=2 of last 3 triggered
    a23 = apply_hysteresis_alerts(scores, thresh, margin=0.0, k=2, m=3, times_sec=times)
    assert a23.tolist() == [False, False, False, True, True, False, True, True]
    assert np.all(a23 <= a11)

    # Isolated single-step spike surrounded by long quiet window does NOT fire under (2, 3)
    quiet_spike = np.array([70.0, 75.0, 70.0, 70.0, 70.0])
    assert not np.any(apply_hysteresis_alerts(quiet_spike, thresh, margin=0.0, k=2, m=3))

    # Monotonicity in margin lambda: larger margin => superset of alerts
    a_low = apply_hysteresis_alerts(scores, thresh, margin=-0.5, k=2, m=3, times_sec=times)
    a_mid = apply_hysteresis_alerts(scores, thresh, margin=0.0, k=2, m=3, times_sec=times)
    a_hi = apply_hysteresis_alerts(scores, thresh, margin=1.0, k=2, m=3, times_sec=times)
    assert np.all(a_mid >= a_low)
    assert np.all(a_hi >= a_mid)

    # Time-gap reset (> 40 min = 2400s between idx 6 and idx 7 clears window)
    times_gap = times.copy()
    times_gap[7:] += 5400.0
    a23_gap = apply_hysteresis_alerts(scores, thresh, margin=0.0, k=2, m=3, times_sec=times_gap)
    assert a23_gap[7] == False


def test_episode_grouping_and_critical_margins():
    times = pd.to_datetime([
        "2026-01-01 00:00", "2026-01-01 00:30", "2026-01-01 08:00",
        "2026-01-01 00:30", "2026-01-01 01:00",
    ])
    df = pd.DataFrame({
        "host": ["h1", "h1", "h1", "h2", "h2"],
        "time": times,
        "event": [True, True, True, True, True],
        "eligible": [True, True, True, True, True],
        "score": [72.0, 73.5, 71.0, 70.0, 74.0],
    })
    ep = group_crossing_episodes(df, gap_hours=6.0)
    # h1 has two episodes (00:00-00:30, then 08:00 gap > 6h); h2 has one
    assert ep.tolist() == [0, 0, 1, 2, 2]

    ep_tbl, _ = compute_episode_critical_margins(df, score_col="score", threshold=74.0, k=1, m=1)
    assert len(ep_tbl) == 3
    assert ep_tbl.sort_values("episode_id")["tau_e"].tolist() == pytest.approx([0.5, 3.0, 0.0])


def test_iid_synthetic_crc_risk_guarantee():
    rng = np.random.RandomState(123)
    for delta in (0.05, 0.10, 0.20):
        fnrs = []
        for _ in range(250):
            cal_scores = rng.normal(71.0, 2.0, size=100)
            test_scores = rng.normal(71.0, 2.0, size=200)
            taus_cal = 74.0 - cal_scores
            taus_test = 74.0 - test_scores
            lam = crc_episode_margin(taus_cal, delta=delta)
            fnrs.append(float(np.mean(taus_test > lam)))
        # Angelopoulos et al. theorem guarantees E[R(lam)] <= delta
        assert np.mean(fnrs) <= delta + 0.015


def test_ar1_autocorrelated_synthetic_episode_crc_and_hysteresis():
    phi = 0.90
    thresh = 73.0

    def sim_stream(rng: np.random.RandomState, n_steps: int, host_name: str) -> pd.DataFrame:
        temp = np.zeros(n_steps)
        noise = rng.normal(0.0, 1.0, size=n_steps)
        temp[0] = 69.0
        for i in range(1, n_steps):
            temp[i] = 69.0 + phi * (temp[i - 1] - 69.0) + noise[i]
        score = temp[:-1] + rng.normal(0.2, 0.9, size=n_steps - 1)
        event = (temp[:-1] < thresh) & (temp[1:] >= thresh)
        eligible = temp[:-1] < thresh
        return pd.DataFrame({
            "host": host_name,
            "time": pd.date_range("2026-01-01", periods=n_steps - 1, freq="30min"),
            "score": score,
            "event": event,
            "eligible": eligible,
        })

    rng = np.random.RandomState(42)
    for delta in (0.10, 0.20):
        fnrs_11, fnrs_23, bur_11, bur_23 = [], [], [], []
        for t in range(30):
            cal_df = pd.concat([sim_stream(rng, 2500, f"c{h}") for h in range(4)], ignore_index=True)
            test_df = pd.concat([sim_stream(rng, 2500, f"t{h}") for h in range(4)], ignore_index=True)

            ep11, _ = compute_episode_critical_margins(cal_df, "score", thresh, k=1, m=1)
            ep23, _ = compute_episode_critical_margins(cal_df, "score", thresh, k=2, m=3)
            lam11 = crc_episode_margin(ep11["tau_e"].to_numpy(), delta=delta)
            lam23 = crc_episode_margin(ep23["tau_e"].to_numpy(), delta=delta)

            gaps_t11, gaps_t23 = [], []
            for _, grp in test_df.groupby("host", sort=False):
                raw = np.where(grp["eligible"], thresh - grp["score"].to_numpy(), np.inf)
                tsec = _to_epoch_seconds(grp["time"])
                gaps_t11.append(compute_hysteresis_gaps(raw, k=1, m=1, times_sec=tsec))
                gaps_t23.append(compute_hysteresis_gaps(raw, k=2, m=3, times_sec=tsec))
            m11 = evaluate_alert_metrics(test_df, np.concatenate(gaps_t11) <= lam11, n_boot=10)
            m23 = evaluate_alert_metrics(test_df, np.concatenate(gaps_t23) <= lam23, n_boot=10)
            fnrs_11.append(m11["episode_fnr"])
            fnrs_23.append(m23["episode_fnr"])
            bur_11.append(m11["alerts_per_host_day"])
            bur_23.append(m23["alerts_per_host_day"])

        assert float(np.nanmean(fnrs_11)) <= delta + 0.04
        assert float(np.nanmean(fnrs_23)) <= delta + 0.04
        # At fixed margin lam11, confirmed (2,3) strictly reduces or matches alert burden vs (1,1)
        assert float(np.nanmean([
            evaluate_alert_metrics(test_df, np.concatenate([
                compute_hysteresis_gaps(np.where(g["eligible"], thresh - g["score"].to_numpy(), np.inf), 2, 3, _to_epoch_seconds(g["time"]))
                for _, g in test_df.groupby("host", sort=False)
            ]) <= lam11, n_boot=5)["alerts_per_host_day"]
        ])) <= float(np.nanmean(bur_11)) + 1e-9


def test_causal_rolling_crc_no_future_leakage():
    cal_ep = pd.DataFrame({
        "episode_id": np.arange(12),
        "host": "h1",
        "start_time": pd.date_range("2026-01-01", periods=12, freq="12h"),
        "end_time": pd.date_range("2026-01-01 01:00", periods=12, freq="12h"),
        "tau_e": np.linspace(-1.0, 2.5, 12),
    })
    test_ep = pd.DataFrame({
        "episode_id": np.arange(100, 120),
        "host": "h1",
        "start_time": pd.date_range("2026-01-10", periods=20, freq="12h"),
        "end_time": pd.date_range("2026-01-10 01:00", periods=20, freq="12h"),
        "tau_e": np.linspace(0.0, 4.0, 20),
    })
    q_times = pd.date_range("2026-01-12", periods=10, freq="1D")
    all_ep_base = pd.concat([cal_ep, test_ep], ignore_index=True)
    res_base = causal_rolling_crc_margins(cal_ep, all_ep_base, q_times, delta=0.10, horizon_minutes=60, window_days=14.0)

    # Corrupt future episodes occurring AFTER mid-point query time q_times[4]
    cutoff = q_times[4] - pd.Timedelta(minutes=60)
    test_ep_mut = test_ep.copy()
    test_ep_mut.loc[test_ep_mut["end_time"] > cutoff, "tau_e"] = 999.0
    all_ep_mut = pd.concat([cal_ep, test_ep_mut], ignore_index=True)
    res_mut = causal_rolling_crc_margins(cal_ep, all_ep_mut, q_times, delta=0.10, horizon_minutes=60, window_days=14.0)

    assert np.allclose(res_base[:5], res_mut[:5], equal_nan=True)


def test_aurc_monotonic_and_bounded():
    budgets = np.array([0.5, 1.0, 2.0, 4.0])
    recalls = np.array([0.4, 0.7, 0.85, 0.95])
    aurc = compute_aurc(budgets, recalls, max_budget=3.0)
    assert 0.0 < aurc < 1.0
