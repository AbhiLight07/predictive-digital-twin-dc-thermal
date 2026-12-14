"""Unit and synthetic validity tests for ttwin.onboarding.shrinkage (C1)."""

import numpy as np
import pandas as pd
import pytest

from ttwin.onboarding.shrinkage import (
    SourcePrior,
    apply_eb_onboarding,
    classify_thermal_fingerprint,
    estimate_source_prior,
    fit_eb_onboarding,
)


def test_source_prior_and_shrinkage_bounds():
    rng = np.random.RandomState(42)
    rows = []
    # 20 hosts, true host biases ~ N(0, 2^2), within-host AR(1) phi=0.7
    for h in range(20):
        bias = rng.normal(0.0, 2.0)
        e = np.zeros(120)
        for t in range(1, 120):
            e[t] = 0.7 * e[t - 1] + rng.normal(0.0, 1.5)
        y = 50.0 + bias + e
        pred = np.full(120, 50.0)
        conf = np.abs(y - pred) - 2.0
        for t in range(120):
            rows.append({"host": f"h{h}", "time": pd.Timestamp("2026-01-01") + pd.Timedelta(minutes=10 * t), "resid": y[t] - pred[t], "conf_score": conf[t]})

    prior = estimate_source_prior(pd.DataFrame(rows), alpha=0.10)
    assert prior.tau2 > 1.5
    assert prior.sigma2 > 1.0
    assert 0.3 < prior.rho < 0.9

    # m_eff < m when rho > 0, and w in [0, 1]
    fit = fit_eb_onboarding(np.full(18, 55.0), np.full(18, 50.0), np.full(18, 46.0), np.full(18, 54.0), prior, mode="eb_adaptive")
    assert 0.0 <= fit["w_shrink"] <= 1.0
    assert fit["m_eff"] < 18.0


def test_eb_protects_within_cluster_and_adapts_under_large_shift():
    rng = np.random.RandomState(7)
    prior = SourcePrior(tau2=3.0, sigma2=12.0, rho=0.80, q_src=1.0, alpha=0.10, n0_eff=12.0)

    # 1. Within-cluster small bias (0.8 C) with 3h burn-in (18 samples) under noisy AR(1)
    within_raw_errs, within_eb_errs = [], []
    for _ in range(100):
        bias = rng.normal(0.0, 1.5)
        err = np.zeros(300)
        for t in range(1, 300):
            err[t] = 0.80 * err[t - 1] + rng.normal(0.0, 2.1)
        y = 55.0 + bias + err
        pred = np.full(300, 55.0)
        lo, hi = pred - 5.0, pred + 5.0

        f_raw = fit_eb_onboarding(y[:18], pred[:18], lo[:18], hi[:18], prior, mode="raw_offset")
        f_eb = fit_eb_onboarding(y[:18], pred[:18], lo[:18], hi[:18], prior, mode="eb_adaptive")
        p_raw, _, _ = apply_eb_onboarding(pred[100:], lo[100:], hi[100:], f_raw)
        p_eb, _, _ = apply_eb_onboarding(pred[100:], lo[100:], hi[100:], f_eb)
        within_raw_errs.append(float(np.mean(np.abs(y[100:] - p_raw))))
        within_eb_errs.append(float(np.mean(np.abs(y[100:] - p_eb))))

    assert np.mean(within_eb_errs) < np.mean(within_raw_errs)

    # 2. Cross-cluster large systematic shift (+8.5 C) with 6h burn-in (36 samples) -> adapts quickly & covers ~90%
    covs = []
    shift_maes, zero_maes = [], []
    for _ in range(80):
        noise = rng.normal(0.0, 3.0, size=300)
        y = 63.5 + noise
        pred = np.full(300, 55.0)
        lo, hi = pred - 4.0, pred + 4.0
        f_eb = fit_eb_onboarding(y[:36], pred[:36], lo[:36], hi[:36], prior, mode="eb_adaptive")
        assert f_eb["w_shrink"] > 0.70
        p_eb, lo_eb, hi_eb = apply_eb_onboarding(pred[100:], lo[100:], hi[100:], f_eb)
        shift_maes.append(float(np.mean(np.abs(y[100:] - p_eb))))
        zero_maes.append(float(np.mean(np.abs(y[100:] - pred[100:]))))
        covs.append(float(np.mean((y[100:] >= lo_eb) & (y[100:] <= hi_eb))))

    assert np.mean(shift_maes) < 0.5 * np.mean(zero_maes)
    assert 0.85 <= np.mean(covs) <= 0.96


def test_thermal_fingerprint_classification():
    assert classify_thermal_fingerprint(5.2, 2.0) == "hot_outlier"
    assert classify_thermal_fingerprint(2.5, 2.0) == "warm"
    assert classify_thermal_fingerprint(0.4, 2.0) == "normal"
    assert classify_thermal_fingerprint(-5.0, 2.0) == "cool_outlier"
