"""Empirical-Bayes host residual shrinkage and local CQR recalibration (C1).

Solves cross-hardware cold-start calibration without degrading within-cluster
zero-shot performance:
  - Estimates between-host variance (tau2), within-host variance (sigma2),
    lag-1 residual autocorrelation (rho), and split-conformal quantile (q_src)
    strictly on source validation data.
  - Adapts on 1-168 h of target telemetry using James-Stein shift-aware variance
    tau2_loc = max(tau2_src, r_bar^2 - sigma2 / m_eff) and blended CQR quantile.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd

from ttwin.uncertainty import compute_conformal_quantile


@dataclass(frozen=True)
class SourcePrior:
    """Source-cluster hierarchical statistics estimated on source val_cal."""

    tau2: float
    sigma2: float
    rho: float
    q_src: float
    alpha: float = 0.10
    n0_eff: float = 12.0

    def to_dict(self) -> Dict[str, float]:
        return asdict(self)


def estimate_source_prior(
    df_val_cal: pd.DataFrame,
    host_col: str = "host",
    resid_col: str = "resid",
    conf_score_col: str = "conf_score",
    time_col: str = "time",
    alpha: float = 0.10,
    n0_eff: float = 12.0,
) -> SourcePrior:
    """Estimate hierarchical residual variances, autocorrelation, and conformal score quantile."""
    df = df_val_cal.dropna(subset=[resid_col, conf_score_col]).copy()
    if len(df) == 0:
        raise ValueError("df_val_cal has no valid rows")

    if time_col in df.columns:
        df = df.sort_values([host_col, time_col], kind="mergesort")

    # Within-host vs between-host decomposition (method-of-moments / ANOVA)
    host_stats = df.groupby(host_col)[resid_col].agg(["count", "mean", "var"]).dropna()
    # Keep hosts with >= 2 samples for within-host variance
    host_multi = host_stats[host_stats["count"] >= 2]
    if len(host_multi) == 0:
        sigma2 = float(max(0.25, df[resid_col].var(ddof=1)))
        tau2 = float(max(0.25, sigma2 * 0.5))
    else:
        num_within = float(((host_multi["count"] - 1) * host_multi["var"]).sum())
        den_within = float((host_multi["count"] - 1).sum())
        sigma2 = max(0.25, num_within / max(1.0, den_within))

        # Standard random-effects ANOVA for tau2
        n_hosts = len(host_stats)
        means = host_stats["mean"].to_numpy(dtype=np.float64)
        counts = host_stats["count"].to_numpy(dtype=np.float64)
        if n_hosts >= 2:
            grand_mean = float(np.sum(counts * means) / np.sum(counts))
            ssb = float(np.sum(counts * (means - grand_mean) ** 2))
            msb = ssb / (n_hosts - 1.0)
            sum_n = float(np.sum(counts))
            n0 = (sum_n - float(np.sum(counts**2)) / sum_n) / (n_hosts - 1.0)
            tau2 = max(0.25, (msb - sigma2) / max(1.0, n0))
        else:
            tau2 = max(0.25, sigma2 * 0.5)

    # Median lag-1 autocorrelation across hosts
    rhos = []
    for _, grp in df.groupby(host_col, sort=False):
        r = grp[resid_col].to_numpy(dtype=np.float64)
        if len(r) >= 6 and np.std(r[:-1]) > 1e-8 and np.std(r[1:]) > 1e-8:
            c = float(np.corrcoef(r[:-1], r[1:])[0, 1])
            if np.isfinite(c):
                rhos.append(c)
    med_rho = float(np.clip(np.median(rhos) if rhos else 0.70, 0.0, 0.98))

    # Source split-conformal quantile
    scores = df[conf_score_col].to_numpy(dtype=np.float64)
    q_src = float(compute_conformal_quantile(scores, alpha))
    if not np.isfinite(q_src):
        q_src = float(np.quantile(scores, 1.0 - alpha))

    return SourcePrior(
        tau2=float(tau2),
        sigma2=float(sigma2),
        rho=float(med_rho),
        q_src=float(q_src),
        alpha=float(alpha),
        n0_eff=float(n0_eff),
    )


def classify_thermal_fingerprint(beta_hat: float, tau_src: float) -> str:
    """Classify learned host thermal offset (degC) into maintenance health buckets."""
    warn_band = max(1.5, float(tau_src))
    crit_band = max(3.0, 2.0 * float(tau_src))
    if beta_hat >= crit_band:
        return "hot_outlier"
    if beta_hat >= warn_band:
        return "warm"
    if beta_hat <= -crit_band:
        return "cool_outlier"
    return "normal"


def fit_eb_onboarding(
    burnin_y: np.ndarray,
    burnin_pred: np.ndarray,
    burnin_lo: np.ndarray,
    burnin_hi: np.ndarray,
    prior: SourcePrior,
    mode: str = "eb_adaptive",
) -> dict:
    """Fit host offset and local conformal calibration on target burn-in observations.

    Modes: zero_shot, raw_offset, eb_fixed, eb_adaptive, local_mean.
    """
    valid_modes = {"zero_shot", "raw_offset", "eb_fixed", "eb_adaptive", "local_mean"}
    if mode not in valid_modes:
        raise ValueError(f"Unknown onboarding mode '{mode}' (expected one of {sorted(valid_modes)})")

    y = np.asarray(burnin_y, dtype=np.float64)
    p = np.asarray(burnin_pred, dtype=np.float64)
    lo = np.asarray(burnin_lo, dtype=np.float64)
    hi = np.asarray(burnin_hi, dtype=np.float64)
    ok = np.isfinite(y) & np.isfinite(p) & np.isfinite(lo) & np.isfinite(hi)
    y, p, lo, hi = y[ok], p[ok], lo[ok], hi[ok]
    m = len(y)

    if mode == "zero_shot" or m == 0:
        return {
            "mode": mode,
            "m": m,
            "m_eff": 0.0,
            "raw_mean_resid": 0.0,
            "beta_hat": 0.0,
            "w_shrink": 0.0,
            "q_hat": float(prior.q_src),
            "gamma_conf": 0.0,
            "local_mean": float(np.mean(y)) if m > 0 else np.nan,
            "fingerprint_zscore": 0.0,
            "health_status": "normal",
        }

    if mode == "local_mean":
        return {
            "mode": mode,
            "m": m,
            "m_eff": float(m),
            "raw_mean_resid": 0.0,
            "beta_hat": 0.0,
            "w_shrink": 1.0,
            "q_hat": float(prior.q_src),
            "gamma_conf": 0.0,
            "local_mean": float(np.mean(y)),
            "fingerprint_zscore": 0.0,
            "health_status": "normal",
        }

    resids = y - p
    r_bar = float(np.mean(resids))
    # Autocorrelation-adjusted effective sample size
    ac_factor = (1.0 - prior.rho) / max(1e-6, 1.0 + prior.rho)
    m_eff = max(1.0, float(m) * ac_factor)
    se2 = prior.sigma2 / m_eff

    if mode == "raw_offset":
        w = 1.0
        beta_hat = r_bar
        q_hat = float(prior.q_src)
        gamma = 0.0
    elif mode == "eb_fixed":
        w = prior.tau2 / (prior.tau2 + se2)
        beta_hat = w * r_bar
        q_hat = float(prior.q_src)
        gamma = 0.0
    else:  # eb_adaptive: James-Stein shift-aware prior + blended local CQR
        tau2_loc = max(prior.tau2, (r_bar**2) - se2)
        w = tau2_loc / (tau2_loc + se2)
        beta_hat = w * r_bar

        # Local CQR recalibration on shifted bounds
        c_scores = np.maximum((lo + beta_hat) - y, y - (hi + beta_hat))
        gamma = m_eff / (m_eff + prior.n0_eff)
        q_loc = float(compute_conformal_quantile(c_scores, prior.alpha)) if m >= 10 else np.nan
        if m < 10 or not np.isfinite(q_loc):
            # Conservative uncertainty buffer under ultra-small sample size
            q_loc = prior.q_src + math.sqrt(w * se2)
        q_hat = (1.0 - gamma) * prior.q_src + gamma * q_loc

    tau_src = math.sqrt(max(1e-8, prior.tau2))
    return {
        "mode": mode,
        "m": m,
        "m_eff": round(float(m_eff), 4),
        "raw_mean_resid": round(r_bar, 4),
        "beta_hat": float(beta_hat),
        "w_shrink": round(float(w), 4),
        "q_hat": float(q_hat),
        "gamma_conf": round(float(gamma), 4),
        "local_mean": float(np.mean(y)),
        "fingerprint_zscore": round(float(beta_hat / tau_src), 3),
        "health_status": classify_thermal_fingerprint(beta_hat, tau_src),
    }


def apply_eb_onboarding(
    pred: np.ndarray,
    lo: np.ndarray,
    hi: np.ndarray,
    fit_res: dict,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply fitted onboarding offset and conformal correction to target forecasts."""
    p = np.asarray(pred, dtype=np.float64)
    l = np.asarray(lo, dtype=np.float64)
    h = np.asarray(hi, dtype=np.float64)

    if fit_res["mode"] == "local_mean":
        val = float(fit_res["local_mean"])
        adj_p = np.full_like(p, val)
        return adj_p, adj_p.copy(), adj_p.copy()

    beta = float(fit_res["beta_hat"])
    q = float(fit_res["q_hat"])
    adj_p = p + beta
    adj_lo = np.minimum(l + beta - q, h + beta + q)
    adj_hi = np.maximum(l + beta - q, h + beta + q)
    return adj_p, adj_lo, adj_hi
