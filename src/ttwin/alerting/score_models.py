"""Causal load-aware hotspot alert score models for P6 (C6).

Constructs strictly causal (<= t) temperature, workload, and chassis/power
feature tiers (F0, F1, F2) on uniform 10-minute grids, trains binary
hotspot-crossing classifiers (LightGBM and Logistic Regression), and maps
predicted probabilities to monotone CRC gap scores (`gap = 1 - p`).
"""

from __future__ import annotations

from typing import List

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from ttwin.clean import fill_missing_timestamps
from ttwin.features import add_calendar_features, compute_effective_cpu_temp

_F0_COLS: List[str] = [
    "CPU_Temperature",
    "CPU1_Temperature",
    "CPU2_Temperature",
    "temp_slope_30m",
    "temp_slope_1h",
    "temp_rmax_1h",
    "temp_rmax_6h",
    "hour_sin",
    "hour_cos",
    "dow_sin",
    "dow_cos",
]

_F1_EXTRA_COLS: List[str] = [
    "CPU_Load",
    "load_slope_30m",
    "load_slope_1h",
    "load_rmax_1h",
    "load_rmax_6h",
    "ram_used_pct",
    "CPU_cores_used",
    "No_Of_Running_vms",
    "Network_RX",
    "Network_TX",
]

_F2_EXTRA_D1: List[str] = ["Power", "Fan_speed_mean", "Inlet_Temperature"]
_F2_EXTRA_D2: List[str] = ["Power"]


def get_c6_feature_cols(tier: str, cluster: str = "d1") -> List[str]:
    """Return ordered causal feature list for tier in {'F0', 'F1', 'F2'}."""
    if tier == "F0":
        return list(_F0_COLS)
    if tier == "F1":
        return list(_F0_COLS) + list(_F1_EXTRA_COLS)
    if tier == "F2":
        extra = _F2_EXTRA_D1 if cluster == "d1" else _F2_EXTRA_D2
        return list(_F0_COLS) + list(_F1_EXTRA_COLS) + list(extra)
    raise ValueError(f"Unknown C6 feature tier '{tier}' (expected F0, F1, F2)")


def _build_single_host_c6_features(host_df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly causal features at time <= t on a uniform 10-min grid."""
    g = fill_missing_timestamps(host_df, host_col="Series", time_col="Time", freq="10min")
    g = g.sort_values("Time", kind="mergesort").reset_index(drop=True)
    g = compute_effective_cpu_temp(g)
    g = add_calendar_features(g, "Time")

    # Temperature slopes (degC / h) and trailing maxima (causal)
    temp = g["CPU_Temperature"].astype(np.float64)
    g["temp_slope_30m"] = (temp - temp.shift(3)) / 0.5
    g["temp_slope_1h"] = (temp - temp.shift(6)) / 1.0
    g["temp_rmax_1h"] = temp.rolling(6, min_periods=1).max()
    g["temp_rmax_6h"] = temp.rolling(36, min_periods=1).max()

    # Workload slopes (%/h) and trailing maxima (causal)
    load = (
        g["CPU_Load"].astype(np.float64)
        if "CPU_Load" in g.columns
        else pd.Series(np.nan, index=g.index, dtype=np.float64)
    )
    g["CPU_Load"] = load
    g["load_slope_30m"] = (load - load.shift(3)) / 0.5
    g["load_slope_1h"] = (load - load.shift(6)) / 1.0
    g["load_rmax_1h"] = load.rolling(6, min_periods=1).max()
    g["load_rmax_6h"] = load.rolling(36, min_periods=1).max()

    # Memory percentage
    if "Ram" in g.columns and "Ram_Used" in g.columns:
        ram = g["Ram"].to_numpy(dtype=np.float64)
        ram_used = g["Ram_Used"].to_numpy(dtype=np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            g["ram_used_pct"] = np.where(ram > 0, 100.0 * ram_used / ram, np.nan)
    else:
        g["ram_used_pct"] = np.nan

    for col in ("CPU1_Temperature", "CPU2_Temperature", "CPU_cores_used", "No_Of_Running_vms", "Network_RX", "Network_TX", "Power", "Inlet_Temperature"):
        if col not in g.columns:
            g[col] = np.nan

    fan_cols = [c for c in ("Fan_speed1", "Fan_speed2", "Fan_speed3", "Fan_speed4") if c in g.columns]
    if fan_cols:
        g["Fan_speed_mean"] = g[fan_cols].mean(axis=1, skipna=True)
    else:
        g["Fan_speed_mean"] = np.nan

    return g


def build_c6_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build uniform-grid causal C6 features per host without cross-host mixing."""
    if len(df) == 0:
        return df.copy()
    parts = [_build_single_host_c6_features(grp) for _, grp in df.groupby("Series", sort=False)]
    return pd.concat(parts, ignore_index=True)


def train_lgbm_hotspot_classifier(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    seed: int = 42,
    num_boost_round: int = 400,
) -> lgb.Booster:
    """Train LightGBM binary crossing classifier with val_sel early stopping."""
    params = {
        "objective": "binary",
        "metric": "binary_logloss",
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_child_samples": 50,
        "subsample": 0.8,
        "colsample_bytree": 0.8,
        "seed": seed,
        "verbosity": -1,
    }
    dtrain = lgb.Dataset(X_train, label=y_train)
    dval = lgb.Dataset(X_val, label=y_val, reference=dtrain)
    return lgb.train(
        params,
        dtrain,
        num_boost_round=num_boost_round,
        valid_sets=[dval],
        callbacks=[lgb.early_stopping(30, verbose=False), lgb.log_evaluation(period=0)],
    )


def train_logreg_hotspot_classifier(
    X_train: np.ndarray,
    y_train: np.ndarray,
    seed: int = 42,
) -> Pipeline:
    """Train standardized L2 logistic regression baseline classifier."""
    pipe = make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(C=1.0, max_iter=1000, random_state=seed),
    )
    pipe.fit(X_train, y_train)
    return pipe


def prob_to_gap(probs: np.ndarray) -> np.ndarray:
    """Map crossing probabilities in [0, 1] to monotone CRC gaps `1 - p`."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    return 1.0 - p
