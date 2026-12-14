# Pre-Registration: P6 — Load-Aware Hotspot Alert Classifier under Conformal Risk Control (C6)

- **Branch:** `feat/p6-load-aware-alerting` (isolated from `main`)
- **Date Pre-Registered:** 2026-12-08
- **Parent Evidence:** [`docs/prereg_c2_crc_alerting.md`](prereg_c2_crc_alerting.md), [`docs/c2_crc_alerting_evaluation.md`](c2_crc_alerting_evaluation.md) (`PARTIAL` verdict: calibration succeeded, monitoring forecast barely beat `Persistence + CRC`, `(2/3)` hysteresis failed `0/8`)
- **Motivation:** P3 (`docs/c2_crc_alerting_evaluation.md`) used temperature-only LightGBM monitoring upper bounds (`CQR_upper`) and attributed Cluster 1 misses to sudden CPU-load bursts. Because mean error (`MAE`) is insensitive to rare threshold crossings, this protocol directly tests whether a dedicated binary hotspot-crossing classifier with workload features reduces alert burden (`alerts/host/day`) under the exact same Conformal Risk Control (`CRC`) guarantee.
- **No-Test-Tuning Rule:** Classifiers train strictly on `train`, early-stop/select on `val_sel`, calibrate `lambda_hat` on `val_cal` episodes (`6 h` gaps), and evaluate **once** on chronological `TEST`. Melbourne-pipeline code paths, existing v2/v3 results, and C2 evaluation reports remain untouched.

---

## 1. Hypothesis H1

**H1:** An event-focused binary classifier trained to predict `T(t + h) >= W` using causal workload features (`F1`) produces a stronger alert score than both the temperature-only monitoring forecast's upper bound (`CRC-CQR 1/1`) and persistence (`Persistence + CRC`), reducing operational `alerts/host/day` at the same episode miss-rate target `delta`.

---

## 2. Units, Events, Episodes, Splits & Thresholds (Identical to P3)

- **Clusters & Horizons:** `D1` and `D2`, at `+1h` (`h = 6` steps, `60 min`) and `+6h` (`h = 36` steps, `360 min`) on the uniform 10-minute telemetry grid (`4` cluster-horizon settings).
- **Warning Thresholds (`configs/twin.yaml`, data-derived 90th percentiles, not vendor limits):**
  - `D1`: `W = 73.93 C`
  - `D2`: `W = 75.72 C`
- **Eligible Crossing Event & Episode Definition:** Evaluated at 30-minute replay stride (`stride_steps = 3`, `48` eligible steps per host-day) identical to P3 (`src/ttwin/alerting/crc.py`, `scripts/eval_c2_crc_alerting.py`):
  - Eligible iff `T_s(t) < W`, `T_s(t + h)` is observed, and all required causal predictors at time `<= t` are finite.
  - Step crossing event `E_s(t) = 1[T_s(t + h) >= W]`.
  - Consecutive crossing events on the same host `s` separated by `<= 6.0` hours (`360 min`) merge into one **hotspot episode** `e` (`group_crossing_episodes`).
  - **Minimum Episode Rule:** Any `(cluster, horizon)` cell with `< 30` test episodes is reported as **`inconclusive`**.
- **Strict Temporal Partitions (`models/twin/{d1,d2}_metadata.json`):**
  - `train`: `Time + h <= train_end` (ensuring both features at `t` and labels at `t + h` stay inside `train`).
  - `val_sel`: `val_sel_start <= Time` and `Time + h <= val_sel_end`.
  - `val_cal` (30-min stride): identical `val_cal_start..val_cal_end` window to P3.
  - `TEST` (30-min stride): aligned to `data/twin_cache/{d1,d2}_forecasts.parquet` (`test_start..test_end`) on eligible rows where P3 detectors and `F0`/`F1`/`F2` features are simultaneously valid.

---

## 3. Feature Ladder (Strictly Causal at `<= t`)

Every feature at timestamp `t` uses only uniform 10-minute grid observations at timestamp `tau <= t` (`fill_missing_timestamps`), asserted invariant to future perturbations (`tau > t`):
1. **`F0` (Temperature Only):** `CPU_Temperature`, `CPU1_Temperature`, `CPU2_Temperature`, causal temperature slopes over `30 min` (`(T(t) - T(t-3))/0.5`) and `1 h` (`(T(t) - T(t-6))/1.0`), causal rolling max (`1 h` / `6` steps, `6 h` / `36` steps), and cyclic calendar features (`hour_sin`, `hour_cos`, `dow_sin`, `dow_cos`).
2. **`F1` (`F0` + Workload):** `F0` plus `CPU_Load`, causal `CPU_Load` slopes (`30 min`, `1 h`), causal `CPU_Load` rolling max (`1 h`, `6 h`), `ram_used_pct` (`100 * Ram_Used / Ram`), `CPU_cores_used`, `No_Of_Running_vms`, `Network_RX`, and `Network_TX`.
3. **`F2` (`F1` + Power / Chassis Sensors):** `F1` plus `Power` (plus mean fan speed `Fan_speed_mean` and `Inlet_Temperature` on `D1`; `D2` has no fans or inlet sensors).

---

## 4. Classifiers, Score-to-Gap Mapping & Baselines

- **Trained Classifiers (Binary `T(t+h) >= W` on Eligible `train` Rows):**
  - `LGBM-F0`, `LGBM-F1`, `LGBM-F2`: LightGBM binary log-loss classifiers early-stopped on `val_sel` (`seed = 42`).
  - `LogReg-F1`: Standardized L2 logistic regression fit on `F1` to test whether a linear model matches tree ensembles.
- **Monotone Gap Form & CRC Calibration (`B = 1`, No Hysteresis):**
  - Map predicted probability `p_s(t) in [0, 1]` to gap `r_s(t) = 1.0 - p_s(t)` (reusing `compute_episode_critical_margins(..., score_col=prob, threshold=1.0, k=1, m=1)`), raising an alert iff `r_s(t) <= lambda` (i.e., `p_s(t) >= 1 - lambda`).
  - Calibrate static `lambda_hat(delta)` on `val_cal` episodes (`crc_episode_margin`) and causal `14 d` rolling `lambda_hat(t; delta)` (`causal_rolling_crc_margins`, falling back to static `val_cal` when trailing episodes `< ceil(1/delta)`).
- **Baselines (Unchanged from P3):** `CRC-CQR (1/1)`, `Rolling-CRC-CQR (1/1)`, `Persistence + CRC`, and `EWMA Trend + CRC`.

---

## 5. Metrics, Pareto Frontier & Frozen Success / Kill Criteria

- **Target Risk Grid:** `delta in {0.05, 0.10, 0.20}` with 95% host-cluster bootstrap CIs (`B = 2,000`, `seed = 42`).
- **Operational Metrics:** `episode_fnr`, `alerts_per_host_day`, `step_precision`, `lead_time_min`, weekly `episode_fnr` drift (`delta = 0.10`), and Pareto `AURC` across `delta in {0.02, 0.05, 0.08, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50}` under P3 budget caps (`D1 = 3.0`, `D2 = 5.0` alerts/host/day).
- **Descriptive Ranking Diagnostics:** Eligible `TEST` row-level `AUROC` and `AUPRC` (`F0`, `F1`, `F2`, `LogReg-F1`, `Persistence`), plus feature importance and TreeSHAP summary for `LGBM-F1` on `D1`.
- **Frozen Decision Criteria:**
  - **`S1` (Calibration):** `TEST` `episode_fnr <= delta + 0.05` in **`>= 9/12`** `(cluster, horizon, delta)` cells for static `LGBM-F1-CRC` **OR** **`>= 10/12`** cells for causal `Rolling-LGBM-F1-CRC`.
  - **`S2'` (Operational Dominance):** `LGBM-F1-CRC` beats **both** `CRC-CQR (1/1)` and `Persistence + CRC` on operational `AURC` in **`>= 3/4`** `(cluster, horizon)` settings **AND** reduces `alerts/host/day` by **`>= 20%`** vs `Persistence + CRC` at matched `delta in {0.10, 0.20}` in **`>= 2/4`** settings.
  - **`S3'` (Load Features Matter):** `LGBM-F1-CRC` beats `LGBM-F0-CRC` on operational `AURC` in **`>= 3/4`** `(cluster, horizon)` settings.
  - **`K1` (Kill — Calibration Collapse):** `episode_fnr > delta + 0.05` in **`>= 6/12`** cells for **both** static and rolling `LGBM-F1-CRC`.
  - **`K2` (Kill — No Alert-Score Advantage):** `LGBM-F1-CRC` fails to beat `Persistence + CRC` on `AURC` in **`>= 3/4`** settings.
- **Verdict Mapping:**
  - **`PASS`:** `S1`, `S2'`, and `S3'` all met and neither `K1` nor `K2` triggered.
  - **`KILL`:** `K1` or `K2` triggered.
  - **`PARTIAL`:** Neither `PASS` nor `KILL`.
