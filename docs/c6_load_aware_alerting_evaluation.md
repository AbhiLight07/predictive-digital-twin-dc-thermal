# P6 Evaluation: Load-Aware Hotspot Alert Classifiers under Conformal Risk Control (C6)

- **Branch:** `feat/p6-load-aware-alerting` (`v3.2-c6`)
- **Date:** 2026-12-08
- **Pre-registration:** [`docs/prereg_c6_load_aware_alerting.md`](prereg_c6_load_aware_alerting.md) (committed prior to evaluation at `5e6a377`)
- **Outputs:** [`experiments/c6_load_aware_alerting_20261208/`](../experiments/c6_load_aware_alerting_20261208/) (`metrics.csv`, `pareto.csv`, `aurc_summary.csv`, `ranking_metrics.csv`, `weekly_drift.csv`, `feature_importance_f1_d1.csv`, `shap_summary_f1_d1.csv`, `pareto_c6.png`, `summary.json`)
- **Runtime:** `355.3 s` | **Thresholds (`configs/twin.yaml`):** `D1 W = 73.93 C`, `D2 W = 75.72 C` (data-derived 90th percentiles, not vendor limits)
- **TEST Episodes (`gap = 6 h`):** `D1 +1h: 191` (`758 / 181,315` rows = `0.42%`), `D1 +6h: 205` (`1,328 / 180,561`), `D2 +1h: 277` (`1,098 / 61,075`), `D2 +6h: 295` (`1,790 / 60,560`).

---

## 1. Verdict Summary (`KILL` — Triggered by `K2`)

| Criterion | Specification | Outcome | Observed Evidence |
|---|---|---|---|
| **`S1` (Calibration)** | `episode_fnr <= delta + 0.05` in `>= 9/12` static OR `>= 10/12` rolling `LGBM-F1-CRC` cells | **MET** | Rolling `LGBM-F1-CRC`: **`11/12`** cells; static `LGBM-F1-CRC`: `8/12` cells |
| **`S2'` (Operational dominance)** | `LGBM-F1-CRC` beats both `CRC-CQR (1/1)` and `Persistence + CRC` on AURC in `>= 3/4` settings AND cuts alerts `>= 20%` vs `Persistence + CRC` at `delta in {0.10, 0.20}` in `>= 2/4` | **NOT MET** | Beats both in **`1/4`** settings (`D1 +1h` only); `>= 20%` burden cut in **`1/4`** (`D1 +1h` at `delta = 0.20`: `53.07%`) |
| **`S3'` (Load features help)** | `LGBM-F1-CRC` beats `LGBM-F0-CRC` (temperature-only) on AURC in `>= 3/4` settings | **NOT MET** | Beats `F0` in only **`2/4`** settings (`D1 +1h` by `0.0031`, `D2 +6h` by `0.0138`) |
| **`K1` (Calibration collapse)** | `episode_fnr > delta + 0.05` in `>= 6/12` for both static & rolling | **NOT TRIGGERED** | Rolling `LGBM-F1-CRC` misses only `1/12` |
| **`K2` (No AURC advantage)** | `LGBM-F1-CRC` fails to beat `Persistence + CRC` on AURC in `>= 3/4` settings | **TRIGGERED** | Fails in **`3/4`** settings (`D1 +6h`, `D2 +1h`, `D2 +6h`; wins `1/4`) |
| **Overall Verdict** | **`PASS` / `PARTIAL` / `KILL`** | **`KILL`** | Calibration holds under CRC, but adding workload features (`F1`/`F2`) does not yield consistent operational gain over `Persistence + CRC` |

---

## 2. Operational `AURC` & Ranking Summary (`F0 / F1 / F2` vs P3 Baselines)

Budget caps identical to P3 (`D1 = 3.0`, `D2 = 5.0` alerts/host/day).

| Setting | Cap | `LGBM-F0-CRC` | `LGBM-F1-CRC` | `LGBM-F2-CRC` | `LogReg-F1-CRC` | `CRC-CQR (1/1)` | `Persistence + CRC` | `EWMA Trend + CRC` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `D1 +1h` | `3.0` | `0.6270` | **`0.6301`** | `0.6274` | `0.5785` | `0.6041` | `0.5567` | `0.5517` |
| `D1 +6h` | `3.0` | **`0.5071`** | `0.4209` | `0.4543` | `0.4668` | `0.4523` | `0.4525` | `0.3113` |
| `D2 +1h` | `5.0` | `0.7431` | `0.7430` | `0.7354` | `0.7184` | **`0.7473`** | `0.7445` | `0.5652` |
| `D2 +6h` | `5.0` | `0.6353` | `0.6491` | `0.6486` | `0.4867` | **`0.6805`** | `0.6767` | `0.3126` |

Eligible `TEST` row ranking diagnostics (`AUROC` / `AUPRC`):
- **`D1 +1h` (`0.42%` positive):** `LGBM-F0` `0.9675 / 0.2288`, `LGBM-F1` `0.9637 / 0.1685`, `LGBM-F2` `0.9633 / 0.1507`, `LogReg-F1` `0.9607 / 0.1235`, `Persistence` `0.9317 / 0.1042`.
- **`D1 +6h` (`0.74%` positive):** `LGBM-F0` `0.9257 / 0.1423`, `LGBM-F1` `0.9181 / 0.0895`, `LGBM-F2` `0.9208 / 0.1195`, `LogReg-F1` `0.9235 / 0.1061`, `Persistence` `0.8958 / 0.0969`.
- **`D2 +1h` (`1.80%` positive):** `LGBM-F0` `0.9699 / 0.3911`, `LGBM-F1` `0.9708 / 0.3950`, `LGBM-F2` `0.9711 / 0.3772`, `LogReg-F1` `0.9687 / 0.3573`, `Persistence` `0.9584 / 0.2898`.
- **`D2 +6h` (`2.96%` positive):** `LGBM-F0` `0.9398 / 0.3021`, `LGBM-F1` `0.9457 / 0.3095`, `LGBM-F2` `0.9454 / 0.3111`, `LogReg-F1` `0.9206 / 0.1820`, `Persistence` `0.9363 / 0.2897`.

![P6 Pareto curves comparing load-aware classifiers against P3 baselines](../experiments/c6_load_aware_alerting_20261208/pareto_c6.png)

---

## 3. Primary `delta = 0.10` Comparison & Operator Translation

| Setting | `LGBM-F1-CRC` Ep. FNR / Alerts/h/d | `LGBM-F0-CRC` Alerts/h/d | `CRC-CQR (1/1)` Alerts/h/d | `Persistence + CRC` Alerts/h/d | `Rolling-LGBM-F1-CRC` Ep. FNR / Alerts/h/d |
|---|---|---|---|---|---|
| **`D1 +1h`** | `0.089` / **`7.72`** (`2.4%` prec) | `6.97` (`0.094` FNR) | `9.29` (`0.063` FNR) | `9.07` (`0.094` FNR) | `0.105` / `8.36` |
| **`D1 +6h`** | `0.200` / `6.21` (`4.4%` prec) | `3.24` (`0.288` FNR) | `7.90` (`0.161` FNR) | `5.72` (`0.215` FNR) | `0.107` / `10.67` |
| **`D2 +1h`** | `0.040` / `6.10` (`13.4%` prec) | `6.19` (`0.047` FNR) | `6.14` (`0.029` FNR) | `5.87` (`0.061` FNR) | `0.076` / **`4.50`** |
| **`D2 +6h`** | `0.024` / `8.74` (`15.1%` prec) | `8.04` (`0.058` FNR) | `6.55` (`0.061` FNR) | `9.60` (`0.024` FNR) | `0.068` / `6.29` |

**Operator translation:** At `delta = 0.10` (`~10%` episode miss budget) on `D1 +1h`, expect **`7.72` alerts/host/day** (`95%` CI `[5.71, 9.82]`) using `LGBM-F1-CRC` instead of **`9.29`** (`CRC-CQR 1/1`) or **`9.07`** (`Persistence + CRC`) — a **`14.9%`** reduction (`-16.9%` vs `CRC-CQR`). At the tighter `delta = 0.20` budget (`3.0`-alert zone), `LGBM-F1-CRC` cuts `D1 +1h` alerts by **`53.1%`** (`1.92` vs `4.09`), whereas `LGBM-F1-CRC` fails to improve on `Persistence + CRC` at `+6h` (`D1`) or on `D2`.

---

## 4. Feature Importance & TreeSHAP (`LGBM-F1` on `D1`)

Top drivers ranked by mean `|SHAP|` (2,000-row `TEST` sample) and split `gain` (`experiments/c6_load_aware_alerting_20261208/shap_summary_f1_d1.csv`):
- **`D1 +1h`:** `temp_rmax_6h` (`0.8836`), `hour_cos` (`0.3516`), `temp_rmax_1h` (`0.2486`), `ram_used_pct` (`0.2128`), `hour_sin` (`0.1275`), `No_Of_Running_vms` (`0.1171`), `CPU1_Temperature` (`0.1052`), `CPU_cores_used` (`0.0950`); transient `CPU_Load` slopes rank lowest (`load_slope_1h = 0.0107`, `load_slope_30m = 0.0168`).
- **`D1 +6h`:** `temp_rmax_6h` (`0.6871`), `hour_cos` (`0.2111`), `ram_used_pct` (`0.1606`), `CPU1_Temperature` (`0.0791`), `temp_rmax_1h` (`0.0701`), `No_Of_Running_vms` (`0.0591`).
- Adding 10 workload features (`F1`) over `F0` slightly degrades `D1` out-of-sample AUPRC (`0.2288 -> 0.1685` at `+1h`, `0.1423 -> 0.0895` at `+6h`), indicating that 10-minute workload variables add split variance across non-stationary spring/summer runs rather than reliable causal lead indicators over trailing temperature maxima.

---

## 5. Limitations

1. **Low event base rate (`0.42%–2.96%`):** Rare threshold crossings exacerbate train-to-test probability calibration shift (explaining why rolling `14 d` CRC improves `S1` from `8/12` static to `11/12` rolling).
2. **Two clusters only (`D1`, `D2`):** Both lack ambient HVAC weather and rack placement covariates.
3. **Empirical thresholds:** `73.93 C` (`D1`) and `75.72 C` (`D2`) are data-derived 90th percentiles, not vendor thermal limits.
