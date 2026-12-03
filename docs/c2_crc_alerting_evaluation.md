# P3 Evaluation: Conformal Risk-Controlled Server Hotspot Alerting (C2)

Evaluates the frozen pre-registration protocol ([prereg_c2_crc_alerting.md](file:///d:/mainel5/docs/prereg_c2_crc_alerting.md), `63451c2`) using saved models (`models/twin/`) and forecast caches (`data/twin_cache/`) with zero retraining and zero test-set tuning.

- **Calibration Split (`val_cal` episodes, 6 h gap):** `D1 +1h: 57`, `D1 +6h: 67`, `D2 +1h: 60`, `D2 +6h: 57`.
- **Chronological `TEST` Totals:** `D1 +1h: 181,315` rows / `758` events / `191` episodes; `D1 +6h: 180,561` / `1,328` / `205`; `D2 +1h: 61,075` / `1,098` / `277`; `D2 +6h: 60,560` / `1,790` / `295`.
- **Thresholds (`configs/twin.yaml`, data-derived 90th percentiles):** `D1 W = 73.93 C`, `D2 W = 75.72 C` (not ASHRAE/vendor limits).

---

## 1. Verdict Summary Against Pre-Registered Criteria

| Criterion | Outcome | Exact Measurement |
|---|---|---|
| **`S1` (Risk calibration)** | **MET** | `Rolling-CRC-CQR (1/1)` hits `episode_fnr <= delta + 0.05` in **`11/12`** cells (`12/12` for `(2/3)` rolling); static `CRC-CQR (1/1)` hits **`9/12`** cells. |
| **`S2` (Operational dominance)** | **NOT MET (`PARTIAL`)** | `CRC-CQR (1/1)` beats both `Persistence + CRC` and `EWMA Trend + CRC` on operational `AURC` in **`3/4`** settings (`D1 +1h`, `D2 +1h`, `D2 +6h`; `D1 +6h` ties at `0.4523` vs `0.4525`), but clears `>=20%` burden reduction at matched `Persistence+CRC` recall in only **`1/4`** settings (`D2 +1h`: `28.5%` reduction / `1.41x` precision). |
| **`S3` (`(2/3)` hysteresis value)** | **FAILED** | `CRC-CQR + Hyst (2/3)` reduces neither burden nor AURC (`0/8` cells vs `(1/1)` at `delta in {0.10, 0.20}`). |
| **`K1` / `K2` (Kill criteria)** | **NOT TRIGGERED** | Neither `K1` (calibration collapse) nor `K2` (AURC failure) triggered. |
| **Overall P3 Verdict** | **`PARTIAL`** | **Review before P4:** Keep `CRC-CQR (1/1)` & `Rolling-CRC-CQR (1/1)` (drop `(2/3)` hysteresis); decide whether to proceed to P4 risk-dial UI or elevate Fallback `C1`. |

---

## 2. Primary `TEST` Results (`delta = 0.10`, 95% Host Bootstrap CI, `B = 2,000`)

| Setting | Detector | Margin (`lambda_hat`, °C) | Ep. FNR `[95% CI]` | Alerts/Host/Day `[95% CI]` | Step Precision `[95% CI]` |
|---|---|---:|---|---|---|
| `D1 +1h` | `Fixed-CQR (lambda=0)` | `0.000` | `0.440 [0.263, 0.584]` | `0.74 [0.25, 1.68]` | `0.173 [0.079, 0.216]` |
| `D1 +1h` | `Naive Rolling Split-Conf` | `2.042` | `0.602 [0.379, 0.789]` | `0.50 [0.13, 1.05]` | `0.111 [0.043, 0.177]` |
| `D1 +1h` | `CRC-CQR (1/1)` | `12.740` | `0.063 [0.023, 0.121]` | `9.29 [6.60, 12.37]` | `0.020 [0.006, 0.046]` |
| `D1 +1h` | `Rolling-CRC-CQR (1/1)` | `12.137` | `0.099 [0.045, 0.171]` | `9.36 [6.91, 12.01]` | `0.020 [0.006, 0.045]` |
| `D1 +1h` | `CRC-CQR + Hyst (2/3)` | `15.547` | `0.058 [0.016, 0.113]` | `16.06 [12.23, 20.04]` | `0.010 [0.003, 0.022]` |
| `D1 +1h` | `Persistence + CRC` | `14.430` | `0.094 [0.045, 0.167]` | `9.07 [6.35, 12.25]` | `0.020 [0.006, 0.047]` |
| `D1 +6h` | `Fixed-CQR (lambda=0)` | `0.000` | `0.493 [0.234, 0.734]` | `1.53 [0.74, 2.71]` | `0.116 [0.038, 0.183]` |
| `D1 +6h` | `Naive Rolling Split-Conf` | `4.003` | `0.698 [0.444, 0.913]` | `0.69 [0.23, 1.32]` | `0.112 [0.036, 0.200]` |
| `D1 +6h` | `CRC-CQR (1/1)` | `8.769` | `0.161 [0.062, 0.281]` | `7.90 [5.61, 10.63]` | `0.036 [0.014, 0.067]` |
| `D1 +6h` | `Rolling-CRC-CQR (1/1)` | `10.980` | `0.122 [0.049, 0.212]` | `12.35 [9.30, 15.63]` | `0.025 [0.009, 0.046]` |
| `D1 +6h` | `Persistence + CRC` | `12.880` | `0.215 [0.086, 0.382]` | `5.72 [3.62, 8.23]` | `0.046 [0.018, 0.086]` |
| `D2 +1h` | `Fixed-CQR (lambda=0)` | `0.000` | `0.069 [0.037, 0.106]` | `4.02 [2.49, 5.85]` | `0.192 [0.163, 0.221]` |
| `D2 +1h` | `Naive Rolling Split-Conf` | `1.739` | `0.094 [0.059, 0.136]` | `4.68 [2.88, 6.82]` | `0.161 [0.132, 0.191]` |
| `D2 +1h` | `CRC-CQR (1/1)` | `0.556` | `0.029 [0.012, 0.048]` | `6.14 [3.89, 8.77]` | `0.133 [0.107, 0.159]` |
| `D2 +1h` | `Rolling-CRC-CQR (1/1)` | `-0.101` | `0.079 [0.051, 0.116]` | `4.11 [2.57, 5.92]` | `0.188 [0.160, 0.216]` |
| `D2 +1h` | `Persistence + CRC` | `1.903` | `0.061 [0.029, 0.101]` | `5.87 [3.74, 8.31]` | `0.132 [0.103, 0.160]` |
| `D2 +6h` | `Fixed-CQR (lambda=0)` | `0.000` | `0.061 [0.044, 0.083]` | `6.49 [4.13, 9.23]` | `0.186 [0.144, 0.231]` |
| `D2 +6h` | `CRC-CQR (1/1)` | `0.013` | `0.061 [0.044, 0.083]` | `6.55 [4.17, 9.31]` | `0.184 [0.142, 0.229]` |
| `D2 +6h` | `Rolling-CRC-CQR (1/1)` | `-0.118` | `0.081 [0.059, 0.112]` | `5.68 [3.56, 8.15]` | `0.206 [0.164, 0.253]` |
| `D2 +6h` | `Persistence + CRC` | `3.073` | `0.024 [0.008, 0.043]` | `9.60 [6.58, 12.99]` | `0.135 [0.097, 0.175]` |

---

## 3. Pareto `AURC` Summary & Weekly Drift (`delta = 0.10`)

| Cluster | Horizon | Budget Cap | `CRC-CQR (1/1)` | `CRC-CQR + Hyst (2/3)` | `Persistence + CRC` | `EWMA Trend + CRC` |
|---|---|---:|---:|---:|---:|---:|
| `D1` | `+1h` | `3.0` | **`0.6041`** | `0.5150` | `0.5567` | `0.5517` |
| `D1` | `+6h` | `3.0` | `0.4523` | `0.4004` | **`0.4525`** | `0.3113` |
| `D2` | `+1h` | `5.0` | **`0.7473`** | `0.6299` | `0.7445` | `0.5652` |
| `D2` | `+6h` | `5.0` | **`0.6805`** | `0.5648` | `0.6767` | `0.3126` |

- **Why `Fixed-CQR` and `Naive Rolling Split-Conf` fail on D1:** `Fixed-CQR` (`0.440–0.493` FNR) and symmetric `Naive Rolling Split-Conf` (`0.508–0.868` FNR across `delta in {0.05, 0.10, 0.20}`) calibrate `|T - T_point|` marginally without targeting upper-tail crossing episodes, leaving operators blind to ~half of `D1` hotspot episodes (consistent with Kotla, 2026).
- **Why `CRC-CQR (1/1)` vs `Persistence + CRC` is tight:** On `D1`, achieving `<= 10%` episode miss rate requires large margins (`lambda_hat = 12.7 C` static, `12.1 C` rolling; `~9.3` alerts/host/day) because sudden `CPU_Load` bursts raise `T` rapidly over 1 h. At practical alert budgets (`1–3` alerts/host/day, `delta = 0.20–0.40`), `CRC-CQR (1/1)` gains a clear margin on `D1 +1h` (`69.6%` recall at `1.76` alerts/host/day, `8.9%` step precision vs `Persistence+CRC` `2.27` alerts/host/day at `6.1%` precision). On `D2`, where `Fixed-CQR` already sits near `6–7%` FNR, `Rolling-CRC-CQR (1/1)` tunes `lambda_hat` slightly negative (`-0.10 to -0.12 C`), cutting alerts to `4.11` (`+1h`) and `5.68` (`+6h`) while preserving `FNR = 0.079` and `0.081` (`<= 0.10`).
- **Why `(2/3)` Hysteresis failed (`S3 = 0/8`):** Rapid thermal excursions in `val_cal` frequently cross `W` without two consecutive preceding triggers; requiring `(2/3)` inflates `tau_e` (reaching `+inf` at `delta=0.05` in 3/4 static settings) and drives more false alarms when calibrated to match `delta`.
- **Weekly Drift:** Static `CRC-CQR (1/1)` drifts on `D1 +6h` (mean weekly FNR `0.146`, peak `0.241` vs `delta=0.10`), while `Rolling-CRC-CQR (1/1)` reduces mean weekly `D1 +6h` FNR to `0.110` and `D2 +1h`/`+6h` alert burden cleanly (`4.06` / `5.63` alerts/host/day).

Source artifacts: `experiments/c2_crc_alerting_20261203/{metrics.csv, pareto.csv, aurc_summary.csv, weekly_drift.csv, summary.json}` (`scripts/eval_c2_crc_alerting.py`, `src/ttwin/alerting/crc.py`, `tests/test_crc_alerting.py`).
