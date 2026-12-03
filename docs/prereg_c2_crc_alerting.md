# Pre-Registration: P3 — Conformal Risk-Controlled Server Hotspot Alerting with Temporal Hysteresis (C2)

- **Date Pre-Registered:** 2026-12-03
- **Parent Plan:** `docs/synthesis/status_synthesis.md` (Candidate C2 + C10 hysteresis), `docs/litreview/novelty_analysis.md`
- **No-Retraining / No-Test-Tuning Rule:** All thresholds, margins, and calibration units are derived strictly from the frozen `val_cal` split defined in `models/twin/{d1,d2}_metadata.json`. The chronological `TEST` partition (`data/twin_cache/{d1,d2}_forecasts.parquet`) is evaluated **once** after this document is committed and all unit/synthetic checks pass. Existing result files (`experiments/` v2/v3, `docs/results_v3.md`, `docs/results_v4_addendum.md`, `docs/twin_hotspot_evaluation.md`, `reports/research_paper_draft.md`) will not be modified.

---

## 1. Data, Thresholds & Calibration Split

- **Clusters & Models:** University of Melbourne research-cloud trace (`10.5281/zenodo.10069402`), clusters `D1` (76 hosts in twin metadata) and `D2` (59 hosts in twin metadata), 10-minute uniform grid evaluated at 30-minute replay stride (`48` eligible steps per host-day). Models: saved LightGBM monitoring models `models/twin/{d1,d2}_monitoring_{6,36}_{point,upper}.txt` (`+1h` at `h=6`, `+6h` at `h=36`) and static CQR offsets `q_hat` in `models/twin/{d1,d2}_metadata.json`.
- **Warning Thresholds (`configs/twin.yaml`):** Data-derived 90th-percentile effective CPU temperatures `max(CPU1_Temperature, CPU2_Temperature)`:
  - `D1`: `W = 73.93 C`
  - `D2`: `W = 75.72 C`
  *(These are empirical cluster percentiles, not vendor or ASHRAE limits.)*
- **Strict Calibration Split (`val_cal`):**
  - `D1`: `val_cal_start` to `val_cal_end` (`2019-04-18 10:50:00` to `2019-04-30 20:10:00` for `h=1`; corresponding horizon boundaries in `d1_metadata.json`).
  - `D2`: `val_cal_start` to `val_cal_end` in `d2_metadata.json`.
  - Pre-registered episode counts on `val_cal` (`gap = 6 h`): `D1 h=6: 57`, `D1 h=36: 67`, `D2 h=6: 60`, `D2 h=36: 57`. Because `n >= 57` in every cell and `1 / delta <= 20` for `delta >= 0.05`, exact finite-sample CRC (`B = 1`) is non-degenerate at `delta in {0.05, 0.10, 0.20}`.

---

## 2. Events, Episodes & Monotone Hysteresis Formulation

1. **Eligible Crossing Event:** Row `(s, t)` on the 30-minute host stream is eligible iff current temperature `T_s(t) < W` and `T_s(t + h)` is observed. A step-level crossing event occurs iff `E_s(t) = 1[T_s(t + h) >= W]`.
2. **Episode De-Clustering (Calibration & Primary Risk Unit):** Consecutive crossing rows (`E_s(t) = 1`) on the same host `s` separated by `<= 6.0` hours (`<= 360` minutes) are grouped into a single **hotspot episode** `e` to mitigate temporal autocorrelation and streakiness (`kotla2026slip`).
3. **Continuous Stream Hysteresis (`k`-of-`m`):**
   - For any scalar detector score `u_s(t)` and threshold margin `lambda` (larger `lambda` => lower trigger bar => more alerts), the single-step trigger is `u_s(t) + lambda >= W`, equivalently residual gap `r_s(t) = W - u_s(t) <= lambda`. On ineligible steps (`T_s(t) >= W` or missing score), `r_s(t) = +inf` so already-hot steps cannot artificially arm pre-crossing triggers.
   - Computing `(k, m)` confirmation hysteresis on each host's continuous 30-minute timeline (`max_step_sec = 2400` s; time gaps `> 40` min reset the rolling window): an alert fires at eligible step `t` iff current step `t` triggers (`r_s(t) <= lambda`) **and** at least `k` of the last `m` consecutive 30-minute steps `{t - (m - 1)*30m, ..., t}` satisfy `r_s(tau) <= lambda` (preventing both isolated 1-step spikes and trailing post-drop echo alerts).
   - Equivalently, `alert_s(t; lambda) = 1[q^(k)_{s,m}(t) <= lambda]`, where `q^(k)_{s,m}(t) = max(r_s(t), r^(k)_{s,m}(t))` and `r^(k)_{s,m}(t)` is the `k`-th smallest gap in that `m`-window (`+inf` if fewer than `k` steps exist in the window). Because `alert_s(t; lambda)` is monotonically non-decreasing in `lambda` and never exceeds `(1, 1)` at fixed `lambda`, episode detection remains monotone in `lambda`.
4. **Episode Miss-Rate Loss (`B = 1`) & Finite-Sample CRC Rule:**
   - Episode loss `L_e(lambda) = 1 - max_{(s,t) in e} alert_s(t; lambda) in {0, 1}` is monotonically non-increasing in `lambda` with exact critical episode margin `tau_e = min_{(s,t) in e} q^(k)_{s,m}(t)`.
   - Given `n` calibration episodes `{tau_1, ..., tau_n}` on `val_cal` and target episode miss rate `delta in (0, 1)`, exact finite-sample Conformal Risk Control (Angelopoulos et al., 2024; `B = 1`):
     $$\hat{\lambda}(\delta) = \inf\left\{ \lambda : \frac{n}{n + 1} \hat{R}_n(\lambda) + \frac{1}{n + 1} \le \delta \right\} = \tau_{(\lceil (n + 1)(1 - \delta) \rceil)},$$
     returning `+inf` if `ceil((n + 1)(1 - delta)) > n`.

---

## 3. Detectors & Baselines Evaluated

All calibration parameters are fixed on `val_cal` (except causal rolling baselines which strictly lag by `>= h` steps) and evaluated **once** on `TEST`:

| Detector Key | Base Score `u_s(t)` | Hysteresis `(k, m)` | Calibration Mode |
|---|---|---|---|
| `CRC-CQR (1/1)` | `CQR_upper` | `(1, 1)` | Static episode CRC on `val_cal` |
| `CRC-CQR + Hyst (2/3)` | `CQR_upper` | `(2, 3)` (1 h window) | Static episode CRC on `val_cal` |
| `CRC-CQR + Hyst (2/2)` | `CQR_upper` | `(2, 2)` | Static episode CRC on `val_cal` |
| `Rolling-CRC-CQR (1/1)` | `CQR_upper` | `(1, 1)` | Causal trailing `14 d` episodes (`t_end <= t - h`; `val_cal` fallback if `< ceil(1/delta)`) |
| `Rolling-CRC-CQR (2/3)` | `CQR_upper` | `(2, 3)` | Causal trailing `14 d` episodes (`t_end <= t - h`; `val_cal` fallback if `< ceil(1/delta)`) |
| `Persistence + CRC` | `T_s(t)` | `(1, 1)` | Static episode CRC on `val_cal` |
| `EWMA Trend + CRC` | `T_s(t) + ewma_slope_1h(t) * h_hours` | `(1, 1)` | Causal EWMA (`span=6` on 10-min `diff`, scaled `degC/h`), static CRC on `val_cal` |
| `Fixed-CQR (lambda=0)` | `CQR_upper` | `(1, 1)` | Fixed `lambda = 0` (`CQR_upper >= W`) |
| `Naive Rolling Split-Conf` | `T_point(t)` | `(1, 1)` | Causal trailing `7 d` realized absolute residuals (`t + h <= t_now`) `q_{1-delta}` (comparator for Kotla, 2026) |

---

## 4. Metrics, Pareto Frontier & Drift Diagnostics

- **Primary Risk Metric:** `episode_fnr = 1 - (detected_episodes / total_test_episodes)` at `delta in {0.05, 0.10, 0.20}` with 95% host-cluster bootstrap CIs (`B = 2,000`, `seed = 42`).
- **Operational Burden & Accuracy:** `alerts_per_host_day = (n_alerts / n_eligible_rows) * 48`, step-level recall & precision (host bootstrap 95% CI), and episode-level precision (`detected_episodes / total_alert_episodes`, where alert runs separated by `<= 6 h` form alert episodes, or step TP overlap).
- **Pareto & AURC Summary:** Sweep `delta in {0.02, 0.05, 0.08, 0.10, 0.15, 0.20, 0.30, 0.40, 0.50}` to trace `episode_recall` vs `alerts/host/day`. Compute `AURC`: normalized trapezoidal area under the non-decreasing recall–budget envelope on `[0, B_max]` (`B_max = 3.0` alerts/host/day on `D1`; `B_max = 5.0` on `D2`).
- **Weekly Rolling-Origin Drift:** Report per-week `episode_fnr` and `alerts/host/day` across `TEST` weeks at `delta = 0.10` for static vs causal rolling CRC.

---

## 5. Frozen Success, Kill Criteria & Verdict Rule

- **`S1` (Risk Calibration):** `TEST` `episode_fnr <= delta + 0.05` in **`>= 9/12`** `(cluster, horizon, delta)` cells (`2 x 2 x 3`) for static `CRC-CQR` (`1/1` or `2/3`), **OR** **`>= 10/12`** cells for causal `Rolling-CRC-CQR` (`1/1` or `2/3`).
- **`S2` (Operational Dominance):** `CRC-CQR` (`1/1` or `2/3`) achieves strictly higher `AURC` than **both** `Persistence + CRC` and `EWMA Trend + CRC` in **`>= 3/4`** `(cluster, horizon)` settings **AND** reduces `alerts/host/day` by `>= 20%` (or increases step precision `>= 1.25x`) at matched or higher episode recall vs `Persistence + CRC` in **`>= 2/4`** settings.
- **`S3` (Hysteresis Value):** `CRC-CQR + Hyst (2/3)` achieves lower `alerts/host/day` than `CRC-CQR (1/1)` at matched `delta in {0.10, 0.20}` with `episode_fnr` increase `<= +0.03`.
- **`K1` (Kill — Risk Failure):** `TEST` `episode_fnr > delta + 0.05` in **`>= 6/12`** cells for **both** static and causal rolling `CRC-CQR`.
- **`K2` (Kill — No Dominance):** Both `CRC-CQR (1/1)` and `CRC-CQR + Hyst (2/3)` fail to beat `Persistence + CRC` on operational `AURC` in **`>= 3/4`** settings.
- **Verdict Mapping:** `PASS` (`S1` and `S2` met, neither `K1` nor `K2` triggered) -> proceed to P4 (3D alert-policy panel); `KILL` (`K1` or `K2` triggered) -> pivot directly to Fallback `C1`; otherwise `PARTIAL` -> review before P4.
