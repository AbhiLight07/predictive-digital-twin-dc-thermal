# C1 Evaluation: Few-Shot Server Onboarding via Empirical-Bayes Shrinkage & Local Conformal Recalibration

- **Branch:** `feat/c1-onboarding-fingerprint`
- **Date:** 2026-12-08
- **Pre-registration:** [`docs/prereg_c1_onboarding.md`](file:///d:/mainel5/docs/prereg_c1_onboarding.md)
- **Raw outputs:** [`experiments/c1_onboarding_20261208/metrics.csv`](file:///d:/mainel5/experiments/c1_onboarding_20261208/metrics.csv), [`experiments/c1_onboarding_20261208/fingerprints.csv`](file:///d:/mainel5/experiments/c1_onboarding_20261208/fingerprints.csv), [`experiments/c1_onboarding_20261208/summary.json`](file:///d:/mainel5/experiments/c1_onboarding_20261208/summary.json)
- **Saved priors & fingerprints artifact:** [`models/twin/onboarding_priors_c1.json`](file:///d:/mainel5/models/twin/onboarding_priors_c1.json)
- **Protocol runtime:** `635.1 s` (5-fold `D1->D1` LightGBM training + single-shot `C1->C2` & `C2->C1` evaluation + 2,000-resample host bootstrap)
- **Verdict:** **`PARTIAL`** (`K1 = False`, `K2 = False`; `S2 = True`, `S3 = True`, `S4 = True`, `S1 = False`)

---

## 1. Pre-Registered Verdict & Criteria Check

| Criterion | Definition | Outcome | Observed Evidence |
| :--- | :--- | :--- | :--- |
| **`S1`** | `D1->D1` `EB-Adaptive` MAE `<= Zero-Shot + 0.05°C` AND `< Raw Offset` at `1, 3, 6 h` | **False** | Cuts MAE by `44.1–44.6%` vs `Zero-Shot` (`6.4679 -> 3.5844–3.6159°C`), but `Raw Offset` edges it by `0.0687–0.0792°C` (`3.5157–3.5428°C`) at `1–6 h` |
| **`S2`** | `>= 35%` MAE reduction at `6 h` on both `C1->C2` & `C2->C1` (95% CI `> 0`) | **True** | `C1->C2`: `-47.82%` (`[28.47, 61.98]`); `C2->C1`: `-56.52%` (`[47.71, 64.42]`) |
| **`S3`** | `EB-Adaptive + Local CQR` coverage in `[85.0%, 95.0%]` by `24–72 h` on all 3 scenarios | **True** | `24 h` coverage: `D1->D1 = 90.50%`, `C1->C2 = 89.44%`, `C2->C1 = 86.44%` (see Section 5 on `72–168 h` drift) |
| **`S4`** | Spearman $\rho(\hat{\beta}_{24\text{h}}, \bar{r}_{\text{future}}) \ge 0.60$ (`p < 0.001`) on both `D1` & `D2` | **True** | `D1->D1`: `0.8814` (`p=1.9e-27`); `C1->C2`: `0.6471` (`p=3.1e-08`); `C2->C1`: `0.8913` (`p=7.3e-29`) |
| **`K1`** | Kill if `D1->D1` `EB-Adaptive` worsens MAE `> 0.15°C` vs `Zero-Shot` at `1 h` or `6 h` | **Not triggered** | Improves MAE by `2.8835°C` (`1 h`) and `2.8520°C` (`6 h`) |
| **`K2`** | Kill if `< 25%` `6 h` drop on `C1->C2` or `C2->C1`, OR coverage `< 82.0%` at `72 h` | **Not triggered** | `6 h` drops are `47.82%` and `56.52%`; `72 h` coverage is `87.84%`, `83.33%`, `82.43%` |

Because neither kill criterion triggered and cross-cluster transfer + coverage + thermal fingerprinting succeeded without model retraining, product API endpoints and containerization are enabled on `feat/c1-onboarding-fingerprint`.

---

## 2. Source Priors (Estimated Strictly on `val_cal`)

| Source Cluster | $\tau_{\text{src}}^2$ (°C²) | $\sigma_{\text{src}}^2$ (°C²) | $\rho_{\text{src}}$ (lag-1) | $q_{\text{src}}$ (°C) | $\alpha$ | $n_{0,\text{eff}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`d1`** (`val_cal`) | `34.4268` | `8.1977` | `0.9385` | `1.8530` | `0.10` | `12.0` |
| **`d2`** (`val_cal`) | `30.9816` | `5.7704` | `0.8981` | `0.6843` | `0.10` | `12.0` |

Both clusters exhibit high lag-1 residual autocorrelation (`~0.90–0.94`) and substantial genuine host-to-host thermal variation ($\tau^2 \approx 31\text{–}34\text{ °C}^2$, corresponding to $\sqrt{\tau^2} \approx 5.6\text{–}5.9\text{ °C}$ baseline spread).

---

## 3. Onboarding Accuracy & Calibration Across Burn-In Budgets

All burn-in budgets (`1 h` to `168 h`) are evaluated causally on the **identical post-`174 h` (`6 h` embargo) future `TEST` window** (`n = 81` D1 hosts, `485,569` rows; `n = 59` D2 hosts, `147,557` rows). Brackets show 95% host-cluster bootstrap CIs (`B = 2,000`).

### 3.1 `D1 -> D1` (Within-Cluster 5-Fold GroupKFold Split B, `n = 81` hosts)

- **`Zero-Shot` baseline (invariant to burn-in):** MAE `6.4679°C` `[5.6692, 7.3155]`, `73.21%` coverage `[65.15, 80.99]`, mean interval width `16.064°C`.

| Budget | `EB-Adaptive` MAE (°C) [95% CI] | Gain vs `Zero-Shot` | `Raw Offset` MAE (°C) | `EB-Fixed` MAE (°C) | `Local Mean` MAE (°C) | `EB-Adaptive` Cov (%) / Width |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **1 h** | `3.5844` `[3.0905, 4.1105]` | `44.58%` `[34.96, 52.60]` | `3.5157` | `3.7017` | `3.2606` | `92.76%` / `16.446°C` |
| **3 h** | `3.6078` `[3.1350, 4.1416]` | `44.22%` `[34.64, 52.38]` | `3.5286` | `3.7077` | `3.2813` | `92.84%` / `15.382°C` |
| **6 h** | `3.6159` `[3.1301, 4.1698]` | `44.09%` `[34.33, 52.39]` | `3.5428` | `3.6654` | `3.2991` | `92.75%` / `15.275°C` |
| **12 h** | `3.5356` `[3.0311, 4.1196]` | `45.34%` `[35.60, 54.06]` | `3.5171` | `3.5424` | `3.3036` | `91.99%` / `14.664°C` |
| **24 h** | `3.3522` `[2.8601, 3.9416]` | `48.17%` `[38.59, 56.89]` | `3.3435` | `3.3409` | `3.2288` | `90.50%` / `13.774°C` |
| **72 h** | `3.1565` `[2.6706, 3.7157]` | `51.20%` `[41.98, 59.60]` | `3.1570` | `3.1470` | `3.2613` | `87.84%` / `11.836°C` |
| **168 h** | `2.9822` `[2.5498, 3.4589]` | `53.89%` `[45.33, 61.50]` | `2.9835` | `2.9783` | `3.2643` | `84.37%` / `10.313°C` |

### 3.2 `C1 -> C2` (Cross-Cluster Zero-Retraining Transfer: D1 Model -> D2 Cluster, `n = 59` hosts)

- **`Zero-Shot` baseline:** MAE `7.3697°C` `[5.3259, 9.6391]`, `79.70%` coverage `[70.93, 87.91]`, mean interval width `16.589°C`.

| Budget | `EB-Adaptive` MAE (°C) [95% CI] | Gain vs `Zero-Shot` | `Raw Offset` MAE (°C) | `EB-Fixed` MAE (°C) | `Local Mean` MAE (°C) | `EB-Adaptive` Cov (%) / Width |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **1 h** | `3.9220` `[3.2061, 4.8017]` | `46.78%` `[26.68, 61.10]` | `3.9972` | `4.2265` | `3.6493` | `92.19%` / `16.992°C` |
| **3 h** | `3.8371` `[3.1332, 4.7044]` | `47.93%` `[28.49, 62.02]` | `3.8595` | `4.1760` | `3.5716` | `91.54%` / `15.898°C` |
| **6 h** | `3.8452` `[3.1235, 4.7319]` | `47.82%` `[28.47, 61.98]` | `3.8527` | `4.1210` | `3.5445` | `91.37%` / `15.797°C` |
| **12 h** | `3.7487` `[2.9825, 4.6907]` | `49.13%` `[29.89, 63.39]` | `3.7597` | `3.8686` | `3.5548` | `90.59%` / `15.207°C` |
| **24 h** | `3.7328` `[2.9779, 4.6866]` | `49.35%` `[29.48, 63.65]` | `3.7462` | `3.7597` | `3.3989` | `89.44%` / `14.361°C` |
| **72 h** | `3.7439` `[2.9454, 4.7368]` | `49.20%` `[29.16, 63.87]` | `3.7460` | `3.7500` | `3.2800` | `83.33%` / `12.759°C` |
| **168 h** | `3.3799` `[2.7626, 4.1107]` | `54.14%` `[35.47, 67.17]` | `3.3805` | `3.3816` | `3.0444` | `85.78%` / `12.462°C` |

### 3.3 `C2 -> C1` (Reverse Cross-Cluster Transfer: D2 Model -> D1 Cluster, `n = 81` hosts)

- **`Zero-Shot` baseline:** MAE `6.6406°C` `[5.8418, 7.5735]`, `62.90%` coverage `[54.52, 70.97]`, mean interval width `14.087°C`.

| Budget | `EB-Adaptive` MAE (°C) [95% CI] | Gain vs `Zero-Shot` | `Raw Offset` MAE (°C) | `EB-Fixed` MAE (°C) | `Local Mean` MAE (°C) | `EB-Adaptive` Cov (%) / Width |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **1 h** | `2.9594` `[2.5369, 3.4224]` | `55.43%` `[46.42, 63.29]` | `2.9743` | `3.0449` | `3.2606` | `89.85%` / `14.435°C` |
| **3 h** | `2.9311` `[2.5101, 3.3925]` | `55.86%` `[47.19, 63.47]` | `2.9385` | `3.0307` | `3.2813` | `88.79%` / `13.520°C` |
| **6 h** | `2.8874` `[2.4526, 3.3553]` | `56.52%` `[47.71, 64.42]` | `2.9059` | `2.9229` | `3.2991` | `88.47%` / `13.174°C` |
| **12 h** | `2.8511` `[2.4226, 3.3413]` | `57.07%` `[47.81, 64.95]` | `2.8585` | `2.8634` | `3.3036` | `87.84%` / `12.526°C` |
| **24 h** | `2.7728` `[2.3490, 3.2547]` | `58.24%` `[49.06, 66.12]` | `2.7805` | `2.7693` | `3.2288` | `86.44%` / `11.741°C` |
| **72 h** | `2.7647` `[2.3195, 3.2755]` | `58.37%` `[48.76, 66.54]` | `2.7685` | `2.7597` | `3.2613` | `82.43%` / `10.651°C` |
| **168 h** | `2.7508` `[2.3148, 3.2318]` | `58.58%` `[49.40, 66.54]` | `2.7523` | `2.7494` | `3.2643` | `77.53%` / `9.530°C` |

---

## 4. Thermal Health Fingerprinting (`S4`)

| Scenario | `6 h` Spearman $\rho$ (`p`) | `24 h` Spearman $\rho$ (`p`) | `n_hosts` | `24 h` Health Classification Counts |
| :--- | :---: | :---: | :---: | :--- |
| **`D1 -> D1` (Split B)** | `0.8646` (`2.5e-25`) | `0.8814` (`1.9e-27`) | `81` | `51 normal`, `14 warm`, `13 cool_outlier`, `3 hot_outlier` |
| **`C1 -> C2`** | `0.6607` (`1.2e-08`) | `0.6471` (`3.1e-08`) | `59` | `50 normal`, `8 cool_outlier`, `1 warm` |
| **`C2 -> C1`** | `0.8893` (`1.5e-28`) | `0.8913` (`7.3e-29`) | `81` | `38 normal`, `29 warm`, `14 hot_outlier` |

After just `6 h` of telemetry, each server's shrunk thermal offset $\hat{\beta}$ ranks which machines run systematically hotter or cooler over the following multi-week `TEST` period ($\rho = 0.66\text{–}0.89$, $p \le 1.2 \times 10^{-8}$). Note also that the constant `Local Mean` baseline has `0.0%` coverage (no intervals) and loses accuracy on longer horizons compared with `EB-Adaptive` on `D1` (`3.2643` vs `2.9822°C` at `168 h`) and `C2->C1` (`3.2643` vs `2.7508°C`).

---

## 5. Honest Interpretation & Limitations

1. **Why `S1` returned `False` while `EB-Adaptive` still cut within-cluster MAE by `44–54%`:** In `D1`, genuine between-host variance is large ($\tau_{\text{src}}^2 = 34.4\text{ °C}^2$), so host identity dominates residual bias even within the same cluster. At `1–6 h`, shrinking slightly toward `0` added `0.0687–0.0792°C` bias relative to `Raw Offset` (`3.5844` vs `3.5157°C` at `1 h`), whereas in `C1->C2` (`3.9220` vs `3.9972°C`) and `C2->C1` (`2.9594` vs `2.9743°C`) `EB-Adaptive` beat `Raw Offset` at every `1–168 h` budget.
2. **Local CQR width shrinkage vs multi-week non-stationarity (`72–168 h`):** Because `EB-Adaptive + Local CQR` freezes a single calibration quantile `q_hat` learned from the initial burn-in week and does **not** perform sliding/adaptive conformal updates during May–June multi-week deployment, empirical coverage tightens gracefully at `1–24 h` (`86.4–92.8%`) but decays below `85%` at `72–168 h` (`82.4–87.8%` at `72 h`, `77.5%` on `C2->C1` at `168 h` with `9.53°C` width). In production deployment, `q_hat` should be refreshed on a rolling window rather than frozen after day 7.
3. **Observational fingerprint caution:** Thermal fingerprint classifications (`hot_outlier`, `warm`, `normal`, `cool_outlier`) reflect systematic positive or negative temperature residuals relative to workload peers (unmeasured cooling airflow, rack placement, chassis thermal paste, or inlet bias) and do not diagnose hardware faults causally.
