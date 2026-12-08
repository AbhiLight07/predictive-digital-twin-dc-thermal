# Pre-Registration: C1 — Few-Shot Server Onboarding via Empirical-Bayes Shrinkage & Local Conformal Recalibration

- **Branch:** `feat/c1-onboarding-fingerprint` (isolated from `main`)
- **Date Pre-Registered:** 2026-12-08
- **No-Test-Tuning Rule:** All source priors (`tau2_src`, `sigma2_src`, `rho_src`, `q_src`) are estimated strictly on source training/calibration data. Chronological `TEST` targets are evaluated once after this file is committed and unit tests pass. Frozen result files (`experiments/v2*`, `experiments/v3*`, `docs/results_v3.md`, `docs/results_v4_addendum.md`, `reports/research_paper_draft.md`) are untouched.

---

## 1. Scenarios & Common Evaluation Window

1. **`D1 -> D1` (Within-Cluster Split B, 5-fold GroupKFold by server):**
   - For each fold, train LightGBM quantile `planning` models (`point`, `lower`, `upper`, 24 `TwinEngine` planning features) on 4 training folds (`train` chronological portion) and estimate `SourcePrior` on the held-in `val_cal` slice. Evaluate on the held-out servers' chronological `TEST` window (`n ~ 76` D1 hosts).
2. **`C1 -> C2` (Cross-Cluster Forward, Zero Retraining):**
   - Use saved `models/twin/d1_planning_0_{point,lower,upper}.txt` + `SourcePrior` estimated strictly from D1 `val_cal`, evaluated on all D2 hosts' chronological `TEST` window (`n <= 60`).
3. **`C2 -> C1` (Cross-Cluster Reverse, Zero Retraining):**
   - Use saved `models/twin/d2_planning_0_{point,lower,upper}.txt` + `SourcePrior` estimated strictly from D2 `val_cal`, evaluated on all D1 hosts' chronological `TEST` window (`n <= 76`).
- **Burn-in Budgets & Strict Causal Common Window:**
  - Burn-in budgets: `H in {1, 3, 6, 12, 24, 72, 168}` hours (`6` to `1008` 10-min grid steps from host `t_start`).
  - Causal embargo: `6` hours (`36` steps) immediately after `168 h`. All budgets `1..168 h` are evaluated on the **identical post-`174 h` (`t > t_start + 174 h`) future window** for every host having `>= 72` valid post-embargo planning rows (and `>= 6` burn-in rows in hour 1), eliminating evaluation-set shift across budgets.

---

## 2. Estimators Compared (`alpha = 0.10`, Nominal `90%` Coverage)

From source `val_cal` residuals `e_{s,t} = y_{s,t} - f_0(x_{s,t})`:
- `tau2_src`: between-host variance of source server mean residuals (method-of-moments ANOVA).
- `sigma2_src`: pooled within-host residual variance.
- `rho_src`: median per-host lag-1 residual autocorrelation clipped to `[0.0, 0.98]`.
- `q_src`: split-conformal score quantile `|max(lo - y, y - hi)|` at `1 - alpha` on `val_cal`.

For a new host's `m` valid burn-in observations with residuals `r = y - f_0(x)`, conformal scores `c_i = max(lo_i + beta_hat - y_i, y_i - (hi_i + beta_hat))`, and autocorrelation-adjusted effective sample size `m_eff = max(1.0, m * (1 - rho_src) / (1 + rho_src))`:

1. **`Zero-Shot`**: `y_hat = f_0(x)`, interval `[lo - q_src, hi + q_src]`.
2. **`Raw Offset`**: `beta_hat = mean(r)`, interval `[lo + beta_hat - q_src, hi + beta_hat + q_src]`.
3. **`EB-Fixed`**: `w = tau2_src / (tau2_src + sigma2_src / m_eff)`, `beta_hat = w * mean(r)`, interval with static `q_src`.
4. **`EB-Adaptive + Local CQR` (Proposed `C1`)**:
   - Shift-aware James-Stein variance: `tau2_loc = max(tau2_src, mean(r)^2 - sigma2_src / m_eff)`.
   - Shrinkage weight & fingerprint: `w = tau2_loc / (tau2_loc + sigma2_src / m_eff)`, `beta_hat = w * mean(r)`.
   - Blended local conformal quantile (`n0_eff = 12.0`): `gamma = m_eff / (m_eff + n0_eff)`; `q_hat = (1 - gamma) * q_src + gamma * q_loc`, where `q_loc = finite_sample_quantile(c, alpha)` for `m >= 10` else `q_src + sqrt(w * sigma2_src / m_eff)`.
   - Final interval: `[lo + beta_hat - q_hat, hi + beta_hat + q_hat]`.
5. **`Local Mean`**: constant baseline equal to `mean(y_burnin)` with no conformal bounds.

**Thermal Health Fingerprint Classification:** Flag `"hot_outlier"` if `beta_hat >= max(3.0, 2.0 * sqrt(tau2_src))`, `"warm"` if `beta_hat >= max(1.5, sqrt(tau2_src))`, `"cool_outlier"` if `beta_hat <= -max(3.0, 2.0 * sqrt(tau2_src))`, else `"normal"`.

---

## 3. Metrics & Frozen Success / Kill Criteria

- **Metrics:** Pooled MAE (°C), 95% host-cluster bootstrap CIs (`B = 2,000`, `seed = 42`), paired MAE improvement vs `Zero-Shot` (`%`), empirical interval coverage (`target = 90%`), mean interval width (°C), and Spearman rank correlation between `6 h` / `24 h` `beta_hat` fingerprints and held-out multi-week true host residual bias.
- **`S1` (Within-Cluster Protection):** On `D1 -> D1`, `EB-Adaptive` MAE `<= Zero-Shot + 0.05 C` at `1, 3, 6 h` AND `EB-Adaptive` MAE `< Raw Offset` at `1, 3, 6 h`.
- **`S2` (Bidirectional Cross-Cluster Gain):** `EB-Adaptive` reduces MAE by `>= 35%` vs `Zero-Shot` at `6 h` on **both** `C1 -> C2` and `C2 -> C1` (95% host bootstrap CI strictly `> 0%`).
- **`S3` (Coverage Recovery):** `EB-Adaptive + Local CQR` achieves empirical coverage in `[85.0%, 95.0%]` by `24–72 h` on all three scenarios (`D1 -> D1`, `C1 -> C2`, `C2 -> C1`).
- **`S4` (Fingerprint Stability):** Spearman $\rho(\hat{\beta}_{24\text{h}}, \bar{r}_{\text{future}}) \ge 0.60$ (`p < 0.001`) on both `D1` and `D2` (`6 h` also reported).
- **`K1` (Kill — Within-Cluster Harm):** `EB-Adaptive` worsens `D1 -> D1` MAE by `> 0.15 C` vs `Zero-Shot` at `1 h` or `6 h`.
- **`K2` (Kill — Weak Cross-Cluster / Coverage Failure):** `< 25%` MAE reduction at `6 h` on either `C1 -> C2` or `C2 -> C1`, OR empirical coverage `< 82.0%` at `72 h`.
- **Verdict:** `PASS` (`S1–S4` met, no kill) -> wire `/api/onboard`, `/api/fingerprints`, `/metrics`, and `Dockerfile` on this branch; `KILL` -> document negative result and stop; `PARTIAL` -> review findings before product wiring.
