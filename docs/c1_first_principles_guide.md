# C1 First-Principles Guide: Few-Shot Onboarding & Thermal Fingerprinting

This branch ([`feat/c1-onboarding-math`](file:///d:/mainel5/src/ttwin/onboarding/shrinkage.py)) isolates **only the math, experiment runner, and saved priors** — zero web server or Docker code — so you can read every step from first principles.

---

## Step 1: Why a Trained Model Misses a Brand-New Server

A planning LightGBM model $f_0(x_t)$ learns how **workload** (`CPU_Load`, RAM, VMs, network, time of day) maps to CPU temperature across training servers. When you place that model onto a brand-new server (or another facility, like moving `D1 -> D2`), the workload physics stays similar, **but the baseline temperature shifts** due to things telemetry cannot see:
- rack airflow & CRAC/CRAH proximity,
- ambient intake temperature (e.g., warmer Indian data-center halls vs cold northern halls),
- chassis heatsink / thermal-paste health.

Each new observation $y_t$ therefore produces a residual:
$$r_t = y_t - f_0(x_t)$$
If $r_t \approx +6\text{ °C}$ consistently, that server runs $6\text{ °C}$ hotter than workload-matched peers.

---

## Step 2: Why Averaging 1–6 Hours Can Overreact (Autocorrelation)

Suppose you collect $m = 36$ readings (`6 h` at `10 min` steps) and compute $\bar{r} = \frac{1}{m}\sum r_t$. Telemetry every 10 minutes is **not** 36 independent coin flips — temperatures drift slowly over hours.

In `estimate_source_prior` ([`shrinkage.py#L39-L105`](file:///d:/mainel5/src/ttwin/onboarding/shrinkage.py#L39-L105)), we measure the median lag-1 residual autocorrelation $\rho_{\text{src}}$ strictly on source `val_cal` data:
- `D1`: $\rho_{\text{src}} = 0.9385$
- `D2`: $\rho_{\text{src}} = 0.8981$

The effective number of independent samples in $m$ correlated points (`fit_eb_onboarding`, [`shrinkage.py#L178-L180`](file:///d:/mainel5/src/ttwin/onboarding/shrinkage.py#L178-L180)) is:
$$m_{\text{eff}} = \max\!\left(1.0,\; m \cdot \frac{1 - \rho_{\text{src}}}{1 + \rho_{\text{src}}}\right)$$
For `6 h` (`m = 36`) under D1 ($\rho = 0.9385$), $\frac{1-0.9385}{1+0.9385} \approx 0.0317$, so **$36$ correlated points carry roughly $m_{\text{eff}} \approx 1.14$ independent observations**, giving sampling variance $\text{SE}^2 = \sigma_{\text{src}}^2 / m_{\text{eff}}$.

---

## Step 3: Empirical-Bayes James-Stein Shrinkage (With Worked D1 Example)

From `val_cal`, random-effects ANOVA decomposes residuals into:
- **Within-host noise variance** $\sigma_{\text{src}}^2$ (`8.1977 °C²` on D1, `5.7704 °C²` on D2),
- **Genuine server-to-server spread** $\tau_{\text{src}}^2$ (`34.4268 °C²` on D1, `30.9816 °C²` on D2).

In `fit_eb_onboarding` ([`shrinkage.py#L192-L195`](file:///d:/mainel5/src/ttwin/onboarding/shrinkage.py#L192-L195)), we compute a shift-aware variance $\tau_{\text{loc}}^2$ and shrinkage weight $w$:
$$\tau_{\text{loc}}^2 = \max\!\left(\tau_{\text{src}}^2,\; \bar{r}^2 - \frac{\sigma_{\text{src}}^2}{m_{\text{eff}}}\right), \qquad w = \frac{\tau_{\text{loc}}^2}{\tau_{\text{loc}}^2 + \sigma_{\text{src}}^2 / m_{\text{eff}}}, \qquad \hat{\beta} = w \cdot \bar{r}$$

**Worked Numerical Example (`D1` prior: $\tau^2=34.4268$, $\sigma^2=8.1977$, $\rho=0.9385$):**
- For $m = 36$ (`6 h`), $m_{\text{eff}} \approx 1.142$ and $\text{SE}^2 = 8.1977 / 1.142 \approx 7.178$.
- **Case A (moderate $+6.0\text{ °C}$ shift):** $\bar{r}^2 - \text{SE}^2 = 36 - 7.18 = 28.82 < \tau_{\text{src}}^2$, so $\tau_{\text{loc}}^2 = 34.4268$, $w = \frac{34.4268}{34.4268 + 7.178} \approx 0.8275$, and $\hat{\beta} = 0.8275 \times 6.0 \approx +4.97\text{ °C}$ (pulls noisy estimate ~17% toward 0).
- **Case B (large $+15.0\text{ °C}$ cross-climate shift):** $\bar{r}^2 - \text{SE}^2 = 225 - 7.18 = 217.82 > \tau_{\text{src}}^2$, so $\tau_{\text{loc}}^2$ jumps to $217.82$, $w = \frac{217.82}{217.82 + 7.178} \approx 0.968$, and $\hat{\beta} \approx +14.52\text{ °C}$ (unlocks full shift immediately without retraining).

---

## Step 4: Blended Local CQR Uncertainty Bands & Drift Caveat

A point shift $\hat{\beta}$ fixes the average error, while Split Conformal Quantile Regression (`CQR`) fixes the `90%` interval width ([`shrinkage.py#L197-L204`](file:///d:/mainel5/src/ttwin/onboarding/shrinkage.py#L197-L204), applied in [`apply_eb_onboarding`](file:///d:/mainel5/src/ttwin/onboarding/shrinkage.py#L222-L243)):
$$c_i = \max\big((\text{lo}_i + \hat{\beta}) - y_i,\; y_i - (\text{hi}_i + \hat{\beta})\big), \qquad \gamma = \frac{m_{\text{eff}}}{m_{\text{eff}} + n_{0,\text{eff}}}, \qquad \hat{q} = (1 - \gamma) q_{\text{src}} + \gamma q_{\text{loc}}$$
With $n_{0,\text{eff}} = 12.0$ and $q_{\text{src}} = 1.8530\text{ °C}$ (D1): at `6 h` ($m_{\text{eff}} \approx 1.14$), $\gamma \approx 0.087$, so we lean `91.3%` on the trusted source quantile; by `72–168 h`, $q_{\text{loc}}$ dominates.

> **Honest limitation (static `q_hat` drift at `72–168 h`):** In `experiments/c1_onboarding_20261208`, `q_hat` is computed once from the burn-in window and frozen for multi-week testing. Because ambient load/weather shifts over May–June, empirical coverage stays at `86.4–92.8%` through `24 h` (`S3 = True`) but tightens to `82.4–87.8%` at `72 h` and `77.5%` on `C2->C1` at `168 h`. Production deployments should refresh `q_hat` on a rolling window after day 7.

---

## Step 5: Thermal Health Fingerprinting & Why `S1` Returned `False`

Once $\hat{\beta}$ is estimated, `classify_thermal_fingerprint` ([`shrinkage.py#L108-L118`](file:///d:/mainel5/src/ttwin/onboarding/shrinkage.py#L108-L118)) compares $\hat{\beta}$ against $\tau_{\text{src}} = \sqrt{\tau_{\text{src}}^2}$:
- `hot_outlier`: $\hat{\beta} \ge \max(3.0,\, 2\tau_{\text{src}})$
- `warm`: $\hat{\beta} \ge \max(1.5,\, \tau_{\text{src}})$
- `cool_outlier`: $\hat{\beta} \le -\max(3.0,\, 2\tau_{\text{src}})$
- `normal`: otherwise

Across `D1->D1` ($\rho = 0.8814$), `C1->C2` ($\rho = 0.6471$), and `C2->C1` ($\rho = 0.8913$), the `24 h` fingerprint strongly predicts which hosts stay hotter/cooler weeks later (`S4 = True`, all $p \le 3.1 \times 10^{-8}$). Note these labels are **correlational thermal residuals** relative to workload peers, not causal fault diagnoses.

- **Why `S1` was `False`:** Within `D1`, genuine server spread is high ($\tau_{\text{src}}^2 = 34.4$), so shrinking slightly toward zero cost `0.0687–0.0792°C` vs `Raw Offset` at `1–6 h` (`3.5844–3.6159°C` vs `3.5157–3.5428°C`), even though `EB-Adaptive` cut `Zero-Shot` MAE by **44.1–44.6%** (`6.4679°C -> 3.58–3.62°C`) and beat `Raw Offset` across all 7 budgets (`1–168 h`) on `C1->C2` and `C2->C1`.
