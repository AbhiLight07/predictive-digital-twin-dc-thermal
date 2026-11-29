# Novelty Analysis & Claim Selection (P2)

All evaluations below use strictly verified literature (`docs/litreview/verification_log.csv`, `32` verified included out of `52` screened, `6` dropped due to HTTP `403` paywalls without abstracts) and evidence baselines from `docs/synthesis/status_synthesis.md`.

---

## 1. Per-Candidate Evaluation (`C1`–`C10`)

### C1: Few-Shot Server Onboarding via Empirical-Bayes Shrinkage Offset & Local Conformal Recalibration (subsumes C9)
- **One-sentence claim:** An Empirical-Bayes hierarchical shrinkage bias estimator coupled with local split-conformal recalibration enables workload-only thermal planning models to onboard new heterogeneous hardware clusters (`C1->C2`) with `~1–6 h` of local telemetry (`~50%` MAE reduction, `6.85 -> 3.16 C` observed raw) while suppressing within-cluster short-window over-correction (`5.03 -> 5.52 C` observed raw at `1 h`) and restoring target conformal coverage (`~90%`).
- **Closest prior work (verified):**
  1. `abdullah2026tlcqr`: Combines cross-site LSTM transfer learning + static `CQR` (`94.3%` coverage, `14%` narrower intervals, `23.7%` RMSE drop), but operates on simulated solar PV with `1–3 month` target budgets rather than `1–6 h` analytical host bias shrinkage on real heterogeneous server hardware.
  2. `brannvall2023edge`: Transfers hierarchical physics-informed RNN (`PIDD RNN`) across an edge scale model and a wind-tunnel server via few-epoch neural fine-tuning, without conformal coverage guarantees or empirical-Bayes residual shrinkage against zero-shot over-correction.
  3. `ilager2021thermal`: Trains XGBoost on Melbourne private cloud host telemetry and explicitly states in Section VII-E that site-trained models cannot transfer across clusters without DC-specific retraining; provides neither cross-cluster transfer nor conformal calibration.
  4. `xu2020oneformany`: Uses front-end/back-end neural decomposition for cross-building EnergyPlus HVAC DRL transfer, without finite-sample uncertainty intervals or `1–6 h` telemetry shrinkage.
- **Absence evidence:** Combining Empirical-Bayes residual shrinkage + local conformal recalibration for cross-cluster server thermal onboarding (`1–6 h` budget) returned zero domain matches across **8 distinct queries spanning 4 sources** plus **citation chaining**: OpenAlex (`Q04`, `Q18`), arXiv (`A05`, `A06`), `search_web` (`W02`, `W07`), and OpenAlex citation chaining from `ilager2021thermal` (`C_CHAIN_1`), `ilager2023cloud` (`C_CHAIN_2`), and `xu2020oneformany` (`C_CHAIN_3`).
- **Novelty type & rating:** `new problem formulation` + `new method` — **`substantive`** (directly resolves an empirical paradox observed in our P1 data: raw `1–6 h` offsets halve cross-cluster error yet hurt within-cluster D1 accuracy, and target-host conformal coverage under few-shot shift is unestablished in DC thermal ML).
- **Real-world value (operator decision):** Supports commissioning newly deployed server hardware or clusters (`Decision Problem #2/#3`): tells operators cleanly when `6 h` of initial telemetry justifies recalibration (`C1->C2`, `>=50%` error drop) versus keeping zero-shot models within known hardware families (`D1` Split B).
- **Feasibility (4 weeks):** **High** — extends existing `run_v4` / `eval_cal` caches without retraining deep networks from scratch; adds `C2->C1` reverse-transfer & Split B (`n=81`) shrinkage sweeps.
- **Required experiments, success & kill criteria:**
  - *Experiments:* Sweep shrinkage weight vs sample size (`1, 3, 6, 12, 24, 72, 168 h`) + local conformal residual recalibration across D1 Split B (`n=81`), `C1->C2` (`n=12`), and reverse `C2->C1` (held-out C1 hosts), comparing against raw offset, continued GBDT boosting, and zero-shot baseline.
  - *Success criteria:* Within-cluster Split B `1–6 h` MAE `<=` zero-shot (`5.03 C`) without CI degradation; cross-cluster `C1->C2` and `C2->C1` retain `>=45%` MAE reduction by `6–12 h`; empirical coverage reaches `88–92%` by `24 h` vs `<85%` static zero-shot.
  - *Kill criteria:* Shrinkage + conformal fails to eliminate `1–6 h` within-cluster degradation OR fails to reach `>=88%` coverage by `24 h` in both transfer directions.
- **Main risk:** Small `n=12` sample size in Split C `C2` yields wide host-level CIs; mitigated by evaluating reverse `C2->C1` (`n=81` hosts) and D1 Split B heterogeneity (`n=81`), plus external `M100`/`Summit` check if time allows.

---

### C2: Conformal Risk-Controlled Server Hotspot Alerting with Hysteresis (Top Claim; subsumes C10)
- **One-sentence claim:** Casting thermal threshold-crossing early warning as monotone Conformal Risk Control (`CRC`) with temporal `k`-of-`m` hysteresis bounds expected missed hotspots ($\mathbb{E}[L_{\text{FNR}}(\lambda)] \le \delta$) on finite server calibration windows while tracing an alert-budget Pareto frontier (`alerts/host/day`) that strictly dominates persistence and uncalibrated margin baselines.
- **Closest prior work (verified):**
  1. `angelopoulos2022crc`: Establishes general finite-sample `CRC` ($\mathcal{O}(B/n)$ tight) for monotone loss on image segmentation FNR, NLP F1, and multilabel sets, but never formulates asymmetric temporal threshold-crossing hazard alerting (`T(t)<W -> T(t+h)>=W`) or sequential hysteresis filtering in data centers.
  2. `ardebili2021tcn`: Predicts Tier-0 Marconi datacenter thermal hazards via TCN classification rules (`F1 = 0.98` random -> `0.74` causal split), lacking distribution-free miss-rate guarantees or false-alarm (`alerts/host/day`) risk calibration.
  3. `kotla2026slip`: Tests rolling split conformal residual volatility on motorsport telemetry and reports a strong negative finding (`~0.0` precision/recall, `15.3%` FPR under Ljung-Box autocorrelated residuals `p < 0.001`), proving naive conformal thresholding fails early warning without risk-calibrated decision thresholds and autocorrelation filtering.
  4. `islam2026cafeaqi`: Separates a binary next-day AQI (`>=151`) warning head (`F1 = 0.908`, `AUROC = 0.982`) from risk-conditional conformal intervals (`92.09%` coverage) on `24 h` station series, without unified CRC miss-rate sweeping against alert budgets (`alerts/host/day`) or `10-min` server transients.
- **Absence evidence:** Zero verified papers apply `Conformal Risk Control` (`CRC`) or miss-rate-bounded conformal thresholding to server/data-center thermal hotspot alerting across **9 distinct queries spanning 4 sources** plus **citation chaining**: OpenAlex (`Q02`, `Q06`, `Q07`, `Q10`), arXiv (`A01`, `A08`), `search_web` (`W01`, `W05`, `W07`), and citation chaining (`C_CHAIN_1`, `C_CHAIN_2`, `C_CHAIN_4`, `C_CHAIN_5`).
- **Novelty type & rating:** `new problem formulation` + `new method` — **`substantive`** (bridges `angelopoulos2022crc` theoretical risk control and the negative autocorrelation failure documented by `kotla2026slip` onto the exact operational bottleneck identified in P1: `63.5%/89.3%` hotspot recall at only `11.6–19.2%` precision and `0.74–6.49` alerts/host/day).
- **Real-world value (operator decision):** Directly solves `Decision Problem #1` (pre-empting ASHRAE/redline threshold crossings at `1 h`/`6 h` lead times): gives operators an explicit, finite-sample-bounded miss-rate knob (`delta`) that quantifies expected daily pages per host (`alerts/host/day`) instead of an arbitrary quantile heuristic.
- **Feasibility (4 weeks):** **High** — operates directly over saved `D1`/`D2` monitoring `CQR` predictions and `val_cal`/`TEST` caches; hysteresis (`k`-of-`m`) + CRC calibration sweeps take minutes to compute (`<2 weeks` including ablations).
- **Required experiments, success & kill criteria:**
  - *Experiments:* Formulate monotone FNR / missed-crossing risk loss $L(\lambda)$ parameterized by conformal safety margin $\lambda$ and hysteresis `(k, m)` on `val_cal` (`D1` and `D2`, `+1h` & `+6h` horizons, aligned to operational ASHRAE `W05` / percentile thresholds `n=758–1,790` crossings). Sweep matched alert-budget Pareto curves (`0.25–4.0` alerts/host/day) vs `Persistence + margin`, `EWMA Trend`, `Fixed Quantile`, and naive rolling conformal (`kotla2026slip` comparator), reporting empirical risk vs nominal $\delta$ and cluster-bootstrap CIs across hosts.
  - *Success criteria:* Empirical test FNR `<= delta + O(1/n)` on chronological `TEST` (verifying bounded risk under weak/block calibration); at matched alert burden (`0.5–1.5` alerts/host/day D1, `1.0–3.0` D2), CRC+hysteresis raises precision `>=1.5x` or cuts false alerts `>=2x` at matched recall vs best Persistence/Trend baseline while dominating naive rolling conformal (`kotla2026slip`).
  - *Kill criteria:* CRC Pareto curve fails to beat Persistence+margin/Trend across operational alert budgets (`0.5–3.0` alerts/host/day), OR temporal residual dependence breaks calibrated FNR guarantees beyond acceptable tolerance (`>5` pts above nominal $\delta$) even under block/weighted calibration.
- **Main risk:** Low base crossing rate (`0.4–3%`) bounds absolute precision ceiling; residual autocorrelation (`kotla2026slip`) can break i.i.d. finite-sample CRC unless handled via weighted/blocked calibration windows and hysteresis.

---

### C3: Drift-Aware Adaptive Conformal Intervals (`ACI` / Rolling CQR) Across Load Regimes
- **One-sentence claim:** Adaptive Conformal Inference (`ACI`) and exponentially weighted rolling CQR recover nominal `90%` coverage under multi-week workload drift (`81.1%`/`85.3%` static planning) and `6 h` active-load regimes (`80.4%` D1 monitoring) without excessive interval inflation (`<= 1.16x`).
- **Closest prior work (verified):**
  1. `gibbs2021aci`: Introduces `ACI` (`alpha_t` online update) with long-run frequency guarantees under arbitrary shift on equity/macro streams; differs by lacking server active/idle load-regime diagnostics and multi-hour (`6 h`) workload-only planning evaluation.
  2. `zaffran2022acp`: Proposes parameter-free `AgACI` (expert aggregation over ACI learning rates) on electricity prices; omits data-center server thermal regimes and `7-day` rolling vs `ACI` comparison.
  3. `xu2023spci`: Uses residual quantile predictors (`SPCI`) for non-exchangeable multi-step series; differs by focusing on residual regression rather than hardware regime drift (`80.4% -> 90%`).
  4. `jensen2022ecqr`: Combines bootstrap ensembles + CQR (`EnCQR`) on energy time series; differs by using static ensemble calibration rather than online regime adaptation.
- **Absence evidence:** Applying `ACI`/`AgACI`/`SPCI` to data-center server thermal monitoring/planning returned zero matches across **7 distinct queries spanning 3 sources** plus **chaining**: OpenAlex (`Q08`, `Q09`), arXiv (`A02`, `A03`), `search_web` (`W03`), and chaining (`C_CHAIN_1`, `C_CHAIN_2`, `C_CHAIN_5`).
- **Novelty type & rating:** `replication at scale` / `new evaluation insight` — **`moderate`** (`ACI` and `AgACI` already exist as general time-series methods; `rolling_7d` already recovers `89.1–89.4%` in our P1 repo, so novelty hinges on demonstrating concrete `ACI`/regime-aware gains over simple `rolling_7d` in active `6 h` regimes).
- **Real-world value:** Supports `Decision Problem #4` (reliable `90%` planning/monitoring bands during multi-week drift and high-CPU bursts).
- **Feasibility (4 weeks):** **High** — directly benchmarks `ACI`/`AgACI`/`exp-weighted CQR` against our existing `rolling_7d` cache results.
- **Required experiments, success & kill criteria:**
  - *Experiments:* Compare `static CQR`, `rolling_7d`, `ACI (gamma sweep)`, `AgACI`, and `regime-conditional ACI` on D1/D2 planning (`n=76/60`) and `h=36` active-regime monitoring (`T`/`load` regimes).
  - *Success criteria:* Lifts `D1` active-regime `6 h` coverage (`80.4% -> >=88%`) AND outperforms `rolling_7d` via tighter average width (`<17.5 C` planning) or lower week-to-week coverage variance.
  - *Kill criteria:* `ACI`/`AgACI` fails to beat simple `rolling_7d` in either interval width or active-regime coverage (`>=88%`).
- **Main risk:** Crowded theoretical space (`gibbs2021aci`, `zaffran2022acp`, `xu2023spci`) makes a standalone `ACI` application feel incremental over our existing `rolling_7d` finding (`89.4%` D1 / `89.1%` D2).

---

### C4: Graceful Degradation Under Missing / Failed Server Sensors
- **One-sentence claim:** Feature-subset fallback ensembles paired with subset-specific conformal widening preserve valid `90%` forecast intervals and continuous node telemetry (`>90%` availability vs `"unknown"` UI stalls) when BMC fan, inlet, RAM, or DTS channels drop out.
- **Closest prior work (verified):**
  1. `islam2026cafeaqi`: Handles spatial coverage expansion and duplicate stations via trajectory weighting on AQI data, not structural BMC sensor channel dropout.
  2. `abdullah2026tlcqr`: Applies BPDB outage masking to simulated solar PV targets before training/calibration, without conformal interval widening across variable feature subsets.
  3. `skadron2004hotspot`: Explicitly notes microarchitectural sensor imprecision degrades DTM performance without proposing conformal missing-sensor uncertainty bounds.
- **Absence evidence:** Verified across OpenAlex (`Q20`), arXiv (`A04`), `search_web` (`W02`, `W07`), and chaining (`C_CHAIN_1`, `C_CHAIN_2`, `C_CHAIN_5`): prior server thermal studies assume complete telemetry vectors (`ilager2021thermal`, `zapater2016ge`) or discard incomplete traces (`ilager2023cloud`).
- **Novelty type & rating:** `system` — **`incremental`** (high engineering usefulness in `twin3d`, especially given `12–16%` D2 RAM/VM missingness, but subset imputation + fallback intervals are standard engineering unless tied to missingness-conditional conformal theory).
- **Real-world value:** Supports `Decision Problem #5` (continuous fleet monitoring despite dead/missing BMC sensors).
- **Feasibility:** **High** (synthetic masking sweep on `TEST`).
- **Required experiments, success & kill criteria:**
  - *Success:* Preserve `>=95%` availability with `<0.3 C` MAE degradation and `88–92%` coverage under `20–50%` sensor channel dropout vs zero/mean imputation and naive full-model fallback.
  - *Kill:* Last-value carry-forward + baseline `S2` (no-fan/no-inlet) model already matches accuracy and coverage within `0.15 C` and `2%` coverage.
- **Main risk:** Fails top-venue algorithmic novelty check on its own (since `S1` without fan/power already showed `<0.0003 C` difference on D1!).

---

### C5: Calibrated Threshold-Exceedance Probabilities for Capacity Planning (`P(T >= W | load)`)
- **One-sentence claim:** Conformal predictive distributions over multi-quantile gradient boosted models map workload-only scenarios (`CPU_Load`) to calibrated thermal exceedance probabilities $P(T \ge W \mid \text{load})$ (`ECE < 0.03`), replacing uninformatively wide (`18.4–19.1 C`) planning intervals for risk-aware capacity sizing.
- **Closest prior work (verified):**
  1. `islam2026cafeaqi`: Predicts next-day exceedance probability `P(AQI >= 151)` (`AUROC 0.982`, `F1 0.908`) with risk-conditional conformal intervals, using full pollutant history rather than no-history workload-only capacity planning.
  2. `li2026capacity`: Evaluates millisecond AI surrogates for data-center thermal capacity planning against CFD without outputting calibrated probabilistic exceedance curves (`ECE`/`Brier`).
  3. `sarkar2025surrogate`: Predicts deterministic 3D CFD temperature heatmaps for HVAC/workload placement without calibrated exceedance probabilities.
- **Absence evidence:** No conformal exceedance probability (`ECE`/`Brier`) study for workload-only data-center capacity planning appeared across **6 queries spanning 3 sources** + **chaining**: OpenAlex (`Q11`, `Q19`), arXiv (`A05`, `A10`), `search_web` (`W01`, `W05`), and chaining (`C_CHAIN_1`, `C_CHAIN_4`).
- **Novelty type & rating:** `new problem formulation` — **`moderate`** (high practical value because deterministic `18–19 C` planning intervals are too wide for capacity thresholds, though `~5 C` irreducible planning residual noise limits probability sharpness).
- **Real-world value:** Supports `Decision Problem #4` (answering "what fraction of hours will rack/host exceed `W` at `70%` load?").
- **Feasibility:** **Medium-High** (requires multi-quantile grid retraining + Venn-Abers / conformal predictive calibration).
- **Required experiments, success & kill criteria:**
  - *Success:* Achieve `ECE <= 0.03` on chronological `TEST` AND beat empirical `10%`-load-bin exceedance lookup on Brier skill score (`>= +5%`) and AUROC.
  - *Kill:* `ECE > 0.05` OR Brier score fails to beat empirical `10%`-load-bin exceedance lookup on `D1`/`D2`.
- **Main risk:** Our P1 synthesis (`Status #4`) proved `S2` beats `10%-load-bin mean` by only `11.1%` (`~5.0 C` irreducible error); raw load-bin exceedance histograms may already match calibrated ML probabilities!

---

### C6: Leakage-Aware Server Thermal Benchmark & Evaluation Protocol
- **One-sentence claim:** Packaging chronological embargoed splits (`Split A`), server-grouped unseen-hardware splits (`Split B`), cross-cluster splits (`Split C`), `10-min` uniform-grid gap checks, and persistence/load-bin baselines exposes `17.6–18.5%` random k-fold planning leakage and establishes that short-horizon ML barely tracks persistence (`<0.02 C`).
- **Closest prior work (verified):**
  1. `albelali2025leaks`: Quantifies sequence-before-split leakage (`up to 20.5%` RMSE inflation under 10-fold CV vs chronological splits) across generic LSTM benchmarks, without server-grouped hardware splits or persistence/workload-only regime separation.
  2. `inam2026leakagefree`: Audits admissibility lag leakage (`+0.679 R^2` inflation) and statistical baselines with split-conformal coverage on epidemiological count panels rather than DC thermal telemetry.
  3. `ardebili2021tcn`: Reports `0.98` random vs `0.74` causal F1 on Marconi thermal hazards, noting temporal non-stationarity without isolating persistence parity or planning vs monitoring regimes.
  4. `aksu2024gifteval`: Provides a non-leaking 23-dataset forecasting benchmark with statistical baselines, omitting hardware-grouped onboarding and data-center telemetry anomalies (`12–70%` gap error).
- **Absence evidence:** No leakage+persistence benchmark specifically auditing data-center server thermal regimes (`Split A/B/C` + persistence parity) appeared in OpenAlex (`Q01`, `Q16`, `Q17`), arXiv (`A07`), `search_web` (`W06`), or chaining (`C_CHAIN_1`, `C_CHAIN_2`, `C_CHAIN_5`).
- **Novelty type & rating:** `new evaluation insight` — **`moderate`** (`albelali2025leaks`, `inam2026leakagefree`, and `ardebili2021tcn` already establish temporal CV leakage in general forecasting and DC anomaly TCNs; strongest when shipped as the **rigorous evaluation backbone** supporting `C2` or `C1` rather than a standalone paper!).
- **Real-world value:** Prevents operators from deploying over-optimistic planning models tuned on `18%`-leaked random k-fold evaluations (`ilager2021thermal`, `zapater2016ge`).
- **Feasibility:** **High** (already executed in repo; packaging takes `<1 week`).
- **Required experiments, success & kill criteria:**
  - *Success:* Quantify identical `k-fold` vs chronological vs server-grouped leakage and persistence skill across BOTH Melbourne (`D1/D2`) and at least 1 external trace (`M100` or `Summit`).
  - *Kill:* External trace fails to exhibit persistence parity or temporal split gap, reducing findings to single-trace dataset artifacts.
- **Main risk:** Standalone benchmark/negative-evaluation papers without a constructive algorithmic fix face venue novelty pushback (`incremental` if single-site only).

---

### C7: External Validation on Open Tier-0 Supercomputer Traces (`M100 ExaData` / `OLCF Summit`)
- **One-sentence claim:** Evaluating our monitoring/planning/conformal pipeline on `M100 ExaData` (`borghesi2023m100`) and/or `OLCF Summit` (`shin2022summitdata`) tests whether persistence parity, random k-fold leakage, conformal drift, and CRC hotspot alerting generalize across liquid- and air-cooled HPC clusters outside Melbourne.
- **Closest prior work (verified):**
  1. `borghesi2023m100`: Publishes `49.9 TB` Marconi100 EXAMON telemetry with an example `80/20` anomaly pipeline, lacking conformal intervals, persistence baselines, or cross-cluster transfer.
  2. `ngwerume2026closedloop`: Validates a linear RC + deadband cooling power model on Marconi100 (`15-min` downsampled, `7-day` initialization), without server CPU hotspot alerting or conformal coverage.
  3. `brewer2024summitdt` & `shin2022summitdata`: Release OLCF Summit telemetry (`shin2022summitdata`) and validate Modelica Facility Digital Twins on Frontier (`brewer2024summitdt`, `jadhav2026dt`) without statistical conformal alerting or few-shot host onboarding.
- **Absence evidence:** Verified across OpenAlex (`Q12`, `Q13`, `Q14`), arXiv (`A09`), `search_web` (`W04`), and chaining (`C_CHAIN_4`, `C_CHAIN_5`): zero studies benchmark `CRC`, `ACI`, or persistence-calibrated conformal thermal forecasting across both `Melbourne` and `M100`/`Summit`.
- **Novelty type & rating:** `replication at scale` — **`moderate` as validation multiplier, `incremental` alone** (vital for elevating `C2` or `C1` from single-site Melbourne to multi-facility generalization, weak as an unmotivated standalone port).
- **Real-world value:** Proves cross-facility transferability across cloud (`Melbourne`) and Tier-0 liquid/hybrid HPC (`M100`/`Summit`).
- **Feasibility:** **Medium** within 4 weeks (schema harmonization & sampling-grid ETL for 1-month Summit/M100 node subset).
- **Required experiments, success & kill criteria:**
  - *Success:* Reproduce key evaluation (`CRC` Pareto dominance over persistence for `C2`, or shrinkage onboarding + conformal recovery for `C1`) on an external subset (`>=50` nodes, `>=14` days).
  - *Kill:* Public subset lacks synchronized node CPU temp + CPU load columns at usable cadence (`<=10 min`) or requires `>2` weeks purely for TB-scale decompression.
- **Main risk:** `49.9 TB` M100 archive engineering overhead; mitigate by using `shin2022summitdata` (`10-sec`/`1-min` pre-sampled sub-datasets on OSTI/GitHub `at-aaims/summit_power_and_thermal_data`).

---

### C8: Online Adaptive CQR for 6 h Monitoring & Active-Load Regime (Merged into C3)
- **One-sentence claim:** Regime-conditional `ACI` restores `6 h` (`h=36`) monitoring coverage specifically inside active-load regimes (`80.4% -> ~90%` on D1).
- **Closest prior work (verified):** `gibbs2021aci` (`ACI`), `zaffran2022acp` (`AgACI`), `xu2023spci` (`SPCI`).
- **Novelty type & rating:** `replication at scale` — **`incremental`** (parameter conditioning on top of `gibbs2021aci` / subsumed completely by `C3`).
- **Real-world value / Feasibility:** High for `6 h` monitoring reliability; High feasibility (`<1 week` on saved `D1/D2` `h=36` caches).
- **Success / Kill criteria:** *Success:* Active-regime coverage `>=88%` with `<=1.15x` width over `rolling_7d`; *Kill:* Fails `88%` active coverage or loses to unweighted `rolling_7d`.
- **Main risk:** Too narrow/incremental as an independent claim; fold cleanly into `C3` or as secondary table under `C2`.

---

### C9: Host Thermal Fingerprinting via 1–6 h Baseline-Load Residual Shrinkage (Merged into C1)
- **One-sentence claim:** Estimating a per-host thermal intercept from `1–6 h` initial traces with hierarchical shrinkage lowers unseen-server planning MAE toward `~3.8 C`.
- **Closest prior work (verified):** `brannvall2023edge` (hierarchical RNN fine-tuning), `xu2020oneformany` (front/back-end split), `abdullah2026tlcqr` (`1–3 month` target adaptation).
- **Novelty type & rating:** `new method` — **`incremental` alone** (`1–6 h` point offset only; becomes **`substantive`** when unified with conformal recalibration and cross-cluster shift in **`C1`**).
- **Real-world value / Feasibility:** Commissioning new servers (`#2/#3`); High feasibility.
- **Success / Kill criteria:** *Success:* Beats zero-shot Split B (`5.03 C`) and `C1->C2` (`6.85 C`); *Kill:* Fails to beat zero-shot on Split B `n=81`.
- **Main risk:** Entirely subsumed by `C1`.

---

### C10: Multi-Step Persistence-Filtered Alert Hysteresis (`k`-of-`m`) (Merged into C2)
- **One-sentence claim:** Requiring `k`-of-`m` consecutive upper conformal crossings suppresses single-step noise spikes (`15% -> <5%` clean-control FPR) at modest recall latency.
- **Closest prior work (verified):** `kotla2026slip` (shows un-filtered rolling conformal suffers `15.3%` FPR under autocorrelated residuals), `ardebili2021tcn` (TCN room hazard sequences), `angelopoulos2022crc` (`CRC`).
- **Novelty type & rating:** `new method` — **`incremental` standalone** (simple temporal debounce heuristic), **`essential mechanism` inside `C2`** (directly resolves `kotla2026slip` autocorrelation false alarms).
- **Real-world value / Feasibility:** Cuts operator alert fatigue; High feasibility (`<3 days`).
- **Success / Kill criteria:** *Success:* Cuts FPR/alert rate `>=2x` while losing `<=5` pts recall at matched alert budget; *Kill:* Drops recall `>10` pts on fast transients (`step_5C`).
- **Main risk:** Standalone novelty rejection unless embedded inside finite-sample `C2 CRC` framework.

---

## 2. Recommendation, Fallback & Killer Papers

### Recommended Top Claim: **C2 — Conformal Risk-Controlled Server Hotspot Alerting with Temporal Hysteresis (`C2 + C10` + `C6` evaluation rigor + `C7` external check if feasible)**
- **Why C2 wins:**
  1. **Strongest novelty + cleanest absence proof (`substantive`):** Zero verified prior works apply `Conformal Risk Control` (`angelopoulos2022crc`) to data-center thermal threshold alerting (`Q02, Q06, Q07, Q10, A01, A08, W01, W05, W07, C_CHAIN_1/2/4/5`).
  2. **Direct answer to a real failure in closest 2026 literature (`kotla2026slip`):** `kotla2026slip` proved naive rolling split conformal alerting yields `~0` precision/recall and `15.3%` FPR under autocorrelated residuals (`p < 0.001`), while `ardebili2021tcn` exposed causal split degradation (`0.98 -> 0.74` F1) without distribution-free false-alarm bounds. Formulating monotone miss-rate risk control + `k`-of-`m` hysteresis directly overcomes both documented failure modes.
  3. **Highest operator value & immediate 4-week execution:** Uses existing `D1`/`D2` caches (`n=758–1,790` real crossing events) to replace `11.6–19.2%` noisy precision (`0.74–6.49` alerts/host/day) with a calibrated miss-rate vs alert-burden Pareto curve (`<2 weeks` core run, leaving `2 weeks` for `C1` secondary study or `shin2022summitdata` external check).

### Recommended Fallback Claim: **C1 — Few-Shot Server Onboarding via Empirical-Bayes Shrinkage Offset & Local Conformal Recalibration (`C1 + C9`)**
- **Why C1 is the strongest fallback:** Clearly differentiated from `abdullah2026tlcqr` (`1–3 month` simulated solar PV fine-tuning without shrinkage) and `brannvall2023edge` (lab wind-tunnel RNN fine-tuning without conformal coverage), directly exploits our surprising P1 discovery (within-cluster raw `1–6 h` offsets hurt while cross-cluster `C1->C2` offsets halve error), and pairs naturally with `C2` if scoped into a unified paper ("Risk-Controlled Alerting and Few-Shot Onboarding for Predictive Thermal Twins").
- **Note on Evaluation Backbone (`C6`):** Keep leakage-free chronological + server-grouped splits and persistence/load-bin baselines (`ilager2021thermal`, `zapater2016ge`, `albelali2025leaks`, `inam2026leakagefree`) as the **methodological rigor contribution** supporting `C2`/`C1`, not as a standalone paper.

### Hedged Contributions Paragraph (Ready for Paper Draft)
> We present an empirical, leakage-aware framework for distribution-free hotspot early warning and rapid hardware onboarding in production server thermal telemetry. Across chronologically partitioned, server-grouped traces spanning two heterogeneous production clusters (`ilager2023cloud`), we first show that short-horizon (`10 min–6 h`) monitoring point forecasts track persistence (`T(t)`) within `<0.02 C`, while non-chronological `k`-fold evaluation (`ilager2021thermal`, `zapater2016ge`) inflates workload-only planning accuracy by `17.6–18.5%` (consistent with sequence-leakage findings in `albelali2025leaks`, `inam2026leakagefree`). To make predictive uncertainty operationally actionable under autocorrelated residuals (`kotla2026slip`), we formulate threshold-crossing alerting (`ardebili2021tcn`) via **Conformal Risk Control (`angelopoulos2022crc`) combined with temporal `k`-of-`m` hysteresis**, guaranteeing finite-sample miss-rate bounds while trading off alert burden (`alerts/host/day`) along a Pareto frontier against matched-rate persistence and trend baselines. Finally, for commissioning unseen server hardware under minimal telemetry budgets (`1–6 h`), we introduce an **Empirical-Bayes shrinkage residual offset paired with local conformal recalibration**, extending cross-site conformal transfer (`abdullah2026tlcqr`) to suppress within-cluster short-window over-correction while recovering target coverage across heterogeneous clusters.

### Killer Papers, Closest Threats & Candidates Failing Novelty Check
- **Closest Methodological Threats (Verified — must cite & outperform directly):**
  - `kotla2026slip` (2026): **Must-cite methodological warning** — shows rolling split conformal fails pre-incident alerting under residual autocorrelation (`15.3%` FPR); our `C2` design must explicitly defeat uncalibrated rolling conformal AND static persistence+margin.
  - `islam2026cafeaqi` (2026): Closest warning + risk-conditional conformal + persistence + leakage-aware framing (in AQI domain); differentiates cleanly via server telemetry + monotone `CRC` alert-budget Pareto sweeping vs separate classification head.
  - `abdullah2026tlcqr` (2026): Closest transfer + CQR paper (on `1–3 mo` simulated PV); differentiates `C1` via real server traces, `1–6 h` analytical shrinkage preventing within-cluster harm, and cross-cluster shift.
  - `ardebili2021tcn` (2021) & `ilager2021thermal` (2020): Closest domain thermal hazard / Melbourne cloud predictors (`ilager2021thermal` exposed random 10-fold CV without persistence; `ardebili2021tcn` exposed random-vs-causal F1 collapse without conformal risk bounds).
  - `gibbs2021aci` / `zaffran2022acp` / `xu2023spci`: Crowded time-series conformal baseline space making standalone **`C3`/`C8`** too incremental unless framed as a minor stabilization ablation.
- **Unverifiable Watchlist (6 Dropped Paywalled Elsevier Titles — institutional PDF check recommended before camera-ready):**
  - `ardebili2024hazardnet` (*HazardNet*, FGCS 2024, `10.1016/j.future.2024.01.031`) and `molan2024graafe` (*GRAAFE*, FGCS 2024, `10.1016/j.future.2024.06.032`) surfaced in `W07`/`W08` summaries as Tier-0 Marconi100 hazard/anomaly frameworks, alongside `wang2023twostage`, `lu2026modulardt`, `asgari2020graybox`, and `dowling2024reduced`. Because all 6 returned HTTP `403` without abstracts in OpenAlex, they were excluded from `references.bib` per verification protocol and flagged for institutional library check before journal submission.
- **Candidates Failing Standalone Novelty Check (Do NOT submit as primary claim):**
  - **`C4` (Graceful sensor dropout):** Incremental engineering (`S1` without fan/power already within `0.0003 C` of full feature set).
  - **`C8` (6h active-regime ACI) & `C3` standalone:** Crowded by `gibbs2021aci`, `zaffran2022acp`, `xu2023spci` and partly anticipated by existing `rolling_7d` results.
  - **`C9` (Host thermal fingerprinting standalone):** Subsumed into `C1`.
  - **`C10` (Alert hysteresis standalone):** Too simple as a standalone paper; fold directly into `C2`.
  - **`C6` & `C7` standalone:** Stronger as rigorous evaluation protocol (`C6`) and external validation (`C7` via `shin2022summitdata` / `borghesi2023m100`) backing `C2` + `C1`.
