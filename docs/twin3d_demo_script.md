# 3D Predictive Digital Twin — 5-Minute Demo Script

Target runtime: **~5 minutes** (`python scripts/run_twin3d.py`). Keep the **Model Accuracy & Provenance** panel visible throughout.

---

## 0:00 – 0:45 | 1. Overview & Honesty Framing
- **State**: Default load on `All Clusters`, `Horizon = +1 hour (h=6)`, timeline anchored at common test start (`2019-05-25 03:50 UTC`).
- **Action**: Orbit slightly (`Overview` preset) to show both schematic rows (`C1-R1..R4` and `C2-R1..R3`).
- **What to say**:
  > "This is an offline, model-driven predictive digital twin of the University of Melbourne research cloud — 76 servers in Cluster 1 and 60 in Cluster 2. Notice the top banner: the dataset contains no floorplan, CRAC cooling units, or ambient weather, so this 42U rack arrangement is **schematic** and thresholds are data-derived percentiles, not vendor limits."
  > "All colours, halos, and predictions come live from our FastAPI server reading the saved LightGBM + CQR models — zero mock data."

## 0:45 – 1:40 | 2. Warning Server, Alerts & CRC Risk Dial
- **Action**: Scrub/jump to **`2019-05-27 16:20 UTC`** (high-alert window) -> inspect pulsing amber/red beacons -> under **Alert Policy (CRC Risk Dial)** switch `Fixed CQR (λ=0)` to **`CRC-CQR (1/1)`** and drag **Miss δ** from `0.30` → `0.10` while pointing at the **Pareto curve** -> click the top host in **Alerts**.
- **What to say**:
  > "Standard symmetric `Fixed-CQR` misses ~44–49% of Cluster 1 hotspot episodes because it calibrates point residuals rather than upper-tail crossings. Switching to episode-calibrated **Conformal Risk Control (`CRC-CQR`)** lets an operator dial the target episode miss budget `δ` directly against daily alert burden (`alerts/host/day`) along the empirical Pareto frontier, while transparently displaying our `PARTIAL` pre-registration badge."

## 1:40 – 2:15 | 3. Forecast Horizons & Uncertainty Halos
- **Action**: Switch **Horizon** `Now (h=0)` → `+10 min (h=1)` → `+1 hour (h=6)` → `+6 hours (h=36)`. Point at the translucent halos around slabs and the **Horizon fan** mini-chart in the inspector.
- **What to say**:
  > "When horizon increases from 10 minutes to 6 hours, glow switches to the causal forecast point, and each translucent halo expands proportionally to the calibrated CQR interval width (`w_ref`). As shown in the Accuracy panel, short horizons match persistence accuracy closely due to thermal inertia, while CQR gives empirically calibrated uncertainty bounds (~86–90% test coverage)."

## 2:15 – 3:05 | 4. Compare Mode — "The twin predicted this one hour ago"
- **Action**: Set **Horizon** back to `+1 hour (h=6)`, select `Cluster 1` camera, check **Compare**. Inspect Left vs Right viewports, the bottom stats overlay (`Frame MAE`, `% Inside CQR`, `Last 24h MAE`), then toggle **Error** overlay (`±3°C` diverging ramp) briefly.
- **What to say**:
  > "Compare mode is the core validation test. Both viewports share one camera. On the left is **observed reality** at time `t`; on the right is **what the twin predicted at `t - 1 hour` using strictly past telemetry**. Notice the stats box updates directly from `/api/compare` with exact frame and 24-hour MAE and empirical CQR coverage. Toggling Error highlights above/below deviations in blue/red without hiding misses."

## 3:05 – 4:10 | 5. C1 Few-Shot Onboarding, Thermal Fingerprints & Live Laptop Hook
- **Action**: Uncheck **Compare**. Scroll to **C1 Onboarding & Fingerprints**:
  1. Click a `hot_outlier` host in **Fleet 24h Thermal Fingerprints** to fly to that server (`Spearman ρ = 0.88` on D1).
  2. Switch source to **`Shifted rack bay (+8°C)`**, set burn-in to `6 h (36 obs)`, and click **Calibrate** — show the 3D Ghost server, shrunk offset `β`, weight `w`, blended CQR `q`, and green `0–100%` load curve.
  3. *(Optional live hardware wow-moment)* Run `python scripts/demo_onboard_laptop.py --cpu-spike-sec 3` in a terminal, switch source to **`Latest live API / laptop`**, and click **Calibrate**.
- **What to say**:
  > "When commissioning new hardware across clusters, 6 hours of **Empirical-Bayes shrinkage + local conformal recalibration** cuts error by 48–57% and restores ~90% CQR coverage without retraining a single tree, while fingerprinting chronic hot and cool outliers. We can even stream live CPU bursts from this laptop into `POST /api/onboard` and project its calibrated thermal curve in 3D."

## 4:10 – 4:45 | 6. Server Anatomy (D1 vs D2) & What-If Sliders
- **Action**: Select a D1 server (`qh2-rcc120`) and click **Inspect server** (glowing `CPU1`/`CPU2`, 4 fans capped at `12 rad/s`, inlet streaks). Click **Back to hall**, switch to **Cluster 2 (D2)** (`qh2-rcc201`), and click **Inspect server** (`no fan sensor` / `no inlet sensor`).
- **What to say**:
  > "In anatomy view, component mappings reflect real sensors — and equally important, **honesty about missing sensors**: Cluster 2 servers show grey static parts labelled **`no fan sensor`** and **`no inlet sensor`**, never animated from fabricated values."

## 4:45 – 5:00 | 7. Provenance Close & Two-Persona Q&A Backup
- **Action**: Click **Back to hall**, point to **Model Accuracy & Provenance** (`What the twin does not know`), and keep `streamlit run app/research_studio.py` ready in a second browser tab for Q&A.
- **What to say**:
  > "Every metric on screen—MAE vs persistence, CQR coverage, CRC cost, and model version—stays visible alongside what the twin does not know. And in Tab 2, our 10-stage **Research Studio** lets us audit raw vs cleaned rows, 17.6% random k-fold leakage, and 4-way conformal splits live during Q&A."
