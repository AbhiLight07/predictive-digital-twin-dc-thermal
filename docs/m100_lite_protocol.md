# Pre-Registration: P7 — M100-Lite Temperature-Only External Replication Protocol

- **Branch:** `feat/p7-m100-lite` (off `main` `f76c65a`)
- **Date Pre-Registered:** 2026-12-08
- **Status:** **PROTOCOL ONLY — Awaiting Advisor Review Before Execution**
- **Data Source Constraint:** Uses strictly the already cached partial archive `data/external/m100_probe/20-08.tar.part` (`2.508 GB`, `127` Parquet files from Zenodo record `7588815`, Marconi100 ExaData, August 2020; Borghesi et al., 2023). Zero additional downloads will be performed without human approval.

---

## 1. Gate 1 Relaxation Rationale & Scope

- **Why Gate 1 is Relaxed (`docs/p5_m100_gonogo.md`):** In P5, streaming `20-08.tar.part` confirmed `387` nodes (`p0_core0_temp`) and `364` nodes (`p1_core0_temp`) over `31.0` days (`2020-08-01` to `2020-08-31`) at `20.0 s` cadence, whereas `ganglia_pub` CPU load covered only `130` nodes—yielding only `27–41` overlapping nodes (`< 50` Gate 3 threshold). Because **short-term monitoring models (`S1`, `S4`-style) and CRC hotspot alerting operate strictly on temperature/IPMI history without requiring CPU load**, Gate 1 (synchronized CPU load) is deliberately relaxed for **M100-lite**.
- **Scope Boundary:** Replicates Melbourne **monitoring-regime forecasting, CQR regime coverage, random-vs-grouped leakage, and CRC alerting** on a second physical system (a liquid-cooled, GPU-heavy Tier-0 supercomputer). **No planning-regime (`S2`) or workload-feature claims are made on M100.**

---

## 2. Node Filtering, Signal Definition & Covariates

### (a) Node Set & Reproducible Sampling
- Consider all Marconi100 nodes having valid (`non-NaN`) dual-socket temperature coverage (`p0_core*_temp` and `p1_core*_temp` both present) in **`>= 90%`** of the `4,464` uniform 10-minute bins across the `31` days of August 2020.
- Draw a fixed-seed random sample (`seed = 42`) of `n = 150` qualifying nodes (`100–200` target). If `< 100` nodes qualify at `>= 90%`, report the exact qualifying count and evaluate on all qualifying nodes (`< 50` triggers review/inconclusive flag).

### (b) Effective CPU Temperature & Verified IPMI Core Sensors
- Resample raw `20 s` readings to regular 10-minute bins (`floor("10min")` mean per individual core sensor) on each node, then take the **maximum across all available core-temperature sensors** per node-bin (`max(p0_core*_temp, p1_core*_temp)`), mirroring Melbourne's `max(CPU1_Temperature, CPU2_Temperature)`.
- Exact core-temperature metric files verified inside `data/external/m100_probe/20-08.tar.part`:
  - **Socket 0 (`14` sensors):** `p0_core0_temp`, `p0_core1_temp`, `p0_core3_temp`, `p0_core5_temp`, `p0_core6_temp`, `p0_core7_temp`, `p0_core11_temp`, `p0_core13_temp`, `p0_core14_temp`, `p0_core16_temp`, `p0_core17_temp`, `p0_core20_temp`, `p0_core22_temp`, `p0_core23_temp`.
  - **Socket 1 (`17` sensors):** `p1_core0_temp`, `p1_core4_temp`, `p1_core5_temp`, `p1_core6_temp`, `p1_core8_temp`, `p1_core9_temp`, `p1_core10_temp`, `p1_core11_temp`, `p1_core12_temp`, `p1_core13_temp`, `p1_core14_temp`, `p1_core16_temp`, `p1_core18_temp`, `p1_core19_temp`, `p1_core20_temp`, `p1_core21_temp`, `p1_core23_temp`.

### (c) Grid Alignment & Gap Handling (Identical to Melbourne)
- Reindex each node onto the uniform 10-minute grid (`fill_missing_timestamps`, `NaN` on gaps; zero interpolation across gaps) prior to computing causal lags and targets. Use adapter `configs/m100_lite.yaml` without modifying Melbourne code paths (`src/ttwin/features.py`, `src/ttwin/splits.py`).

### (d) Extra Monitoring Covariates (E5 `S4`-Style Ablation Only)
- Verified `ipmi_pub` covariates available in `20-08.tar.part`: `ambient`, `fan0_0`, `fan0_1`, `fan1_1`, `fan2_0`, `fan2_1`, `fan3_0`, `fan3_1` (aggregated via row mean `Fan_speed_mean`), and `total_power`. Excluded from `S1` parity checks; evaluated only in E5.

---

## 3. Grouping & Split Definitions

### (e) Grouping Unit for Split B & Split C
- **Primary Plan (Rack Grouping):** Inspect the companion repository (`gitlab.com/ecs-lab/exadata`, `racks_spatial_distribution.md` cited in `docs/p5_m100_gonogo.md`) during ingestion. If a deterministic `(rack, x, y, node)` mapping table covers our node set, group Split B and Split C by **rack** and cite the exact file/commit source.
- **Fallback Plan (Node Grouping + Explicit Leakage Caveat):** If rack metadata is incomplete or inaccessible, group by **node**, explicitly stating in the data report and results that nodes sharing a physical rack share liquid-cooling loops and intake airflow, making node-grouped unseen generalization slightly optimistic relative to rack-grouped splits.

### (f) Temporal & Spatiotemporal Partitions
- **Split A (`70 / 10 / 20` chronological + `6 h` embargoes):** ~`21.7` days train, `6 h` gap, ~`3.1` days validation (`val_sel` / `val_cal` split for model early-stopping + conformal/CRC calibration), `6 h` gap, **~`6.2` days `TEST`** (**explicit caveat:** the chronological `TEST` span is only ~`6` days due to single-month archive availability, shorter than Melbourne's `5–8` weeks).
- **Split B:** 5-fold `GroupKFold` (`seed = 42`) grouped by rack (or node fallback).
- **Split C:** Strict spatiotemporal holdout combining unseen groups (`20%` held-out racks/nodes) with later chronological time.

---

## 4. Frozen Melbourne Settings & Test Experiments (`E1–E5`)

- **No Test Tuning:** All hyperparameters, LightGBM delta-target objective (`Delta_T = T(t+h) - T(t)`), symmetric pinball CQR (`alpha = 0.10`), horizons (`10 min` / `h=1`, `1 h` / `h=6`, `6 h` / `h=36`), 30-minute alerting stride, episode de-clustering (`gap = 6 h`), and finite-sample CRC (`B = 1`) match Melbourne verbatim.
- **Threshold `W`:** Empirical `90th` percentile of effective CPU temperature computed strictly on M100's **`train` partition** (data-derived cluster percentile, not a vendor or ASHRAE limit).
- **Alert Budget Caps (`D1 = 3.0`, `D2 = 5.0`):** Because M100 is liquid-cooled and `TEST` spans ~`6` days, compute normalized `AURC` at both `B_max = 3.0` (`D1` cap) and `B_max = 5.0` (`D2` cap), reporting the baseline crossing rate side by side so capacity differences are transparent.
- **Bootstrap Inference:** `B = 2,000` cluster-bootstrap resamples over **nodes** (`seed = 42`), supplemented by **day-block** bootstrap (`E1`) to account for the short 6-day `TEST` duration.
- **Single-Shot Experiments:**
  - `E1`: `Persistence (S0)` vs `S1` LightGBM at `10 min`, `1 h`, `6 h`.
  - `E2`: Constant-width split conformal vs `CQR` coverage overall and binned by temperature regime.
  - `E3`: Random `k`-fold vs grouped (`Split B`) `S1` evaluation on identical rows.
  - `E4`: Hotspot alerting benchmark (`CRC-CQR (1/1)`, `Rolling-CRC-CQR (1/1)`, `Persistence + CRC`, `EWMA Trend + CRC`, `Fixed-CQR`, `Naive Rolling Split-Conf`) at `delta in {0.05, 0.10, 0.20}` + Pareto sweep (`0.02..0.50`).
  - `E5`: `S4`-style ablation adding `ambient`, `Fan_speed_mean`, and `total_power` to `S1`.

---

## 5. Pre-Registered Replication Scorecard (`R1–R5`)

Any `(horizon, delta)` cell with **`< 30` test episodes** is marked **`inconclusive`**. Every Melbourne finding receives a structured verdict: `replicates` | `partly` | `does not replicate` | `not testable without load`.

| Criterion | Replication Target on M100-Lite | Mapping & Notes |
|---|---|---|
| **`R1` (Persistence Parity)** | Pooled `+1 h` `S1` skill vs `Persistence` within `+-3.0%` AND per-node 95% CI includes zero (or `|mean| < 3%`) | Tests whether liquid-cooled HPC telemetry exhibits the same short-horizon thermal inertia as Melbourne cloud servers |
| **`R2` (CQR Regime Coverage)** | Overall `CQR` coverage in `[0.85, 0.95]` AND constant-width under-covers by `>= 5` percentage points in at least one temperature regime bin | Tests whether heteroscedastic `CQR` beats fixed-width conformal under M100 thermal shifts |
| **`R3` (K-Fold Leakage Audit)** | Random `k`-fold understates `Split B` grouped MAE by `>= 5%` for `S1` (report exact observed percentage regardless) | Note: Melbourne `S1` under-statement was `0.24%` (vs `17.6%` in `S2`); checks whether `S1` leakage is similarly small or larger on liquid-cooled nodes |
| **`R4` (CRC Calibration)** | Episode `FNR <= delta + 0.05` in `>= 5/6` `(h, delta)` M100 cells (`>= 9/12` static / `>= 10/12` rolling when evaluated across 2 threshold/rack sub-regimes) | Evaluated once `n_test_episodes >= 30`; skips cells with `< 30` episodes as `inconclusive` |
| **`R5` (Descriptive Alert Burden)** | Report `alerts/host/day` and `AURC` at `delta = 0.10` (`CRC-CQR` vs `Persistence + CRC` and Pareto frontier) | Descriptive comparison only (no pass/fail threshold) |
