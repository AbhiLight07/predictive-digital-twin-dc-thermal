# Literature Review & Novelty Analysis Protocol (P2)

## 1. Research Questions (Mapped to Candidate Claims C1–C10)
1. **RQ-C1 (Few-shot onboarding calibration):** What prior methods combine hierarchical/shrinkage bias calibration with local conformal recalibration when onboarding new physical servers or heterogeneous hardware clusters for CPU temperature prediction?
2. **RQ-C2 (Risk-controlled hotspot alerting):** Has Conformal Risk Control (CRC) or distribution-free risk-bounded thresholding been applied to data-center server thermal threshold crossing / hotspot alerting under fixed or minimized alert budgets?
3. **RQ-C3 (Drift-aware adaptive conformal intervals):** How have Adaptive Conformal Inference (ACI), rolling conformal recalibration, and regime-conditional conformal methods been applied to non-stationary data-center thermal or workload-to-temperature prediction?
4. **RQ-C4 (Graceful sensor-dropout degradation):** What server thermal prediction methods maintain calibrated uncertainty and bounded error under structural or transient sensor dropouts (missing fans, inlet, RAM, or DTS sensors)?
5. **RQ-C5 (Calibrated exceedance probability):** Have conformal predictive distributions or calibrated quantile estimators been used to output exceedance probabilities $P(T \ge W \mid \text{load})$ for data-center what-if capacity planning?
6. **RQ-C6 (Leakage-aware thermal benchmark):** Do existing server/DC thermal benchmarks standardize chronological embargoed splits, server-grouped splits, uniform-grid gap alignment, and persistence/load-aware baselines?
7. **RQ-C7 (External validation traces):** Which public HPC/cloud thermal traces (e.g., Marconi100 ExaData, OLCF Summit, Melbourne research cloud) provide node-level CPU temperature + workload telemetry suitable for cross-site validation?
8. **RQ-C8 (Online adaptive 6 h monitoring CQR):** Prior work on online adaptive conformal intervals specifically for multi-hour (`6 h`) autoregressive thermal monitoring across load regimes.
9. **RQ-C9 (Host thermal fingerprinting):** Estimating per-server baseline thermal intercepts from short (`1–6 h`) initial traces with shrinkage.
10. **RQ-C10 (Alert hysteresis):** Multi-step (`k`-of-`m`) conformal alert filtering for reducing false alarms in server thermal monitoring.

## 2. Sources & Time Window
- **Primary Databases / APIs:** OpenAlex (indexing IEEE Xplore, ACM DL, Elsevier, Springer, MDPI, NeurIPS, ICML, ICLR, USENIX), arXiv (`export.arxiv.org` API + `arxiv.org/html` & `abs`), `search_web` (Google Scholar / IEEE / ACM / ASHRAE / OSTI / Zenodo), and direct `doi.org` resolution.
- **Time Window:** `2012–2026`, plus foundational pre-2012 work on conformal prediction, RC lumped-capacitance server thermal models, and ASHRAE TC 9.9 thermal guidelines.

## 3. Inclusion & Exclusion Criteria
- **Include:** Peer-reviewed journal/conference papers, arXiv preprints, technical standards (ASHRAE), and dataset papers covering: (a) server/rack/data-center CPU temperature prediction or RC thermal modeling; (b) cross-server, cold-start, or cross-cluster thermal transfer; (c) conformal prediction, CQR, ACI, or CRC for time series or alerting; (d) HPC/DC node anomaly/thermal hazard prediction; (e) time-series evaluation leakage / persistence baselines; (f) public DC/HPC thermal traces.
- **Exclude:** Pure CFD hardware/heatsink geometry studies without telemetry ML; papers without accessible bibliographic verification (`DOI`/`URL` fails to open); non-technical marketing blogs.

## 4. Seed & Extended Search Queries
1. Server/CPU temperature prediction in data centers using ML (`server temperature prediction`, `CPU temperature forecasting data center machine learning`).
2. Thermal hazard prediction in data centers (`thermal hazard prediction datacenter`, `hotspot prediction server`).
3. Data-center thermal digital twins (`data center digital twin thermal`, `predictive digital twin server temperature`).
4. Transfer learning / few-shot / cold-start thermal prediction for new servers (`transfer learning cold start server temperature prediction`, `few-shot thermal prediction data center`).
5. Conformal prediction uncertainty for time series and temperature (`conformalized quantile regression time series`, `conformal prediction temperature forecasting`).
6. Conformal risk control alerting and early warning (`conformal risk control alerting early warning`, `conformal risk control data center thermal`).
7. Adaptive conformal inference under distribution shift (`adaptive conformal inference distribution shift`, `online conformal prediction drift`).
8. HPC node anomaly/failure prediction with uncertainty (`HPC node temperature anomaly prediction uncertainty`, `supercomputer thermal prediction`).
9. Thermal-aware scheduling with prediction uncertainty (`thermal-aware scheduling prediction uncertainty`, `workload placement temperature probability`).
10. Public HPC/cloud thermal traces (`Marconi100 M100 ExaData node temperature`, `Summit supercomputer power thermal dataset`, `Melbourne research cloud thermal dataset`).
11. RC lumped thermal models for servers (`RC lumped thermal model server CPU`, `thermal RC network data center`).
12. Persistence baseline and time-series evaluation leakage (`time series forecasting persistence baseline`, `random k-fold leakage spatiotemporal evaluation`).
13. ASHRAE thermal guidelines (`ASHRAE TC 9.9 thermal guidelines data processing environments`).

## 5. Reading & Coding Sheet Schema (`docs/litreview/coding_sheet.csv`)
Each included paper is opened and coded strictly from opened text (`NOT-STATED` if absent; status in `{read-full, read-method, abstract-only}`):
`cite_key, status, authors, title, venue, year, doi_or_url, task, granularity, data_public, horizon, eval_split, persistence_baseline, unseen_server_or_transfer, cold_start_data_amount, uncertainty_and_coverage, alerting_or_decision_metric, planning_no_history, what_if_scenario, twin_or_viz, code_or_data_released, stated_limitations`.

## 6. Novelty Rubric & Absence-Claim Rule
- **Novelty Types:** `new problem formulation`, `new method`, `new evaluation insight`, `replication at scale`, `system`.
- **Novelty Ratings:**
  - `substantive`: distinct formulation/method/evaluation gap across all closest papers with clear operational advantage.
  - `moderate`: meaningful synthesis or domain-specific adaptation of known methods (e.g., CRC/ACI/shrinkage) with empirical validation where prior domain work omitted it.
  - `incremental`: minor tweak, standard baseline application, or already demonstrated in a close prior paper.
- **Killer-Paper Rule:** Any verified paper solving the exact candidate problem on the same/similar domain renders that candidate unpublishable as novel unless a concrete, testable gap remains.
- **Absence-Claim Rule:** Claiming no prior work exists for a candidate requires **at least 6 distinct queries across at least 3 sources** (`OpenAlex`, `arXiv`, `search_web`) plus backward/forward citation chaining from the 5 closest papers, citing exact query IDs from `docs/litreview/search_log.csv`.
