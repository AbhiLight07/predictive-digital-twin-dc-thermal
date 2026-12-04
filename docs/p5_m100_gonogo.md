# P5: M100 ExaData Go/No-Go Gate (`< 1 GB` Probe)

- **Date:** 2026-12-04
- **Rule Enforced:** Strictly `< 1 GB` downloaded without human approval ([probe_m100_gonogo.py](file:///d:/mainel5/scripts/probe_m100_gonogo.py), [probe_summary.json](file:///d:/mainel5/experiments/p5_m100_gonogo_20261204/probe_summary.json)).
- **Probe Target:** Zenodo record `7588815` (`M100 dataset 1`), archive `20-04.tar` (`201.01 MB`, `104` Parquet files), plus metadata inspection of Zenodo `7541722` (`time-aggregated anomaly detection`) and companion repo `gitlab.com/ecs-lab/exadata`.

---

## 1. Empirical Probe Findings (`20-04.tar`, `201.01 MB`)

1. **Sensors & Plugins Present in `20-04.tar`:**
   - Contains **only `plugin=ipmi_pub`** (`104` metric Parquet files): CPU core temperatures (`p0_core0..23_temp`, `p1_core0..23_temp`), GPU temps (`gpu{0,1,3,4}_{core,mem}_temp`), `ambient`, `dimm0..15_temp`, fans (`fan{0..3}_{0,1}`), and per-socket/total power (`p0_power`, `p1_power`, `total_power`).
   - Sample CPU sensor `p0_core0_temp`: `1,882,840` rows, `389` distinct nodes (`20.0 s` cadence in `gpu0_core_temp`, `980` nodes).
   - **Time Span:** `2020-04-01 07:19:40` to `2020-04-04 16:53:00` UTC (**`3.40 days`** only, `< 14` days).
   - **CPU Load Missing:** `ganglia_pub` (`cpu_user`, `cpu_system`, `cpu_idle`, etc.) is **absent** from `20-04.tar`.
2. **Alternative `< 1 GB` Archive Checked (`7541722` Metadata):**
   - Per-rack tarballs (`282.9–557.0 MB` per rack, `50` racks) contain **`15-minute` aggregated IPMI metrics only** (`> 10 min` resolution and no Ganglia CPU load), so single-rack downloads from `7541722` also fail Gates 1 & 2.
3. **Full Monthly Archives (`7588815` & `ecs-lab/exadata` Documentation):**
   - Official documentation (`documentation/plugins/ganglia.md` & `ipmi.md`) confirms `ganglia_pub` records `cpu_user`, `cpu_system`, `cpu_idle`, `cpu_wio` (`~1m 30s` cadence) and `ipmi_pub` records `p0_core*_temp` / `p1_core*_temp` (`20 s` cadence), alongside documented `(Rack, X, Y, Nodes)` rack layout (`racks_spatial_distribution.md`).
   - Every full monthly tarball in `7588815` (`20-03.tar = 2.85 GB`, `20-05.tar = 6.14 GB`, `20-08.tar = 3.57 GB`, `20-12.tar = 3.72 GB`) exceeds **`1 GB`**.

---

## 2. Go / No-Go Gate Table

| Gate | Requirement | Measured in `<1 GB` Probe (`20-04.tar`) | With Approved `>1 GB` Month (e.g., `20-08.tar`, `3.57 GB`) | Status |
|---|---|---|---|---|
| **1. Synchronized CPU temp + load** | Both columns present | `p0/p1_core*_temp` yes; `ganglia_pub` load **absent** | Documented (`ipmi_pub` + `ganglia_pub`) | **FAIL (probe) / UNVERIFIED in full month** |
| **2. Sampling cadence** | `<= 10 min` (`600 s`) | `20.0 s` (`ipmi_pub`) | `20 s` IPMI + `~90 s` Ganglia (`7541722` is `15 min`, excluded) | **PASS** |
| **3. Scale & duration** | `>= 50` nodes & `>= 14` days | `389–980` nodes, only **`3.40` days** | Full calendar month (`~28–31` days expected) | **FAIL (probe)** |
| **4. Prep effort** | `<= 2` weeks ETL | Standard Hive Parquet (`< 2` weeks) | Hive Parquet ETL + node join | **PASS** |

---

## 3. Verdict & Recommendation

- **Within `< 1 GB` Rule:** **`NO-GO`** — neither `20-04.tar` (`3.40` days, IPMI-only) nor the `15-min` rack-level anomaly archive (`7541722`) provides `>= 14` days of synchronized `<= 10 min` CPU temperature + CPU load.
- **Overall Gate Decision:** **`CONDITIONAL GO (Download Approval Needed)`** — external validation on M100 is technically feasible in `<= 2` weeks if the team approves downloading one full production month tarball (`> 1 GB`), specifically **`20-08.tar` (`3.57 GB`)** from Zenodo `7588815`, to verify `ganglia_pub` + `ipmi_pub` overlap before running the C2/C1 pipeline.
