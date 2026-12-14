# C1 Product API & Docker Guide

This branch (**`feat/c1-product-api-docker`**) stacks cleanly on top of **`feat/c1-onboarding-math`** so the **FastAPI endpoints, Prometheus metrics, and container packaging** stay separate from the core math.

---

## 1. Stacked Branch Map & How to Inspect Each Layer

```
main (f76c65a — frozen baseline project, untouched)
 └── feat/c1-onboarding-math (shrinkage math, eval script, priors, first-principles math guide)
      └── feat/c1-product-api-docker (FastAPI onboarding/fingerprint/metrics endpoints + Docker)
```

Compare each concern cleanly in Git:
- Math diff only: `git diff main..feat/c1-onboarding-math`
- Web API + Docker diff only: `git diff feat/c1-onboarding-math..feat/c1-product-api-docker`

---

## 2. How the API Wraps the Math (1-to-1 Mapping)

Every endpoint in [`src/ttwin/twin3d/server.py`](file:///d:/mainel5/src/ttwin/twin3d/server.py) delegates directly to [`src/ttwin/onboarding/shrinkage.py`](file:///d:/mainel5/src/ttwin/onboarding/shrinkage.py) and [`models/twin/onboarding_priors_c1.json`](file:///d:/mainel5/models/twin/onboarding_priors_c1.json):

| HTTP Route | Service Method | Underlying Math / Data | What It Returns |
| :--- | :--- | :--- | :--- |
| `POST /api/onboard` | `Twin3DService.onboard_host` | `fit_eb_onboarding(..., mode="eb_adaptive")` + `apply_eb_onboarding(...)` | Shrunk offset `beta_hat`, shrinkage weight `w_shrink`, blended quantile `q_hat`, `health_status`, and calibrated `0–100%` CPU-load temperature curve |
| `GET /api/fingerprints?cluster=d1\|d2` | `Twin3DService.onboarding_fingerprints` | `onboarding_priors_c1.json` (`d1_within_24h` = 81 hosts, `c1_to_c2_24h` = 59 hosts) | Ranked server table sorted warmest-first + health counts (`hot_outlier`, `warm`, `normal`, `cool_outlier`) |
| `GET /metrics` | `Twin3DService.prometheus_metrics` | `_ClusterIndex` telemetry + `onboarding_priors_c1.json` | Prometheus gauges `ttwin_up`, `ttwin_clusters_loaded`, `ttwin_host_temp_celsius`, `ttwin_alert_active`, `ttwin_fingerprint_offset_celsius` |

> **Important modeling note:** `Twin3DService._predict_planning_raw` reads raw model quantiles (`point`, `lower`, `upper`) without double-counting the planning conformal quantile `q_hat_plan`, because `fit_eb_onboarding` computes conformal calibration cleanly from residuals. For multi-week deployments past day 7, refresh `q_hat` on a rolling window rather than freezing initial burn-in bounds.

---

## 3. Running Locally (PowerShell) & Trying the Endpoints

Start the local server:
```powershell
.\.venv\Scripts\python.exe scripts/run_twin3d.py --host 127.0.0.1 --port 8000 --no-browser
```

**Onboard a new server with a short telemetry batch (`POST /api/onboard`):**
```powershell
$body = @{
  cluster = "d1"
  include_curve = $true
  observations = @(
    @{ cpu_load = 35; cpu_temperature = 64.2; vms = 4; hour = 14; weekday = 2 },
    @{ cpu_load = 55; cpu_temperature = 71.0; vms = 6; hour = 15; weekday = 2 },
    @{ cpu_load = 75; cpu_temperature = 78.4; vms = 8; hour = 16; weekday = 2 }
  )
} | ConvertTo-Json -Depth 4

Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/api/onboard" -ContentType "application/json" -Body $body
```

**List ranked server thermal fingerprints (`GET /api/fingerprints`):**
```powershell
Invoke-RestMethod "http://127.0.0.1:8000/api/fingerprints?cluster=d1"
```

**Scrape Prometheus metrics (`GET /metrics`):**
```yaml
scrape_configs:
  - job_name: "predictive-digital-twin"
    metrics_path: "/metrics"
    static_configs:
      - targets: ["localhost:8000"]
```

---

## 4. Docker Packaging

[`Dockerfile`](file:///d:/mainel5/Dockerfile) + [`.dockerignore`](file:///d:/mainel5/.dockerignore) package the Python 3.11 FastAPI server, `src/`, `twin3d/`, `configs/`, and `models/twin/` while excluding data directories and logs (`data/raw`, `data/external`, `data/processed`, `experiments`, `reports`, `docs`). Because `TwinEngine` loads interim parquet telemetry from `data/interim/{dataset1,dataset2}` at startup, mount `data/interim` read-only at runtime. *(Note: the Docker image definition is committed and syntax-checked visually; image build has not been executed locally.)*

```powershell
docker build -t ttwin-c1:latest .
docker run --rm -p 8000:8000 -v "${PWD}/data/interim:/app/data/interim:ro" ttwin-c1:latest
```
