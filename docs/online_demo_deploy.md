# Online Web Demo & Live Viva Guide (`feat/online-web-demo`)

This branch adds a **zero-raw-data cloud demo mode** (`DemoTwinEngine`), a compact **7-day real-slice exporter** (`8.21 MB` compressed), and a **live laptop onboarding script** on top of the C1 API & Docker stack — keeping `main` and all frozen research benchmarks untouched.

---

## 1. Two Ways to Serve Online

### Option A — Instant Cloud Deploy (Render / Railway, Zero Data Upload)
Because Zenodo telemetry (`data/interim/`) is git-ignored, [`scripts/run_twin3d.py`](../scripts/run_twin3d.py) defaults to `--demo-mode auto`:
- On a cloud container (such as Render using [`render.yaml`](../render.yaml) + [`Dockerfile`](../Dockerfile)), `TTWIN_DEMO_MODE=auto` detects that `data/interim/` is absent and boots **`DemoTwinEngine`** ([`demo_engine.py`](../src/ttwin/twin3d/demo_engine.py)).
- **What is real vs. schematic in cloud fallback mode:**
  - **Real:** Saved LightGBM planning models (`models/twin/{d1,d2}_planning_0_*.txt`), real CRC alert-policy sidecar (`models/twin/alert_policy_crc.json`), real C1 shrinkage priors & fleet fingerprints (`models/twin/onboarding_priors_c1.json`), and real threshold percentiles (`configs/twin.yaml`).
  - **Schematic:** `48 h` of generated rack replay telemetry (`24` D1 hosts, `20` D2 hosts) so the 3D racks, snapshots, and time series stay interactive without uploading `>500 MB` traces.

**Deploy on Render:**
1. Push branch `feat/online-web-demo` to GitHub.
2. In Render Dashboard -> **New Blueprint Instance** (or **New Web Service -> Docker**), select branch **`feat/online-web-demo`**.
3. Render reads [`render.yaml`](../render.yaml), builds [`Dockerfile`](../Dockerfile), binds `$PORT`, and checks `/api/health`. *(Note: Docker build was syntax-checked; image build has not been executed locally.)*

### Option B — Full Real 7-Day Melbourne Slice (`8.21 MB` Total)
To serve genuine recorded Melbourne `TEST` data cleanly in low-RAM cloud disks or demos:

```powershell
# Export trailing 7 days (+24h lookback) into data/demo/ (git-ignored)
.\.venv\Scripts\python.exe scripts/build_demo_slice.py --days 7

# Run locally against the compact 8.21 MB slice
.\.venv\Scripts\python.exe scripts/run_twin3d.py --data-root data/demo --demo-mode real --host 127.0.0.1 --port 8000
```

Or in Docker with the slice mounted read-only:
```powershell
docker run --rm -p 8000:8000 -e TTWIN_DATA_ROOT=/app/data/demo -v "${PWD}/data/demo:/app/data/demo:ro" ttwin-c1:latest
```

---

## 2. Live Viva Demo Script (`POST /api/onboard`) & 3D Panel Hook

Run this while your local or cloud Twin3D URL is open to demonstrate **real-time C1 server onboarding** on live CPU telemetry (including an optional brief CPU load burst):

```powershell
.\.venv\Scripts\python.exe scripts/demo_onboard_laptop.py --url "http://127.0.0.1:8000" --cluster d1 --samples 6 --simulate-offset 10.0 --cpu-spike-sec 3
```

Then in the Twin3D right-hand **C1 Onboarding & Fingerprints** panel, select **`Latest live API / laptop`** and click **Calibrate** to pull `GET /api/onboard/latest`, render the calibrated `0–100%` CQR load curve, and project the live onboarded machine onto the 3D Ghost Server.

If OS thermal sensors require administrator access (common on Windows), the script uses live `psutil` CPU/RAM load + an explicit `+10.0°C` simulated thermal offset and prints the `source=...` tag transparently alongside the shrunk `beta_hat`, `q_hat`, `health_status`, and calibrated `0–100%` load curve.
