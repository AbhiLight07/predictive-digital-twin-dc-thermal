"""Contract tests for online web demo mode, 7-day slice exporter, and live onboard script."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO / "src"))
sys.path.insert(0, str(_REPO / "scripts"))

from build_demo_slice import export_demo_slice  # noqa: E402
from demo_onboard_laptop import collect_observations, submit_onboarding  # noqa: E402
from ttwin.twin3d.demo_engine import DemoTwinEngine, build_demo_service  # noqa: E402
from ttwin.twin3d.server import create_app  # noqa: E402


def test_demo_service_auto_fallback_and_endpoints(tmp_path):
    # Empty data_root triggers automatic fallback to synthetic_demo + real planning/CRC/C1 artifacts
    svc, modes = build_demo_service(data_root=tmp_path, demo_mode="auto")
    assert modes == {"d1": "synthetic_demo", "d2": "synthetic_demo"}

    client = TestClient(create_app(service=svc))
    h = client.get("/api/health")
    assert h.status_code == 200
    assert set(h.json()["clusters"].keys()) == {"d1", "d2"}

    meta = client.get("/api/meta").json()
    t_min = meta["clusters"]["d1"]["replay_range"]["min"]
    first_host = meta["clusters"]["d1"]["hosts"][0]["id"]
    t_cmp = (pd.Timestamp(t_min) + pd.Timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%SZ")

    assert client.get(f"/api/snapshot?cluster=d1&t={t_min}&horizon=6").status_code == 200
    assert client.get(f"/api/series?cluster=d1&host={first_host}&end={t_cmp}&horizon=6").status_code == 200
    assert client.get(f"/api/compare?cluster=d1&t={t_cmp}&horizon=6").status_code == 200
    assert client.get(f"/api/alerts?cluster=d1&t={t_min}&mode=crc&delta=0.10").status_code == 200
    assert client.get("/api/alert-policy?cluster=d1&horizon=6").status_code == 200
    assert client.get("/api/fingerprints?cluster=d1").json()["n_hosts"] == 81
    assert client.get("/api/onboard/latest").json()["available"] is False

    wi = client.post("/api/whatif", json={"cluster": "d1", "workload": {"cpu_load": 55.0}})
    assert wi.status_code == 200 and wi.json()["lower"] <= wi.json()["point"] <= wi.json()["upper"]

    r_m = client.get("/metrics")
    assert r_m.status_code == 200 and "ttwin_up 1" in r_m.text


def test_export_demo_slice_trims_to_trailing_days(tmp_path):
    src = tmp_path / "src"
    out = tmp_path / "out"
    (src / "twin_cache").mkdir(parents=True)
    times = pd.date_range("2020-01-01", periods=10 * 48, freq="30min")

    for cl, ds in (("d1", "dataset1"), ("d2", "dataset2")):
        (src / "interim" / ds).mkdir(parents=True)
        pd.DataFrame({
            "Series": ["h1"] * len(times),
            "Time": times,
            "CPU_Temperature": 55.0,
        }).to_parquet(src / "interim" / ds / "chunk_0.parquet", index=False)
        pd.DataFrame({
            "host": ["h1"] * len(times),
            "time": times,
            "horizon": [6] * len(times),
            "point": 55.0,
            "lower": 53.0,
            "upper": 57.0,
            "persistence": 55.0,
            "risk": "normal",
        }).to_parquet(src / "twin_cache" / f"{cl}_forecasts.parquet", index=False)

    summary = export_demo_slice(src, out, days=2, lookback_hours=12)
    assert summary["d1"]["cache_rows"] == 2 * 48 + 1
    assert summary["d1"]["interim_rows"] == int(2.5 * 48) + 1
    assert (out / "interim" / "dataset1" / "demo_slice.parquet").exists()
    assert (out / "twin_cache" / "d2_forecasts.parquet").exists()


def test_live_viva_script_against_demo_app(tmp_path):
    svc, _ = build_demo_service(data_root=tmp_path, demo_mode="synthetic")
    client = TestClient(create_app(service=svc))

    obs, src = collect_observations(samples=4, interval_sec=0.0, simulate_offset=12.0, force_simulated=True)
    assert len(obs) == 4
    assert "sim_temp" in src

    res = submit_onboarding(
        "http://testserver",
        "d1",
        obs,
        post_fn=lambda path, payload: client.post(path, json=payload).json(),
        label="live-viva-laptop",
    )
    assert res["cluster"] == "d1"
    assert res["label"] == "live-viva-laptop"
    assert res["n_observations"] == 4
    assert "beta_hat" in res and "health_status" in res
    assert len(res["calibrated_curve"]) == 11
    latest = client.get("/api/onboard/latest").json()
    assert latest["available"] is True
    assert latest["result"]["beta_hat"] == res["beta_hat"]
    assert latest["result"]["label"] == "live-viva-laptop"
