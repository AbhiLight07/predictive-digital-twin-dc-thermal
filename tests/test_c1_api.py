"""Contract tests for C1 onboarding, thermal fingerprint, and Prometheus endpoints."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO / "src"))

from tests.test_twin3d_api import _SyntheticEngine  # noqa: E402
from ttwin.twin3d.server import OnboardObservation, Twin3DService, create_app  # noqa: E402


@pytest.fixture()
def c1_client():
    engines = {"d1": _SyntheticEngine("d1"), "d2": _SyntheticEngine("d2")}
    svc = Twin3DService(engines=engines, caches={"d1": None, "d2": None})
    return TestClient(create_app(service=svc))


def test_post_onboard_shrinkage_and_curve(c1_client):
    eng = _SyntheticEngine("d1")
    obs = []
    for k in range(36):
        load = 20.0 + (k % 10) * 5.0
        base = eng.whatif({"CPU_Load": load, "No_Of_Running_vms": 4.0})
        obs.append({
            "cpu_load": load,
            "cpu_temperature": float(base["point"]) + 14.0 + ((k % 3) - 1) * 0.4,
            "vms": 4,
            "hour": (10 + k // 6) % 24,
            "weekday": 2,
        })

    r = c1_client.post(
        "/api/onboard",
        json={"cluster": "d1", "observations": obs, "include_curve": True},
    )
    assert r.status_code == 200
    data = r.json()
    assert data["cluster"] == "d1"
    assert data["n_observations"] == 36
    assert 0.0 < data["w_shrink"] <= 1.0
    assert data["beta_hat"] > 5.0
    assert data["health_status"] in ("warm", "hot_outlier")
    assert len(data["calibrated_curve"]) == 11
    for pt in data["calibrated_curve"]:
        assert pt["lower"] <= pt["point"] <= pt["upper"]


def test_post_onboard_validation_and_missing_prior(c1_client, tmp_path):
    assert (
        c1_client.post("/api/onboard", json={"cluster": "d1", "observations": []}).status_code
        == 422
    )
    assert (
        c1_client.post(
            "/api/onboard",
            json={
                "cluster": "d1",
                "host": "unknown-host",
                "observations": [{"cpu_load": 25.0, "cpu_temperature": 55.0}],
            },
        ).status_code
        == 404
    )

    no_prior_svc = Twin3DService(
        engines={"d1": _SyntheticEngine("d1")},
        caches={"d1": None},
        onboarding_path=tmp_path / "missing_priors.json",
    )
    no_prior_client = TestClient(create_app(service=no_prior_svc))
    r_missing = no_prior_client.post(
        "/api/onboard",
        json={
            "cluster": "d1",
            "observations": [{"cpu_load": 25.0, "cpu_temperature": 55.0}],
        },
    )
    assert r_missing.status_code == 503
    with pytest.raises(ValidationError):
        OnboardObservation(cpu_load=30.0, cpu_temperature=float("nan"))


def test_get_fingerprints_d1_d2_and_invalid(c1_client):
    r1 = c1_client.get("/api/fingerprints?cluster=d1")
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["cluster"] == "d1"
    assert d1["n_hosts"] == 81
    assert len(d1["hosts"]) == 81
    assert d1["hosts"][0]["beta_hat"] >= d1["hosts"][-1]["beta_hat"]
    assert d1["summary_counts"] == {
        "hot_outlier": 3,
        "warm": 14,
        "normal": 51,
        "cool_outlier": 13,
    }

    r2 = c1_client.get("/api/fingerprints?cluster=d2")
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["cluster"] == "d2"
    assert d2["n_hosts"] == 59
    assert len(d2["hosts"]) == 59
    assert d2["summary_counts"] == {
        "hot_outlier": 0,
        "warm": 1,
        "normal": 50,
        "cool_outlier": 8,
    }

    assert c1_client.get("/api/fingerprints?cluster=d9").status_code == 400


def test_get_prometheus_metrics(c1_client):
    r = c1_client.get("/metrics")
    assert r.status_code == 200
    assert r.headers["content-type"].startswith("text/plain")
    body = r.text
    assert "ttwin_up 1" in body
    assert "ttwin_clusters_loaded 2" in body
    assert 'ttwin_host_temp_celsius{cluster="d1"' in body
    assert 'ttwin_alert_active{cluster="d1"' in body
    assert 'ttwin_fingerprint_offset_celsius{cluster="d1"' in body
    assert 'ttwin_fingerprint_offset_celsius{cluster="d2"' in body

    # Metric families in Prometheus 0.0.4 exposition must be contiguous (never interleaved)
    seen_finished: set[str] = set()
    active_family: str | None = None
    for line in body.splitlines():
        if not line or line.startswith("#"):
            continue
        name = line.split("{", 1)[0].split(" ", 1)[0]
        if name != active_family:
            assert name not in seen_finished, f"Metric family '{name}' appeared non-contiguously"
            if active_family is not None:
                seen_finished.add(active_family)
            active_family = name


def test_c1_3d_ui_onboarding_and_fingerprint_controls():
    web_dir = _REPO / "twin3d" / "web"
    html = (web_dir / "index.html").read_text(encoding="utf-8")
    api_js = (web_dir / "api.js").read_text(encoding="utf-8")
    panel_js = (web_dir / "ui" / "panel.js").read_text(encoding="utf-8")
    main_js = (web_dir / "main.js").read_text(encoding="utf-8")

    for dom_id in (
        "c1-section",
        "c1-fp-summary",
        "c1-fp-list",
        "sel-c1-source",
        "sel-c1-budget",
        "btn-c1-onboard",
        "c1-onboard-result",
        "canvas-c1-curve",
    ):
        assert dom_id in html, f"Missing C1 UI DOM id {dom_id}"

    assert "/api/fingerprints" in api_js
    assert "/api/onboard" in api_js
    assert "/api/onboard/latest" in api_js
    assert "updateFingerprints" in panel_js and "updateC1OnboardResult" in panel_js
    assert "refreshFingerprints" in main_js and "runC1Onboard" in main_js
    # Ensure duplicate alert-mode listener inside seedWhatIfFromHost was removed
    seed_block = panel_js.split("seedWhatIfFromHost(")[1].split("setMeta(")[0]
    assert "addEventListener" not in seed_block
