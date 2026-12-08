"""Tests for P4 CRC alert-policy API endpoints, monotonicity, and offline UI controls."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest
from fastapi.testclient import TestClient

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO / "src"))

from ttwin.twin3d.server import Twin3DService, create_app  # noqa: E402
from tests.test_twin3d_api import _SyntheticEngine  # noqa: E402


@pytest.fixture()
def alert_client():
    engines = {"d1": _SyntheticEngine("d1"), "d2": _SyntheticEngine("d2")}
    svc = Twin3DService(engines=engines, caches={"d1": None, "d2": None})
    return TestClient(create_app(service=svc))


def test_alert_policy_endpoint_valid_and_invalid(alert_client):
    for cluster in ("d1", "d2"):
        for hz in (6, 36):
            r = alert_client.get(f"/api/alert-policy?cluster={cluster}&horizon={hz}")
            assert r.status_code == 200
            d = r.json()
            assert d["cluster"] == cluster
            assert d["horizon"] == hz
            assert d["verdict"] == "PARTIAL"
            assert "disabled" in d["hysteresis_status"]
            assert len(d["crc_cqr_1_1"]) >= 5
            assert len(d["persistence_crc"]) >= 5
            assert "aurc" in d and "crc_cqr_1_1" in d["aurc"]

    # h=1 and h=0 should be rejected cleanly with 400
    assert alert_client.get("/api/alert-policy?cluster=d1&horizon=1").status_code == 400
    assert alert_client.get("/api/alert-policy?cluster=d1&horizon=0").status_code == 400
    assert alert_client.get("/api/alert-policy?cluster=d9&horizon=6").status_code == 400


def test_alerts_fixed_backward_compat_and_crc_monotonicity(alert_client):
    t_str = "2019-05-01T02:00:00Z"

    # Legacy default mode="fixed" preserves exact response schema
    r_def = alert_client.get(f"/api/alerts?cluster=all&t={t_str}")
    assert r_def.status_code == 200
    d_def = r_def.json()
    assert set(d_def.keys()) == {"cluster", "time", "count", "alerts"}

    # Strict delta=0.05 (larger margin) must fire >= delta=0.40 alerts
    r_strict = alert_client.get(f"/api/alerts?cluster=d1&t={t_str}&mode=crc&delta=0.05")
    r_loose = alert_client.get(f"/api/alerts?cluster=d1&t={t_str}&mode=crc&delta=0.40")
    assert r_strict.status_code == 200 and r_loose.status_code == 200
    ds, dl = r_strict.json(), r_loose.json()
    assert ds["policy"]["mode"] == "crc"
    assert ds["policy"]["delta"] == pytest.approx(0.05)
    assert ds["count"] >= dl["count"]
    assert ds["policy"]["margins"]["d1"]["6"] >= dl["policy"]["margins"]["d1"]["6"]
    if ds["count"] > 0:
        assert "margin" in ds["alerts"][0] and "adj_upper" in ds["alerts"][0]

    # Validation checks
    assert alert_client.get(f"/api/alerts?cluster=d1&t={t_str}&mode=bogus").status_code == 400
    assert alert_client.get(f"/api/alerts?cluster=d1&t={t_str}&mode=crc&delta=0.005").status_code == 400
    assert alert_client.get(f"/api/alerts?cluster=d1&t={t_str}&mode=crc&delta=0.90").status_code == 400


def test_p4_frontend_controls_and_offline_invariant():
    web_dir = _REPO / "twin3d" / "web"
    html = (web_dir / "index.html").read_text(encoding="utf-8")
    api_js = (web_dir / "api.js").read_text(encoding="utf-8")
    panel_js = (web_dir / "ui" / "panel.js").read_text(encoding="utf-8")
    main_js = (web_dir / "main.js").read_text(encoding="utf-8")

    for dom_id in ("sel-alert-mode", "alert-delta", "alert-delta-val", "alert-policy-stats", "canvas-pareto"):
        assert dom_id in html, f"Missing DOM id {dom_id}"

    assert "/api/alert-policy" in api_js
    assert "updateAlertPolicy" in panel_js and "_drawParetoChart" in panel_js
    assert "onAlertPolicyChange" in main_js and "refreshAlertPolicy" in main_js

    # Verify P8 T1 honesty strings & policy fields
    assert "delta is the average share of hotspot <strong>episodes</strong> that may be missed, assuming the future resembles the calibration data" in html
    assert "static vs rolling calibration: guarantees degrade when workloads or seasons change (see weekly drift)" in html
    assert "thresholds are data-derived percentiles, not vendor limits" in html
    assert "(2/3) hysteresis disabled: failed in P3" in panel_js
    assert "Alerts per host per day" in panel_js
    assert "Step precision" in panel_js
    policy_block = panel_js.split("updateAlertPolicy(")[1].split("_drawParetoChart(")[0]
    assert "Number.isFinite" in policy_block
    assert "undefined" not in policy_block and "NaN" not in policy_block

    # Zero CDN / external URLs introduced
    for name, src in (("index.html", html), ("api.js", api_js), ("panel.js", panel_js), ("main.js", main_js)):
        assert "http://" not in src and "https://" not in src, f"External URL found in {name}"

    # Verify frozen P3 JSON sidecar loads cleanly with finite metrics
    pol = json.loads((_REPO / "models" / "twin" / "alert_policy_crc.json").read_text(encoding="utf-8"))
    assert pol["verdict"] == "PARTIAL"
    assert set(pol["clusters"].keys()) == {"d1", "d2"}
    for cl in ("d1", "d2"):
        for hz in ("6", "36"):
            for pt in pol["clusters"][cl]["horizons"][hz]["crc_cqr_1_1"]:
                assert pt["alerts_per_host_day"] is not None
                assert pt["step_precision"] is not None
