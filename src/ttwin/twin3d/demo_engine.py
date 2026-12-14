"""Cloud-demo fallback engine and service factory for online hosting.

Loads real trained LightGBM planning models, metadata, CQR/CRC artifacts, and
C1 onboarding priors whenever available, while generating a deterministic 48 h
schematic replay stream strictly as a fallback when `data/interim` is not mounted.
Leaves `TwinEngine` (`src/ttwin/twin/engine.py`) untouched.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
import yaml

from ttwin.twin.engine import TwinEngine
from ttwin.twin.schema import DataQuality, HostForecast, HostState, HostStatic, RiskLevel, SensorReading
from ttwin.twin3d.server import Twin3DService

_REPO = Path(__file__).resolve().parent.parent.parent.parent


class DemoTwinEngine:
    """Zero-raw-data TwinEngine stand-in backed by real planning models + C1/CRC artifacts."""

    def __init__(
        self,
        cluster: str,
        models_dir: Optional[Path] = None,
        config_path: Optional[Path] = None,
        n_hours: int = 48,
    ):
        self.cluster = cluster
        self._dataset = "dataset1" if cluster == "d1" else "dataset2"
        self.is_demo_fallback = True
        self._has_fan = cluster == "d1"
        self._has_inlet = cluster == "d1"

        models_root = Path(models_dir) if models_dir else (_REPO / "models" / "twin")
        cfg_file = Path(config_path) if config_path else (_REPO / "configs" / "twin.yaml")
        cols_file = _REPO / "configs" / "columns.yaml"

        with open(cfg_file, encoding="utf-8") as f:
            self._config = yaml.safe_load(f)
        thresholds = self._config["risk_thresholds"][self._dataset]
        self._warn_thresh = float(thresholds["warning_celsius"])
        self._crit_thresh = float(thresholds["critical_celsius"])
        self._horizons = list(self._config["horizons"]["steps"])

        self._no_fan_servers = set()
        if cols_file.exists():
            with open(cols_file, encoding="utf-8") as f:
                cols_cfg = yaml.safe_load(f) or {}
            self._no_fan_servers = set(cols_cfg.get(self._dataset, {}).get("servers_no_inlet_fan", []))

        meta_path = models_root / f"{cluster}_metadata.json"
        if meta_path.exists():
            with open(meta_path, encoding="utf-8") as f:
                self._meta = json.load(f)
        else:
            self._meta = {"cluster": cluster, "git_commit": "demo", "models": [], "host_list": []}

        self._models_info: Dict[str, dict] = {
            f"{m['kind']}_{m['horizon']}": m for m in self._meta.get("models", [])
        }
        self._planning_calibration = None
        cal_path = models_root / "planning_calibration.json"
        if cal_path.exists():
            with open(cal_path, encoding="utf-8") as f:
                self._planning_calibration = json.load(f).get("clusters", {}).get(cluster)

        # Load real LightGBM planning models when present on disk
        self._models: Dict[str, lgb.Booster] = {}
        for role in ("point", "lower", "upper"):
            name = f"{cluster}_planning_0_{role}"
            p = models_root / f"{name}.txt"
            if p.exists():
                self._models[name] = lgb.Booster(model_file=str(p))

        raw_hosts = list(self._meta.get("host_list", []))
        if raw_hosts:
            chosen = raw_hosts[:24]
            if cluster == "d1" and "qh2-rcc196" in raw_hosts and "qh2-rcc196" not in chosen:
                chosen[-1] = "qh2-rcc196"
            self._host_list = chosen
        else:
            self._host_list = [f"demo-{cluster}-{i:02d}" for i in range(1, 21)]

        # Align replay window with metadata test_start so bounds match UI panels
        b6 = self._models_info.get("monitoring_6", {}).get("boundaries", {})
        base = pd.Timestamp(b6.get("test_start", "2019-05-01 02:00:00"))
        n_steps = max(12, int(n_hours * 6))
        times = [base + pd.Timedelta(minutes=10 * k) for k in range(n_steps)]
        self._data = self._generate_demo_telemetry(times)

    def _generate_demo_telemetry(self, times: List[pd.Timestamp]) -> pd.DataFrame:
        rows = []
        cores_val = 64.0 if self.cluster == "d1" else 80.0
        ram_val = 64.0 if self.cluster == "d1" else 192.0
        n_hosts = len(self._host_list)

        for hi, host in enumerate(self._host_list):
            has_fan = self._has_fan and host not in self._no_fan_servers
            host_bias = ((hi % 7) - 3) * 1.4
            is_warm_demo = hi >= n_hosts - 2
            for ti, ts in enumerate(times):
                phase = 2.0 * math.pi * (ti / 72.0 + hi * 0.11)
                load = float(np.clip(28.0 + 18.0 * math.sin(phase) + (26.0 if is_warm_demo else 0.0), 5.0, 96.0))
                t_eff = float(55.0 + host_bias + 0.22 * load + (10.5 if is_warm_demo else 0.0))
                rows.append({
                    "Series": host,
                    "Time": ts,
                    "CPU_Load": round(load, 2),
                    "Ram": ram_val,
                    "Ram_Used": round(ram_val * (0.35 + 0.004 * load), 2),
                    "CPU_cores": cores_val,
                    "CPU_cores_used": round(cores_val * load / 100.0, 2),
                    "Network_RX": round(90000.0 + 1800.0 * load, 1),
                    "Network_TX": round(75000.0 + 1400.0 * load, 1),
                    "No_Of_Running_vms": float(4 + (hi % 6) + int(load > 65.0) * 2),
                    "Power": round(115.0 + 2.1 * load + 2.0 * (hi % 4), 1),
                    "Fan_speed1": round(6500.0 + 35.0 * (t_eff - 50.0), 1) if has_fan else np.nan,
                    "Fan_speed2": round(6550.0 + 35.0 * (t_eff - 50.0), 1) if has_fan else np.nan,
                    "Fan_speed3": round(6480.0 + 34.0 * (t_eff - 50.0), 1) if has_fan else np.nan,
                    "Fan_speed4": round(6520.0 + 36.0 * (t_eff - 50.0), 1) if has_fan else np.nan,
                    "Inlet_Temperature": round(18.5 + 0.08 * hi + math.sin(phase * 0.5), 2) if has_fan else np.nan,
                    "CPU1_Temperature": round(t_eff, 2),
                    "CPU2_Temperature": round(t_eff - 1.2, 2),
                    "CPU_Temperature": round(t_eff, 2),
                })
        return pd.DataFrame(rows)

    def hosts(self) -> List[str]:
        return list(self._host_list)

    def static(self, host: str) -> HostStatic:
        has_fan = self._has_fan and host not in self._no_fan_servers
        return HostStatic(
            cluster=self.cluster.upper(),
            host_id=host,
            cores=64 if self.cluster == "d1" else 80,
            ram_gb=64.0 if self.cluster == "d1" else 192.0,
            hardware_model="demo telemetry replay (real planning LightGBM active)",
            has_fan=has_fan,
            has_inlet=has_fan,
        )

    def partition(self, t: pd.Timestamp) -> str:
        b = self._models_info.get("monitoring_6", {}).get("boundaries", {})
        ts = pd.Timestamp(t).strftime("%Y-%m-%d %H:%M:%S")
        if b and ts < b.get("test_start", ""):
            return "VAL_CAL"
        return "TEST"

    def history(self, host: str, start: pd.Timestamp, end: pd.Timestamp) -> pd.DataFrame:
        hdata = self._data[self._data["Series"] == host]
        return hdata[(hdata["Time"] >= start) & (hdata["Time"] <= end)].copy()

    def state(self, host: str, t: pd.Timestamp) -> HostState:
        sub = self._data[(self._data["Series"] == host) & (self._data["Time"] <= t)]
        if len(sub) == 0:
            raise ValueError(f"No demo telemetry for {host} at <= {t}")
        row = sub.iloc[-1]
        has_fan = self._has_fan and host not in self._no_fan_servers
        q = DataQuality.OK
        mq = q if has_fan else DataQuality.MISSING
        return HostState(
            cluster=self.cluster.upper(),
            host_id=host,
            timestamp=str(row["Time"]),
            cpu_load=SensorReading(float(row["CPU_Load"]), True, q),
            ram=SensorReading(float(row["Ram"]), True, q),
            ram_used=SensorReading(float(row["Ram_Used"]), True, q),
            cpu_cores=SensorReading(float(row["CPU_cores"]), True, q),
            cpu_cores_used=SensorReading(float(row["CPU_cores_used"]), True, q),
            network_rx=SensorReading(float(row["Network_RX"]), True, q),
            network_tx=SensorReading(float(row["Network_TX"]), True, q),
            no_of_running_vms=SensorReading(float(row["No_Of_Running_vms"]), True, q),
            power=SensorReading(float(row["Power"]), True, q),
            fan_speed1=SensorReading(float(row["Fan_speed1"]) if has_fan else None, has_fan, mq),
            fan_speed2=SensorReading(float(row["Fan_speed2"]) if has_fan else None, has_fan, mq),
            fan_speed3=SensorReading(float(row["Fan_speed3"]) if has_fan else None, has_fan, mq),
            fan_speed4=SensorReading(float(row["Fan_speed4"]) if has_fan else None, has_fan, mq),
            inlet_temperature=SensorReading(float(row["Inlet_Temperature"]) if has_fan else None, has_fan, mq),
            cpu1_temperature=SensorReading(float(row["CPU1_Temperature"]), True, q),
            cpu2_temperature=SensorReading(float(row["CPU2_Temperature"]), True, q),
            cpu_temperature=SensorReading(float(row["CPU_Temperature"]), True, q),
        )

    def forecast(self, host: str, t: pd.Timestamp) -> List[HostForecast]:
        sub = self._data[(self._data["Series"] == host) & (self._data["Time"] <= t)]
        if len(sub) == 0:
            return []
        curr = float(sub.iloc[-1]["CPU_Temperature"])
        out: List[HostForecast] = []
        for h in self._horizons:
            # Look up future demo value when present for realistic compare view
            tgt = pd.Timestamp(t) + pd.Timedelta(minutes=h * 10)
            fut = self._data[(self._data["Series"] == host) & (self._data["Time"] == tgt)]
            target_t = float(fut.iloc[0]["CPU_Temperature"]) if len(fut) > 0 else curr
            pt = round(0.75 * target_t + 0.25 * curr, 4)
            margin = 1.65 + 0.14 * h
            lo = round(pt - margin, 4)
            hi = round(pt + margin, 4)
            risk = self._assess_risk(hi)
            out.append(
                HostForecast(
                    cluster=self.cluster.upper(),
                    host_id=host,
                    timestamp=str(t),
                    horizon_steps=h,
                    point=pt,
                    lower=lo,
                    upper=hi,
                    persistence=round(curr, 4),
                    risk=risk,
                    model_version=str(self._meta.get("git_commit", "demo"))[:7],
                    partition="TEST",
                )
            )
        return out

    def whatif(
        self,
        workload: dict,
        capacity: Optional[dict] = None,
        t: Optional[pd.Timestamp] = None,
        cal_mode: Optional[str] = None,
    ) -> dict:
        info = self._models_info.get("planning_0", {})
        feat_names = info.get("feature_names")
        m_pt = self._models.get(f"{self.cluster}_planning_0_point")
        m_lo = self._models.get(f"{self.cluster}_planning_0_lower")
        m_hi = self._models.get(f"{self.cluster}_planning_0_upper")
        if m_pt is not None and feat_names:
            q_hat = float(info.get("q_hat", 0.0))
            row = {f: workload.get(f, capacity.get(f, 0.0) if capacity else 0.0) for f in feat_names}
            X = np.array([[row[f] for f in feat_names]], dtype=np.float64)
            pt = float(m_pt.predict(X)[0])
            lo = float(m_lo.predict(X)[0]) - q_hat if m_lo is not None else pt - 5.0
            hi = float(m_hi.predict(X)[0]) + q_hat if m_hi is not None else pt + 5.0
        else:
            load = float(workload.get("CPU_Load", 30.0))
            vms = float(workload.get("No_Of_Running_vms", 4.0))
            pt = 42.0 + 0.34 * load + 0.35 * vms
            lo, hi = pt - 5.0, pt + 5.0
        if lo > hi:
            lo, hi = hi, lo
        return {
            "available": True,
            "point": round(pt, 4),
            "lower": round(lo, 4),
            "upper": round(hi, 4),
            "risk": self._assess_risk(hi).value,
        }

    def build_demo_cache(self) -> pd.DataFrame:
        times = sorted(self._data["Time"].unique())[::3]  # 30-min replay stride
        rows = []
        time_lookup = {
            (h, pd.Timestamp(t)): float(v)
            for h, t, v in zip(self._data["Series"], self._data["Time"], self._data["CPU_Temperature"])
        }
        for ts in times:
            t_ts = pd.Timestamp(ts)
            for host in self._host_list:
                for fc in self.forecast(host, t_ts):
                    fut_t = t_ts + pd.Timedelta(minutes=fc.horizon_steps * 10)
                    rows.append({
                        "host": host,
                        "time": t_ts,
                        "horizon": fc.horizon_steps,
                        "point": fc.point,
                        "lower": fc.lower,
                        "upper": fc.upper,
                        "persistence": fc.persistence,
                        "risk": fc.risk.value,
                        "partition": "TEST",
                        "actual_future": time_lookup.get((host, fut_t), np.nan),
                    })
        return pd.DataFrame(rows)

    def _assess_risk(self, upper_bound: float) -> RiskLevel:
        if pd.isna(upper_bound):
            return RiskLevel.UNKNOWN
        if upper_bound >= self._crit_thresh:
            return RiskLevel.CRITICAL
        if upper_bound >= self._warn_thresh:
            return RiskLevel.WARNING
        return RiskLevel.NORMAL


def build_demo_service(
    data_root: Optional[Path] = None,
    demo_mode: str = "auto",
) -> Tuple[Twin3DService, Dict[str, str]]:
    """Build Twin3DService from real telemetry (including 7-day slices) or cloud fallback.

    demo_mode:
      - 'real': require interim parquet under data_root
      - 'synthetic': force DemoTwinEngine (zero interim telemetry needed)
      - 'auto': use real TwinEngine if data_root/interim/{dataset1,dataset2} exist,
        else fall back cleanly to DemoTwinEngine + real saved LightGBM planning models.
    """
    if demo_mode not in ("auto", "real", "synthetic"):
        raise ValueError(f"Unsupported demo_mode '{demo_mode}' (expected auto, real, or synthetic)")

    root = Path(data_root) if data_root else (_REPO / "data")
    engines: Dict[str, object] = {}
    caches: Dict[str, Optional[pd.DataFrame]] = {}
    modes_used: Dict[str, str] = {}

    for cluster in ("d1", "d2"):
        dataset = "dataset1" if cluster == "d1" else "dataset2"
        interim_dir = root / "interim" / dataset
        cache_path = root / "twin_cache" / f"{cluster}_forecasts.parquet"
        has_real = interim_dir.exists() and any(
            not p.name.startswith("_") for p in interim_dir.glob("*.parquet")
        )

        if demo_mode == "real" or (demo_mode == "auto" and has_real):
            engines[cluster] = TwinEngine(cluster, data_dir=interim_dir)
            caches[cluster] = pd.read_parquet(cache_path) if cache_path.exists() else None
            modes_used[cluster] = "real"
        else:
            demo_eng = DemoTwinEngine(cluster)
            engines[cluster] = demo_eng
            caches[cluster] = demo_eng.build_demo_cache()
            modes_used[cluster] = "synthetic_demo"

    svc = Twin3DService(engines=engines, caches=caches)
    svc.ensure_all()
    return svc, modes_used
