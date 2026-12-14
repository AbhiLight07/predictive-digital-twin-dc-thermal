#!/usr/bin/env python3
"""Live viva onboarding script: samples machine workload & posts to POST /api/onboard."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import time
import urllib.request
from typing import Callable, Dict, List, Tuple


def _read_sample(simulate_offset: float, force_simulated: bool) -> Tuple[dict, str]:
    now = dt.datetime.now(dt.timezone.utc)
    cpu_load = 35.0
    ram_used = 16.0
    cores_used = 4.0
    source = "simulated_workload"

    if not force_simulated:
        try:
            import psutil  # type: ignore

            cpu_load = float(psutil.cpu_percent(interval=0.1))
            mem = psutil.virtual_memory()
            ram_used = round(mem.used / (1024**3), 2)
            n_cores = psutil.cpu_count(logical=True) or os.cpu_count() or 8
            cores_used = round(n_cores * cpu_load / 100.0, 2)
            source = "psutil_load"

            if hasattr(psutil, "sensors_temperatures"):
                temps = psutil.sensors_temperatures() or {}
                for entries in temps.values():
                    if entries and entries[0].current:
                        return {
                            "cpu_load": round(cpu_load, 2),
                            "cpu_temperature": round(float(entries[0].current), 2),
                            "cores_used": cores_used,
                            "ram_used": ram_used,
                            "vms": 4,
                            "hour": now.hour,
                            "weekday": now.weekday(),
                        }, "psutil_hw_sensor"
        except Exception:
            pass

    # Deterministic temperature proxy when hardware thermal sensor requires admin privileges
    temp = 46.0 + 0.34 * cpu_load + simulate_offset
    return {
        "cpu_load": round(cpu_load, 2),
        "cpu_temperature": round(temp, 2),
        "cores_used": cores_used,
        "ram_used": ram_used,
        "vms": 4,
        "hour": now.hour,
        "weekday": now.weekday(),
    }, f"{source}+sim_temp"


def collect_observations(
    samples: int = 6,
    interval_sec: float = 0.5,
    simulate_offset: float = 8.0,
    force_simulated: bool = False,
) -> Tuple[List[dict], str]:
    obs: List[dict] = []
    last_src = "simulated"
    for idx in range(samples):
        row, src = _read_sample(simulate_offset=simulate_offset, force_simulated=force_simulated)
        last_src = src
        obs.append(row)
        if idx + 1 < samples and interval_sec > 0:
            time.sleep(interval_sec)
    return obs, last_src


def submit_onboarding(
    base_url: str,
    cluster: str,
    observations: List[dict],
    post_fn: Callable[[str, dict], dict] | None = None,
) -> dict:
    payload = {
        "cluster": cluster,
        "observations": observations,
        "include_curve": True,
    }
    endpoint = base_url.rstrip("/") + "/api/onboard"
    if post_fn is not None:
        return post_fn("/api/onboard", payload)

    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        return json.loads(resp.read().decode("utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description="Live C1 server onboarding demo script.")
    parser.add_argument("--url", default="http://127.0.0.1:8000", help="Running Twin3D base URL")
    parser.add_argument("--cluster", default="d1", choices=("d1", "d2"), help="Source prior cluster")
    parser.add_argument("--samples", type=int, default=6, help="Number of telemetry samples to collect")
    parser.add_argument("--interval-sec", type=float, default=0.5, help="Delay between samples in seconds")
    parser.add_argument("--simulate-offset", type=float, default=10.0, help="Simulated thermal offset (degC) when OS sensor is unavailable")
    parser.add_argument("--simulate", action="store_true", help="Force synthetic telemetry instead of psutil")
    args = parser.parse_args()

    obs, src = collect_observations(
        samples=args.samples,
        interval_sec=args.interval_sec,
        simulate_offset=args.simulate_offset,
        force_simulated=args.simulate,
    )
    print(f"Collected {len(obs)} observations (source={src}). Sending to {args.url}/api/onboard ...")
    res = submit_onboarding(args.url, args.cluster, obs)

    print(
        f"Onboarded on {res['cluster'].upper()} prior | beta_hat={res['beta_hat']:+.2f} C | "
        f"w_shrink={res['w_shrink']:.3f} | q_hat={res['q_hat']:.2f} C | "
        f"z={res['fingerprint_zscore']:+.2f} | health={res['health_status']}"
    )
    curve = res.get("calibrated_curve", [])
    if curve:
        mid = next((c for c in curve if c["cpu_load"] == 50.0), curve[len(curve) // 2])
        print(f"Sample calibrated prediction @ {mid['cpu_load']}% CPU: {mid['point']} C [{mid['lower']}, {mid['upper']}]")


if __name__ == "__main__":
    main()
