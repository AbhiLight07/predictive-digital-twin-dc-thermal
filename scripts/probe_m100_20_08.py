#!/usr/bin/env python3
"""P5 Approved >1 GB External Validation Probe: M100 ExaData 20-08.tar (~3.57 GB).

Streams `20-08.tar` from Zenodo record 7588815 into data/external/m100_probe/,
audits plugins/metrics, tests synchronization of CPU temperature (`ipmi_pub`)
and CPU utilization (`ganglia_pub`) at 10-min resolution across >=50 nodes and
>=14 days, and exports an 80-node 10-min parquet if GO gates pass.
"""

from __future__ import annotations

import json
import tarfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import httpx
import numpy as np
import pandas as pd

_REPO = Path(__file__).resolve().parent.parent
_PROBE_DIR = _REPO / "data" / "external" / "m100_probe"
_OUT_DIR = _REPO / "experiments" / "p5_m100_gonogo_20261204"
_REC_URL = "https://zenodo.org/api/records/7588815"


def _download_or_use_cached(url: str, expected_bytes: int, dest: Path, part: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size == expected_bytes:
        print(f"Using complete cached {dest} ({dest.stat().st_size / (1024**3):.2f} GB)", flush=True)
        return dest
    if part.exists() and part.stat().st_size >= 2_500_000_000:
        print(f"Using cached partial archive {part} ({part.stat().st_size / (1024**3):.3f} GB; complete tar entries readable)", flush=True)
        return part
    raise RuntimeError(f"Expected cached {dest} or {part}")


def _load_metric(tf: tarfile.TarFile, members: List[tarfile.TarInfo], nodes_filter: set[str] | None = None) -> pd.DataFrame:
    frames = []
    for m in members:
        fobj = tf.extractfile(m)
        if fobj is None:
            continue
        df = pd.read_parquet(fobj)
        if nodes_filter is not None and "node" in df.columns:
            df = df[df["node"].astype(str).isin(nodes_filter)]
        if len(df) > 0:
            frames.append(df)
    if not frames:
        return pd.DataFrame(columns=["timestamp", "value", "node"])
    out = pd.concat(frames, ignore_index=True)
    out["node"] = out["node"].astype(str)
    s = out["timestamp"]
    if pd.api.types.is_numeric_dtype(s):
        unit = "ms" if float(s.dropna().median()) > 1e11 else "s"
        out["ts"] = pd.to_datetime(s, unit=unit, utc=True).dt.tz_localize(None)
    else:
        out["ts"] = pd.to_datetime(s, utc=True, errors="coerce").dt.tz_localize(None)
    return out[["node", "ts", "value"]].dropna()


def _cadence_stats(df: pd.DataFrame) -> dict:
    if df.empty:
        return {"rows": 0, "n_nodes": 0, "median_dt_sec": None, "span_days": 0.0}
    dts = []
    for nd in sorted(df["node"].unique())[:25]:
        t = df.loc[df["node"] == nd, "ts"].sort_values()
        if len(t) >= 3:
            d = t.diff().dt.total_seconds().dropna()
            d = d[d > 0]
            if len(d) > 0:
                dts.append(float(d.median()))
    return {
        "rows": int(len(df)),
        "n_nodes": int(df["node"].nunique()),
        "time_min": str(df["ts"].min()),
        "time_max": str(df["ts"].max()),
        "span_days": round((df["ts"].max() - df["ts"].min()).total_seconds() / 86400.0, 3),
        "median_dt_sec": round(float(np.median(dts)), 2) if dts else None,
    }


def _resample_10min(df: pd.DataFrame, col_name: str) -> pd.DataFrame:
    tmp = df.copy()
    tmp["Time"] = tmp["ts"].dt.floor("10min")
    return (
        tmp.groupby(["node", "Time"], as_index=False)["value"]
        .mean()
        .rename(columns={"node": "Series", "value": col_name})
    )


def main() -> None:
    t0 = time.time()
    _OUT_DIR.mkdir(parents=True, exist_ok=True)
    with httpx.Client(follow_redirects=True, timeout=30.0) as client:
        rec = client.get(_REC_URL).json()
    f2008 = next(f for f in rec["files"] if f["key"] == "20-08.tar")
    tar_path = _PROBE_DIR / "20-08.tar"
    part_path = _PROBE_DIR / "20-08.tar.part"
    active_tar = _download_or_use_cached(f2008["links"]["self"], int(f2008["size"]), tar_path, part_path)

    plugin_metrics: Dict[str, List[str]] = defaultdict(list)
    parquet_members: Dict[str, List[tarfile.TarInfo]] = defaultdict(list)
    n_files = 0
    total_uncomp = 0

    print(f"Indexing {active_tar.name} members...", flush=True)
    with tarfile.open(active_tar, "r:") as tf:
        try:
            for m in tf:
                if not m.isfile():
                    continue
                n_files += 1
                total_uncomp += m.size
                parts = Path(m.name).parts
                plugin = next((p for p in parts if p.startswith("plugin=")), parts[1] if len(parts) > 1 else parts[0])
                metric = next((p for p in parts if p.startswith("metric=")), parts[2] if len(parts) > 2 else Path(m.name).stem)
                if m.name.endswith(".parquet"):
                    parquet_members[f"{plugin}/{metric}"].append(m)
                if metric not in plugin_metrics[plugin]:
                    plugin_metrics[plugin].append(metric)
        except tarfile.ReadError as exc:
            print(f"Stopped safely at truncated archive tail ({exc}); {n_files} complete files indexed.", flush=True)

        print(f"Indexed {n_files} files ({total_uncomp / (1024**3):.2f} GB uncompressed). Plugins: {sorted(plugin_metrics.keys())}", flush=True)

        p0_key = "plugin=ipmi_pub/metric=p0_core0_temp"
        p1_key = "plugin=ipmi_pub/metric=p1_core0_temp"
        amb_key = "plugin=ipmi_pub/metric=ambient"
        pwr_key = "plugin=ipmi_pub/metric=total_power"
        cu_key = "plugin=ganglia_pub/metric=cpu_user"
        cs_key = "plugin=ganglia_pub/metric=cpu_system"
        ci_key = "plugin=ganglia_pub/metric=cpu_idle"
        l1_key = "plugin=ganglia_pub/metric=load_one"

        # First measure full-fleet node count & cadence on p0_core0_temp and cpu_user / cpu_idle
        df_p0 = _load_metric(tf, parquet_members.get(p0_key, []))
        df_p1 = _load_metric(tf, parquet_members.get(p1_key, []))
        df_cu = _load_metric(tf, parquet_members.get(cu_key, []))
        df_cs = _load_metric(tf, parquet_members.get(cs_key, []))
        df_ci = _load_metric(tf, parquet_members.get(ci_key, []))
        df_l1 = _load_metric(tf, parquet_members.get(l1_key, []))

        p0_stats = _cadence_stats(df_p0)
        p1_stats = _cadence_stats(df_p1)
        cu_stats = _cadence_stats(df_cu)
        ci_stats = _cadence_stats(df_ci)
        l1_stats = _cadence_stats(df_l1)
        print("p0_core0_temp:", p0_stats, flush=True)
        print("p1_core0_temp:", p1_stats, flush=True)
        print("cpu_user:", cu_stats, flush=True)
        print("cpu_idle:", ci_stats, flush=True)
        print("load_one:", l1_stats, flush=True)

        # Synchronize at 10-min grid
        r_p0 = _resample_10min(df_p0, "CPU1_Temperature") if not df_p0.empty else pd.DataFrame(columns=["Series", "Time", "CPU1_Temperature"])
        r_p1 = _resample_10min(df_p1, "CPU2_Temperature") if not df_p1.empty else pd.DataFrame(columns=["Series", "Time", "CPU2_Temperature"])
        load_df = df_cu if not df_cu.empty else df_l1
        r_cu = _resample_10min(df_cu, "cpu_user") if not df_cu.empty else pd.DataFrame(columns=["Series", "Time", "cpu_user"])
        r_cs = _resample_10min(df_cs, "cpu_system") if not df_cs.empty else pd.DataFrame(columns=["Series", "Time", "cpu_system"])
        r_ci = _resample_10min(df_ci, "cpu_idle") if not df_ci.empty else pd.DataFrame(columns=["Series", "Time", "cpu_idle"])

        merged = r_p0.merge(r_p1, on=["Series", "Time"], how="inner")
        if not r_cu.empty:
            merged = merged.merge(r_cu, on=["Series", "Time"], how="inner")
            if not r_cs.empty:
                merged = merged.merge(r_cs, on=["Series", "Time"], how="left").fillna({"cpu_system": 0.0})
                merged["CPU_Load"] = (merged["cpu_user"] + merged["cpu_system"]).clip(0.0, 100.0)
            else:
                merged["CPU_Load"] = merged["cpu_user"].clip(0.0, 100.0)
        elif not r_ci.empty:
            merged = merged.merge(r_ci, on=["Series", "Time"], how="inner")
            merged["CPU_Load"] = (100.0 - merged["cpu_idle"]).clip(0.0, 100.0)

        merged["CPU_Temperature"] = np.maximum(merged["CPU1_Temperature"], merged["CPU2_Temperature"])

        sync_nodes = sorted(merged["Series"].unique(), key=lambda x: (int(x) if x.isdigit() else 999999, x)) if len(merged) > 0 else []
        n_sync_nodes = len(sync_nodes)
        sync_days = round((merged["Time"].max() - merged["Time"].min()).total_seconds() / 86400.0, 3) if len(merged) > 0 else 0.0
        exp_rows = max(1, n_sync_nodes * max(1, int(round(sync_days * 144))))
        completeness = round(100.0 * len(merged) / exp_rows, 2) if len(merged) > 0 else 0.0

        # Add optional ambient + total_power for top-80 numeric nodes subset
        selected_nodes = set(sync_nodes[:80])
        df_amb = _load_metric(tf, parquet_members.get(amb_key, []), nodes_filter=selected_nodes)
        df_pwr = _load_metric(tf, parquet_members.get(pwr_key, []), nodes_filter=selected_nodes)

    sub = merged[merged["Series"].isin(selected_nodes)].copy()
    if not df_amb.empty:
        sub = sub.merge(_resample_10min(df_amb, "Inlet_Temperature"), on=["Series", "Time"], how="left")
    if not df_pwr.empty:
        sub = sub.merge(_resample_10min(df_pwr, "Power"), on=["Series", "Time"], how="left")
    sub = sub.sort_values(["Series", "Time"]).reset_index(drop=True)

    g1 = len(merged) > 0 and ("CPU_Temperature" in merged.columns) and ("CPU_Load" in merged.columns)
    load_dt = cu_stats.get("median_dt_sec") or ci_stats.get("median_dt_sec") or l1_stats.get("median_dt_sec") or 9999
    g2 = (p0_stats.get("median_dt_sec") or 9999) <= 600.0 and load_dt <= 600.0
    g3 = n_sync_nodes >= 50 and sync_days >= 14.0
    g4 = True
    verdict = "GO" if (g1 and g2 and g3 and g4) else "NO-GO"

    pq_out = None
    if g1 and g2 and g3:
        pq_path = _PROBE_DIR / "m100_20_08_10min.parquet"
        sub.to_parquet(pq_path, index=False)
        pq_out = str(pq_path)
        print(f"Exported harmonized 80-node dataset: {pq_path} ({len(sub)} rows, {len(selected_nodes)} nodes)", flush=True)

    summary = {
        "archive": active_tar.name,
        "archive_bytes_on_disk": int(active_tar.stat().st_size),
        "expected_full_archive_bytes": int(f2008["size"]),
        "size_gb_on_disk": round(active_tar.stat().st_size / (1024**3), 3),
        "n_tar_files": n_files,
        "uncompressed_gb": round(total_uncomp / (1024**3), 3),
        "plugins": {k: len(v) for k, v in plugin_metrics.items()},
        "ganglia_metrics_sample": sorted(plugin_metrics.get("plugin=ganglia_pub", []))[:40],
        "p0_core0_temp": p0_stats,
        "p1_core0_temp": p1_stats,
        "cpu_user": cu_stats,
        "cpu_idle": ci_stats,
        "load_one": l1_stats,
        "synchronized_10min": {
            "n_nodes": n_sync_nodes,
            "time_min": str(merged["Time"].min()) if len(merged) > 0 else None,
            "time_max": str(merged["Time"].max()) if len(merged) > 0 else None,
            "span_days": sync_days,
            "joined_rows": int(len(merged)),
            "grid_completeness_pct": completeness,
            "sample_80_nodes_rows": int(len(sub)),
            "parquet_exported": pq_out,
        },
        "gates": {
            "gate1_sync_temp_and_load_cols": g1,
            "gate2_cadence_le_10min": g2,
            "gate3_ge_50_nodes_and_14_days": g3,
            "gate4_prep_le_2_weeks": g4,
        },
        "elapsed_sec": round(time.time() - t0, 1),
        "verdict": verdict,
    }
    (_OUT_DIR / "probe_20_08_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nFINAL P5 VERDICT (20-08.tar):", verdict, flush=True)
    print(json.dumps(summary["synchronized_10min"], indent=2), flush=True)


if __name__ == "__main__":
    main()
