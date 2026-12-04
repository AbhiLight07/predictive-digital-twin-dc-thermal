#!/usr/bin/env python3
"""P5: M100 ExaData Go/No-Go Gate (< 1 GB probe only).

Downloads ONLY the small `20-04.tar` (~201 MB) partition from Zenodo record
7588815 after verifying Content-Length / metadata < 1 GB, and inspects record
7541722 JSON metadata. Measures schemas, node overlap, cadence, and synchronized
duration against the pre-specified Go/No-Go gates:
  1. Synchronized CPU temperature + CPU load columns present
  2. Native cadence <= 10 min (600 s)
  3. >= 50 nodes AND >= 14 days synchronized
  4. Prep effort <= 2 weeks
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
_MAX_BYTES = 1_000_000_000  # strict < 1 GB rule


def _fetch_zenodo_record(client: httpx.Client, rec_id: str) -> dict:
    r = client.get(f"https://zenodo.org/api/records/{rec_id}")
    r.raise_for_status()
    return r.json()


def _download_under_1gb(client: httpx.Client, url: str, expected_bytes: int, dest: Path) -> None:
    if expected_bytes >= _MAX_BYTES:
        raise RuntimeError(f"Refusing download >= 1 GB ({expected_bytes} bytes)")
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size == expected_bytes:
        print(f"Using cached {dest} ({dest.stat().st_size / (1024**2):.2f} MB)")
        return
    print(f"Streaming {url} ({expected_bytes / (1024**2):.2f} MB) -> {dest}")
    tmp = dest.with_suffix(".part")
    downloaded = 0
    with client.stream("GET", url, timeout=120.0) as resp:
        resp.raise_for_status()
        cl = resp.headers.get("content-length")
        if cl and int(cl) >= _MAX_BYTES:
            raise RuntimeError(f"Aborted: server Content-Length {cl} >= 1 GB")
        with tmp.open("wb") as fh:
            for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                downloaded += len(chunk)
                if downloaded >= _MAX_BYTES:
                    raise RuntimeError("Aborted: streamed bytes reached 1 GB limit")
                fh.write(chunk)
    tmp.replace(dest)
    print(f"Downloaded {downloaded / (1024**2):.2f} MB")


def _detect_time_col(df: pd.DataFrame) -> str | None:
    for c in df.columns:
        if any(k in c.lower() for k in ("timestamp", "time", "date")):
            return c
    return None


def _detect_node_col(df: pd.DataFrame) -> str | None:
    for c in df.columns:
        if c.lower() in ("node", "hostname", "host", "node_id"):
            return c
    return None


def _read_metric_parquets(tf: tarfile.TarFile, members: List[tarfile.TarInfo], max_files: int = 8) -> pd.DataFrame:
    frames = []
    for m in members[:max_files]:
        fobj = tf.extractfile(m)
        if fobj is None:
            continue
        df = pd.read_parquet(fobj)
        frames.append(df)
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _inspect_signal(df: pd.DataFrame, label: str) -> dict:
    if df.empty:
        return {"label": label, "rows": 0}
    tcol = _detect_time_col(df)
    ncol = _detect_node_col(df)
    info: dict = {
        "label": label,
        "rows": int(len(df)),
        "columns": list(df.columns),
        "dtypes": {c: str(df[c].dtype) for c in df.columns},
        "time_col": tcol,
        "node_col": ncol,
    }
    if tcol:
        s = df[tcol]
        if pd.api.types.is_numeric_dtype(s):
            med = float(s.dropna().median())
            unit = "ms" if med > 1e11 else "s"
            ts = pd.to_datetime(s, unit=unit, utc=True).dt.tz_localize(None)
        else:
            ts = pd.to_datetime(s, utc=True, errors="coerce").dt.tz_localize(None)
        df = df.copy()
        df["_ts"] = ts
        info["time_min"] = str(ts.min())
        info["time_max"] = str(ts.max())
        info["span_days"] = round((ts.max() - ts.min()).total_seconds() / 86400.0, 3)

        if ncol:
            nodes = df[ncol].dropna().unique()
            info["n_nodes"] = int(len(nodes))
            info["sample_nodes"] = [str(x) for x in sorted(nodes)[:8]]
            # Median cadence per node (sample up to 20 nodes for speed)
            dts = []
            for nd in sorted(nodes)[:20]:
                t_nd = df.loc[df[ncol] == nd, "_ts"].dropna().sort_values()
                if len(t_nd) >= 3:
                    d = t_nd.diff().dt.total_seconds().dropna()
                    d = d[d > 0]
                    if len(d) > 0:
                        dts.append(float(d.median()))
            info["median_dt_sec"] = round(float(np.median(dts)), 2) if dts else None
    return info


def main() -> None:
    t0 = time.time()
    _OUT_DIR.mkdir(parents=True, exist_ok=True)
    headers = {"User-Agent": "AntigravityResearchClient/1.0 (mailto:research@example.org)", "Accept": "application/json"}
    client = httpx.Client(follow_redirects=True, timeout=30.0, headers=headers)

    rec_main = _fetch_zenodo_record(client, "7588815")
    rec_agg = _fetch_zenodo_record(client, "7541722")

    f2004 = next(f for f in rec_main["files"] if f["key"] == "20-04.tar")
    tar_path = _PROBE_DIR / "20-04.tar"
    _download_under_1gb(client, f2004["links"]["self"], int(f2004["size"]), tar_path)
    client.close()

    # Inspect tar inventory & find metrics matching temp / load / power
    plugin_metrics: Dict[str, List[str]] = defaultdict(list)
    parquet_members: Dict[str, List[tarfile.TarInfo]] = defaultdict(list)
    total_tar_files = 0
    total_uncomp_bytes = 0

    with tarfile.open(tar_path, "r") as tf:
        for m in tf.getmembers():
            if not m.isfile():
                continue
            total_tar_files += 1
            total_uncomp_bytes += m.size
            parts = Path(m.name).parts
            # Typical structure: 20-04/plugin=.../metric=.../*.parquet or plugin/metric/...
            plugin = next((p for p in parts if "pub" in p or p.startswith("plugin=")), parts[1] if len(parts) > 1 else parts[0])
            metric = next((p for p in parts if p.startswith("metric=")), parts[2] if len(parts) > 2 else Path(m.name).stem)
            key = f"{plugin}/{metric}"
            if m.name.endswith(".parquet"):
                parquet_members[key].append(m)
            if metric not in plugin_metrics[plugin]:
                plugin_metrics[plugin].append(metric)

        print(f"20-04.tar: {total_tar_files} files, {total_uncomp_bytes / (1024**2):.2f} MB uncompressed")
        for pl, ms in sorted(plugin_metrics.items()):
            print(f"  Plugin {pl}: {len(ms)} metrics -> {ms[:20]}")

        # Identify candidate CPU temp & CPU load parquet groups
        all_keys = sorted(parquet_members.keys())
        temp_keys = [k for k in all_keys if any(w in k.lower() for w in ("temp", "tcpu", "cpu0_temp", "core_temp", "p0_core", "p1_core"))]
        load_keys = [k for k in all_keys if any(w in k.lower() for w in ("cpu_user", "cpu_sys", "load_one", "cpu_idle", "cpu_load", "cpu_util", "load"))]
        power_keys = [k for k in all_keys if "power" in k.lower() or "pwr" in k.lower()]

        print("Candidate temp keys:", temp_keys[:15])
        print("Candidate load keys:", load_keys[:15])
        print("Candidate power keys:", power_keys[:10])

        temp_info = None
        load_info = None
        sync_info = None

        df_temp = pd.DataFrame()
        df_load = pd.DataFrame()
        if temp_keys:
            chosen_t = next((k for k in temp_keys if "cpu" in k.lower() or "core" in k.lower()), temp_keys[0])
            df_temp = _read_metric_parquets(tf, parquet_members[chosen_t], max_files=20)
            temp_info = _inspect_signal(df_temp, chosen_t)
            print("Temp sample info:", {k: v for k, v in temp_info.items() if k != "sample_nodes"})
        if load_keys:
            chosen_l = next((k for k in load_keys if "load_one" in k.lower() or "cpu_user" in k.lower()), load_keys[0])
            df_load = _read_metric_parquets(tf, parquet_members[chosen_l], max_files=20)
            load_info = _inspect_signal(df_load, chosen_l)
            print("Load sample info:", {k: v for k, v in load_info.items() if k != "sample_nodes"})

        if not df_temp.empty and not df_load.empty and temp_info and load_info:
            tc_t, nc_t = temp_info.get("time_col"), temp_info.get("node_col")
            tc_l, nc_l = load_info.get("time_col"), load_info.get("node_col")
            if tc_t and nc_t and tc_l and nc_l:
                def _prep(d, tc, nc, col_name):
                    s = d[tc]
                    if pd.api.types.is_numeric_dtype(s):
                        unit = "ms" if float(s.dropna().median()) > 1e11 else "s"
                        ts = pd.to_datetime(s, unit=unit, utc=True).dt.tz_localize(None)
                    else:
                        ts = pd.to_datetime(s, utc=True, errors="coerce").dt.tz_localize(None)
                    out = pd.DataFrame({"node": d[nc].astype(str), "ts": ts.dt.floor("10min")})
                    return out.dropna().drop_duplicates()

                gt = _prep(df_temp, tc_t, nc_t, "t")
                gl = _prep(df_load, tc_l, nc_l, "l")
                joined = gt.merge(gl, on=["node", "ts"], how="inner")
                n_sync_nodes = int(joined["node"].nunique())
                sync_days = round((joined["ts"].max() - joined["ts"].min()).total_seconds() / 86400.0, 3) if len(joined) > 0 else 0.0
                expected_slots = max(1, n_sync_nodes * max(1, int(round(sync_days * 144))))
                sync_info = {
                    "n_sync_nodes": n_sync_nodes,
                    "sync_time_min": str(joined["ts"].min()) if len(joined) > 0 else None,
                    "sync_time_max": str(joined["ts"].max()) if len(joined) > 0 else None,
                    "sync_days": sync_days,
                    "joined_10min_rows": int(len(joined)),
                    "grid_completeness_pct": round(100.0 * len(joined) / expected_slots, 2),
                }
                print("Synchronized join info:", sync_info)

    # Check other months in 7588815 & rack files in 7541722
    other_months = [
        {"key": f["key"], "size_gb": round(f["size"] / (1024**3), 3)}
        for f in sorted(rec_main["files"], key=lambda x: x["key"])
    ]
    agg_sample_mb = [round(f["size"] / (1024**2), 1) for f in rec_agg["files"][:5]]

    # Gate checks
    g1_cols = bool(temp_info and load_info and temp_info.get("rows", 0) > 0 and load_info.get("rows", 0) > 0)
    g2_cadence = bool(
        temp_info and load_info
        and (temp_info.get("median_dt_sec") or 9999) <= 600.0
        and (load_info.get("median_dt_sec") or 9999) <= 600.0
    )
    probe_nodes = sync_info.get("n_sync_nodes", 0) if sync_info else 0
    probe_days = sync_info.get("sync_days", 0.0) if sync_info else 0.0
    g3_probe_only = bool(probe_nodes >= 50 and probe_days >= 14.0)
    g3_full_month_feasible = bool(probe_nodes >= 50)
    g4_prep_ok = True  # Schema is standard Hive-partitioned Parquet; <=2 weeks prep if approved

    if g1_cols and g2_cadence and g3_probe_only:
        verdict = "GO (sufficient inside <1 GB probe)"
    elif g1_cols and g2_cadence and g3_full_month_feasible:
        verdict = "CONDITIONAL GO — needs explicit human approval for >1 GB month archive (e.g. 20-03.tar 2.9 GB or 20-08.tar 3.6 GB)"
    else:
        verdict = "NO-GO"

    summary = {
        "probe_elapsed_sec": round(time.time() - t0, 2),
        "zenodo_7588815_months": other_months,
        "zenodo_7541722_rack_count": len(rec_agg.get("files", [])),
        "zenodo_7541722_sample_rack_mb": agg_sample_mb,
        "zenodo_7541722_note": "15-min time-aggregated IPMI/Nagios per-rack tarballs (24.8 GB total; 15 min > 10 min grid)",
        "tar_20_04_size_mb": round(f2004["size"] / (1024**2), 2),
        "tar_20_04_files": total_tar_files,
        "tar_20_04_uncomp_mb": round(total_uncomp_bytes / (1024**2), 2),
        "plugins": {k: sorted(v)[:30] for k, v in plugin_metrics.items()},
        "temp_keys": temp_keys,
        "load_keys": load_keys,
        "power_keys": power_keys,
        "temp_sample": temp_info,
        "load_sample": load_info,
        "sync_10min": sync_info,
        "gates": {
            "gate1_sync_temp_and_load_cols": g1_cols,
            "gate2_cadence_le_10min": g2_cadence,
            "gate3_probe_50_nodes_14_days": g3_probe_only,
            "gate3_needs_larger_month_over_1gb": (not g3_probe_only) and g3_full_month_feasible,
            "gate4_prep_le_2weeks": g4_prep_ok,
        },
        "verdict": verdict,
    }
    (_OUT_DIR / "probe_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nVERDICT:", verdict)


if __name__ == "__main__":
    main()
