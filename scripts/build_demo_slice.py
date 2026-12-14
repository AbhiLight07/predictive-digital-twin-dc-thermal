#!/usr/bin/env python3
"""Export a compact N-day real telemetry + forecast-cache slice for cloud hosting.

Reads full `data/interim/{dataset1,dataset2}` and `data/twin_cache/{d1,d2}_forecasts.parquet`
and writes a compressed N-day slice (with a 24 h causal lookback buffer for interim lags)
under `data/demo/` (git-ignored).
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

import pandas as pd

_REPO = Path(__file__).resolve().parent.parent


def export_demo_slice(
    src_root: Path,
    out_root: Path,
    days: int = 7,
    lookback_hours: int = 24,
) -> Dict[str, dict]:
    """Slice trailing `days` of forecast cache + `lookback_hours` interim buffer per cluster."""
    summary: Dict[str, dict] = {}
    out_cache_dir = out_root / "twin_cache"
    out_cache_dir.mkdir(parents=True, exist_ok=True)

    for cluster, dataset in (("d1", "dataset1"), ("d2", "dataset2")):
        interim_in = src_root / "interim" / dataset
        cache_in = src_root / "twin_cache" / f"{cluster}_forecasts.parquet"
        if not interim_in.exists():
            raise FileNotFoundError(f"Missing interim directory: {interim_in}")
        if not cache_in.exists():
            raise FileNotFoundError(f"Missing forecast cache: {cache_in}")

        cdf = pd.read_parquet(cache_in)
        cdf["time"] = pd.to_datetime(cdf["time"])
        t_end = cdf["time"].max()
        t_slice_start = t_end - pd.Timedelta(days=days)
        t_interim_start = t_slice_start - pd.Timedelta(hours=lookback_hours)

        cdf_sub = cdf[cdf["time"] >= t_slice_start].copy()
        out_cache_file = out_cache_dir / f"{cluster}_forecasts.parquet"
        cdf_sub.to_parquet(out_cache_file, index=False, compression="snappy")

        frames = []
        for p in sorted(interim_in.glob("*.parquet")):
            if p.name.startswith("_"):
                continue
            df = pd.read_parquet(p)
            df["Time"] = pd.to_datetime(df["Time"])
            sub = df[(df["Time"] >= t_interim_start) & (df["Time"] <= t_end)]
            if len(sub) > 0:
                frames.append(sub)

        idf_sub = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
        out_interim_dir = out_root / "interim" / dataset
        out_interim_dir.mkdir(parents=True, exist_ok=True)
        out_interim_file = out_interim_dir / "demo_slice.parquet"
        idf_sub.to_parquet(out_interim_file, index=False, compression="snappy")

        summary[cluster] = {
            "t_interim_start": str(t_interim_start),
            "t_slice_start": str(t_slice_start),
            "t_end": str(t_end),
            "interim_rows": len(idf_sub),
            "cache_rows": len(cdf_sub),
            "interim_mb": round(out_interim_file.stat().st_size / 1e6, 2),
            "cache_mb": round(out_cache_file.stat().st_size / 1e6, 2),
        }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Export compact N-day Twin3D demo slice.")
    parser.add_argument("--src-root", default=str(_REPO / "data"), help="Source data/ directory")
    parser.add_argument("--out-root", default=str(_REPO / "data" / "demo"), help="Output slice root")
    parser.add_argument("--days", type=int, default=7, help="Trailing cache days to keep (default: 7)")
    args = parser.parse_args()

    res = export_demo_slice(Path(args.src_root), Path(args.out_root), days=args.days)
    total_mb = 0.0
    for cl, info in res.items():
        mb = info["interim_mb"] + info["cache_mb"]
        total_mb += mb
        print(
            f"[{cl.upper()}] {info['t_slice_start']} -> {info['t_end']} | "
            f"interim={info['interim_rows']} rows ({info['interim_mb']} MB), "
            f"cache={info['cache_rows']} rows ({info['cache_mb']} MB)"
        )
    print(f"Total compressed demo slice written to {args.out_root}: {total_mb:.2f} MB")


if __name__ == "__main__":
    main()
