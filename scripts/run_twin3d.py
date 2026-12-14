"""Launch the 3D Predictive Digital Twin FastAPI server (local or cloud demo)."""

from __future__ import annotations

import argparse
import os
import sys
import threading
import time
import webbrowser
from pathlib import Path

import uvicorn

_REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO / "src"))

from ttwin.twin3d.demo_engine import build_demo_service  # noqa: E402
from ttwin.twin3d.server import create_app  # noqa: E402


def main() -> None:
    default_port = int(os.environ.get("PORT", "8000"))
    default_data_root = os.environ.get("TTWIN_DATA_ROOT")
    default_demo_mode = os.environ.get("TTWIN_DEMO_MODE", "auto")

    parser = argparse.ArgumentParser(description="Run the 3D Predictive Digital Twin server.")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=default_port, help="Bind port (default: $PORT or 8000)")
    parser.add_argument(
        "--data-root",
        default=default_data_root,
        help="Optional data directory containing interim/ and twin_cache/ (default: $TTWIN_DATA_ROOT or repo data/)",
    )
    parser.add_argument(
        "--demo-mode",
        choices=("auto", "real", "synthetic"),
        default=default_demo_mode,
        help="Telemetry source mode: auto (real if interim present else synthetic demo), real, or synthetic",
    )
    parser.add_argument("--no-browser", action="store_true", help="Do not open a browser window")
    args = parser.parse_args()

    print(f"Preloading Twin3D models & telemetry (mode={args.demo_mode})...")
    service, modes_used = build_demo_service(
        data_root=Path(args.data_root) if args.data_root else None,
        demo_mode=args.demo_mode,
    )
    print(f"Cluster telemetry sources: {modes_used}")
    if "synthetic_demo" in modes_used.values():
        print(
            "NOTE: Serving schematic 48h demo telemetry where data/interim is absent; "
            "LightGBM planning models, CRC policy, and C1 onboarding priors are real."
        )

    application = create_app(service=service)
    url = f"http://{args.host}:{args.port}"
    print(f"Twin3D server ready at {url}")

    if not args.no_browser:
        def _open_when_ready() -> None:
            time.sleep(1.0)
            webbrowser.open(url)
        threading.Thread(target=_open_when_ready, daemon=True).start()

    uvicorn.run(application, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
