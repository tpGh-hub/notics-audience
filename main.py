"""CLI launcher for Low-Light Smart DOOH & People Analytics."""

from __future__ import annotations

import argparse
from pathlib import Path

import uvicorn

from src.api.app import create_app
from src.config import AppConfig, load_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Low-Light Smart DOOH & People Analytics Server")
    parser.add_argument("--config", type=str, default="configs/default.yaml", help="Path to YAML config")
    parser.add_argument("--region", type=str, default=None, help="Regional profile in configs/regions/ (e.g. vn)")
    parser.add_argument("--source", type=str, default=None, help="Webcam index (e.g. 0) or video path")
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Bind host")
    parser.add_argument("--port", type=int, default=8000, help="Bind port")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg_path = Path(args.config)
    cfg = load_config(cfg_path, region=args.region) if cfg_path.exists() else AppConfig()
    if args.source is not None:
        cfg.input.source = int(args.source) if args.source.isdigit() else args.source

    app = create_app(cfg=cfg, start_pipeline=True)
    # The MJPEG stream never ends by itself: without a timeout Ctrl+C hangs while a browser tab is open.
    uvicorn.run(app, host=args.host, port=args.port, timeout_graceful_shutdown=2)


if __name__ == "__main__":
    main()
