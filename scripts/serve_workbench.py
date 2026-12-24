"""CLI: Serve either synthetic demo (`web/`) or local real workbench (`runs/workbench_local/`)."""

from __future__ import annotations

import argparse
import functools
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", choices=["demo", "local"], default="local")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8770)
    args = parser.parse_args()

    serve_dir = (ROOT / "web") if args.target == "demo" else (ROOT / "runs" / "workbench_local")
    if not serve_dir.exists():
        raise SystemExit(f"Directory not found: {serve_dir}. Run scripts/build_workbench.py first.")

    handler = functools.partial(SimpleHTTPRequestHandler, directory=str(serve_dir))
    server = ThreadingHTTPServer((args.host, args.port), handler)
    print(f"Serving AgentTrace-QA ({args.target}) at http://{args.host}:{args.port}/")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")


if __name__ == "__main__":
    main()
