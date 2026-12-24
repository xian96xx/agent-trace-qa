"""CLI: Build zero-dependency synthetic demo (`web/`) and/or local real dev workbench (`runs/workbench_local/`)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent_trace_qa.workbench_builder import build_demo_workbench, build_local_workbench


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-demo", action="store_true")
    parser.add_argument("--build-local", action="store_true")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data" / "raw" / "agent_reward_bench")
    parser.add_argument("--local-limit", type=int, default=30)
    args = parser.parse_args()

    if not args.build_demo and not args.build_local:
        args.build_demo = True

    if args.build_demo:
        meta = build_demo_workbench(ROOT / "web")
        print(f"Demo workbench built -> {ROOT / 'web'}: {meta}")

    if args.build_local:
        meta = build_local_workbench(
            data_root=args.data_root,
            out_dir=ROOT / "runs" / "workbench_local",
            split="dev",
            limit=args.local_limit,
        )
        print(f"Local real workbench built -> {ROOT / 'runs' / 'workbench_local'}: {meta}")


if __name__ == "__main__":
    main()
