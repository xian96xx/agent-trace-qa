"""CLI: Run 4-type synthetic fake-success blind-spot stress test on human-verified Successful dev cases."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent_trace_qa.blindspot_stress import plot_fig4_blindspot, run_blindspot_stress
from agent_trace_qa.dataset import resolve_screenshot_rel_path
from agent_trace_qa.local_judge import LocalJudgeClient, wait_for_server
from agent_trace_qa.schema import (
    get_primary_annotations,
    load_annotations,
    load_json,
    load_splits,
    save_json,
    traj_rel_path,
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=ROOT / "data" / "raw" / "agent_reward_bench")
    parser.add_argument("--provider", choices=["openai_compat", "ollama"], default="openai_compat")
    parser.add_argument("--base-url", default="http://127.0.0.1:18080/v1")
    parser.add_argument("--model", default="qwen4-35b-a3b")
    parser.add_argument("--cache-db", type=Path, default=ROOT / "runs" / "judge_cache.sqlite")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "phase3_blindspot_dev.json")
    parser.add_argument("--fig", type=Path, default=ROOT / "outputs" / "figures" / "fig4_blindspot_stress_dev.png")
    args = parser.parse_args()

    if not wait_for_server(args.base_url, provider=args.provider, timeout=30):
        raise SystemExit(f"Local judge server not responding at {args.base_url}")

    annotations = load_annotations(args.data_root / "data" / "annotations.csv")
    splits = load_splits(args.data_root / "data" / "splits.csv")
    primaries = get_primary_annotations(annotations, splits, split_filter="dev")

    clean_items = []
    for rec in primaries.values():
        if rec["success_bin"] != 1:
            continue
        tp = args.data_root / traj_rel_path(rec)
        if not tp.exists():
            continue
        traj = load_json(tp)
        ss = {}
        for idx, s in enumerate(traj.get("steps") or []):
            rel = resolve_screenshot_rel_path(rec, s.get("screenshot_path"), idx)
            if rel and (args.data_root / rel).exists():
                ss[idx] = args.data_root / rel
        clean_items.append(
            {
                "case_id": f"{rec['benchmark']}|{rec['model_name']}|{rec['task_id']}",
                "benchmark": rec["benchmark"],
                "traj": traj,
                "screenshot_paths": ss,
            }
        )

    client = LocalJudgeClient(
        provider=args.provider,
        model=args.model,
        base_url=args.base_url,
        cache_path=args.cache_db,
    )
    report = run_blindspot_stress(clean_items, client, protocols=("text_only", "keyframe_bbox"))
    save_json(args.out, report)
    plot_fig4_blindspot(report, args.fig)
    print(f"Saved: {args.out} & {args.fig}")


if __name__ == "__main__":
    main()
