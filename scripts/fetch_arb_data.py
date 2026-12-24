"""CLI: Download AgentRewardBench metadata, split trajectories, judges & sample screenshots."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent_trace_qa.dataset import DEFAULT_JUDGES, fetch_agent_reward_bench


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch McGill-NLP/agent-reward-bench data.")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data" / "raw" / "agent_reward_bench")
    parser.add_argument("--split", choices=["dev", "test", "all"], default="dev")
    parser.add_argument("--allow-test", action="store_true", help="Explicit guard required before downloading held-out test split.")
    parser.add_argument("--judges", nargs="+", default=DEFAULT_JUDGES)
    parser.add_argument("--sample-screenshots", type=int, default=12)
    parser.add_argument(
        "--screenshots-for-non-rejected",
        action="store_true",
        help="Download keyframe screenshots for all L1-surviving or human-success cases in the selected split.",
    )
    parser.add_argument("--max-workers", type=int, default=12)
    parser.add_argument("--per-benchmark", type=int, default=0, help="Stratified cap per benchmark (0=all).")
    parser.add_argument("--tasks-per-benchmark", type=int, default=0, help="Task-grouped sampling preserving all agents per task.")
    parser.add_argument("--seed", type=int, default=20261225)
    parser.add_argument("--exclude-seed", type=int, default=None, help="Exclude tasks picked by a previous cohort seed.")
    parser.add_argument("--no-compact", action="store_true", help="Keep raw axtree_obj/chat_messages bloat fields.")
    parser.add_argument("--max-trajs", type=int, default=None)
    args = parser.parse_args()

    if args.split in ("test", "all") and not args.allow_test:
        raise SystemExit(
            "Zero-leakage guard: pass --allow-test only after freezing protocol per docs/PREREG_V2_TEST.md."
        )

    manifest = fetch_agent_reward_bench(
        data_root=args.data_root,
        split=args.split,
        judges=args.judges,
        sample_screenshots=args.sample_screenshots,
        screenshots_for_non_rejected=args.screenshots_for_non_rejected,
        max_workers=args.max_workers,
        per_benchmark=args.per_benchmark,
        tasks_per_benchmark=args.tasks_per_benchmark,
        seed=args.seed,
        exclude_seed=args.exclude_seed,
        compact_json=not args.no_compact,
        max_trajs=args.max_trajs,
    )
    print(f"Done. Manifest saved to {args.data_root / 'manifest.json'}")
    print(f"Trajectories: {manifest['trajectory_counts']}")


if __name__ == "__main__":
    main()
