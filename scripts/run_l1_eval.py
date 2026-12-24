"""CLI: Evaluate L1 zero-model deterministic QA rules vs. cloud judges."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent_trace_qa.l1_rules import evaluate_l1_on_split, plot_fig2_l1_vs_cloud
from agent_trace_qa.schema import save_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=ROOT / "data" / "raw" / "agent_reward_bench")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--outputs-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--allow-test", action="store_true", help="Explicit guard required before running held-out test split.")
    args = parser.parse_args()

    if args.split == "test" and not args.allow_test:
        raise SystemExit(
            "Zero-leakage guard: pass --allow-test only after freezing L1 thresholds per docs/PREREG_V1.md."
        )

    res = evaluate_l1_on_split(args.data_root, split=args.split)
    out_json = args.outputs_dir / f"l1_eval_{args.split}.json"
    out_fig = args.outputs_dir / "figures" / f"fig2_l1_vs_cloud_{args.split}.png"
    save_json(out_json, res)
    plot_fig2_l1_vs_cloud(res, out_fig)

    print(f"=== L1 EVALUATION ({args.split}, n={res['n_evaluated']}) ===")
    print("Rule triggers:", json.dumps(res["rule_trigger_counts"], indent=2))
    print("Looping:", json.dumps(res["l1_looping"]))
    print("Auto-Reject (vs Fail):", json.dumps(res["l1_auto_reject_on_failure"]))
    print("Side-Effect Sentinel:", json.dumps(res["l1_side_effect_sentinel"]))
    print(f"Saved: {out_json} & {out_fig}")


if __name__ == "__main__":
    main()
