"""CLI: Run Phase 1 dataset inventory, Cohen's kappa IRR, and dev baseline audit."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent_trace_qa.audit_baseline import run_phase1_audit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=ROOT / "data" / "raw" / "agent_reward_bench")
    parser.add_argument("--outputs-dir", type=Path, default=ROOT / "outputs")
    args = parser.parse_args()

    res = run_phase1_audit(args.data_root, args.outputs_dir)
    print("=== PHASE 1 INVENTORY (OVERALL) ===")
    print(json.dumps(res["inventory"]["overall"], indent=2))
    print("=== HUMAN IRR (106 DOUBLE-ANNOTATED PAIRS) ===")
    print(json.dumps(res["irr"]["fields"], indent=2))
    print("=== DEV CLOUD JUDGE BASELINES ===")
    for j, d in res["dev_baselines"].items():
        print(f"  {j}: n={d['n_found']} cost/100=${d['cost_per_100_usd']:.4f} success={d['success']}")


if __name__ == "__main__":
    main()
