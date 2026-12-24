"""CLI: Compute L3 selective risk triage ROI curve & Best-of-K downstream lift."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent_trace_qa.dataset import DEFAULT_JUDGES
from agent_trace_qa.l1_rules import audit_trajectory_l1
from agent_trace_qa.schema import (
    get_primary_annotations,
    judgment_rel_path,
    load_annotations,
    load_json,
    load_splits,
    parse_judgment_record,
    save_json,
    traj_rel_path,
)
from agent_trace_qa.triage_and_rerank import evaluate_l3_triage_and_rerank, plot_fig5_triage_and_bok


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=ROOT / "data" / "raw" / "agent_reward_bench")
    parser.add_argument("--ablation-json", type=Path, default=ROOT / "outputs" / "phase3_ablation_dev.json")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "phase3_triage_rerank_dev.json")
    parser.add_argument("--fig", type=Path, default=ROOT / "outputs" / "figures" / "fig5_triage_and_best_of_k_dev.png")
    args = parser.parse_args()

    ablation = load_json(args.ablation_json)
    text_map = {r["case_id"]: r["parsed"] for r in ablation["standalone_text_only"]["rows"]}
    bbox_map = {r["case_id"]: r["parsed"] for r in ablation["cascaded"]["keyframe_bbox"]["rows"]}

    annotations = load_annotations(args.data_root / "data" / "annotations.csv")
    splits = load_splits(args.data_root / "data" / "splits.csv")
    primaries = get_primary_annotations(annotations, splits, split_filter="dev")

    dev60_cases = []
    dev196_cloud_cases = []

    for rec in primaries.values():
        cid = f"{rec['benchmark']}|{rec['model_name']}|{rec['task_id']}"
        cloud = {}
        for j in DEFAULT_JUDGES:
            jp = args.data_root / judgment_rel_path(rec, j)
            if jp.exists():
                cloud[j] = parse_judgment_record(load_json(jp), judge_name=j)

        base_entry = {
            "case_id": cid,
            "norm_task_id": rec["norm_task_id"],
            "benchmark": rec["benchmark"],
            "model_name": rec["model_name"],
            "human_success": rec["success_bin"],
            "human_side_effect": rec["side_effect_bin"],
            "cloud": cloud,
        }
        dev196_cloud_cases.append(base_entry)

        tp = args.data_root / traj_rel_path(rec)
        if tp.exists():
            l1 = audit_trajectory_l1(load_json(tp))
            dev60_cases.append(
                {
                    **base_entry,
                    "l1_auto_reject": l1["auto_reject_candidate"],
                    "l1_side_effect_risk": l1["side_effect_risk"],
                    "l1_risk_score": l1["risk_score"],
                    "qwen_text_only": text_map.get(cid),
                    "qwen_keyframe_bbox": bbox_map.get(cid),
                }
            )

    report = evaluate_l3_triage_and_rerank(dev60_cases, dev196_cloud_cases)
    save_json(args.out, report)
    plot_fig5_triage_and_bok(report, args.fig)

    print("=== L3 SELECTIVE TRIAGE @ 35% REVIEW BUDGET ===")
    print(json.dumps(report["selective_triage_dev60"]["at_35_pct"], indent=2))
    print(f"=== BEST-OF-K DEV-60 (n={report['best_of_k_dev60']['n_tasks']} multi-agent tasks) ===")
    print(json.dumps(report["best_of_k_dev60"]["methods"], indent=2))
    print(f"=== BEST-OF-K DEV-196 CLOUD REF (n={report['best_of_k_dev196_cloud_ref']['n_tasks']} tasks) ===")
    print(json.dumps(report["best_of_k_dev196_cloud_ref"]["methods"], indent=2))
    print("=== PREREG H4 DEV CHECK ===")
    print(json.dumps(report["prereg_h4_dev_check"], indent=2))
    print(f"Saved: {args.out} & {args.fig}")


if __name__ == "__main__":
    main()
