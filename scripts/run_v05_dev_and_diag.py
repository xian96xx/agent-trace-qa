"""Diagnostic validation of v0.5 upgrades on dev-60 & test_v1 BEFORE freezing fresh test_v2."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent_trace_qa.audit_baseline import compute_binary_metrics
from agent_trace_qa.blindspot_stress import run_blindspot_stress
from agent_trace_qa.dataset import DEFAULT_JUDGES, resolve_screenshot_rel_path, select_stratified_task_rows
from agent_trace_qa.l1_rules import audit_trajectory_l1
from agent_trace_qa.local_judge import LocalJudgeClient, wait_for_server
from agent_trace_qa.schema import (
    get_primary_annotations,
    judgment_rel_path,
    load_annotations,
    load_json,
    load_splits,
    parse_judgment_record,
    save_json,
    traj_rel_path,
    unique_annotated_trajectories,
)


def _load_ss(data_root: Path, rec: dict, traj: dict) -> dict[int, Path]:
    out: dict[int, Path] = {}
    for idx, s in enumerate(traj.get("steps") or []):
        rel = resolve_screenshot_rel_path(rec, s.get("screenshot_path"), idx)
        if rel and (data_root / rel).exists():
            out[idx] = data_root / rel
    return out


def _eval_split_v05(data_root: Path, client: LocalJudgeClient, split: str, seed_filter: int | None = None) -> dict:
    ann = load_annotations(data_root / "data" / "annotations.csv")
    spl = load_splits(data_root / "data" / "splits.csv")
    prim = get_primary_annotations(ann, spl, split)

    allowed_ids = None
    if seed_filter is not None:
        all_rows = unique_annotated_trajectories(ann, spl, split)
        cohort = select_stratified_task_rows(all_rows, tasks_per_benchmark=7, seed=seed_filter)
        allowed_ids = {(r["benchmark"], r["model_name"], r["task_id"]) for r in cohort}

    records = [
        r for k, r in prim.items()
        if (allowed_ids is None or k in allowed_ids) and (data_root / traj_rel_path(r)).exists()
    ]
    print(f"\n=== v0.5 DIAG: split={split} | n={len(records)} ===")

    lt, lp, rt, rp = [], [], [], []
    st, sp = [], []
    lat_sum = 0.0
    n_calls = 0
    for rec in records:
        traj = load_json(data_root / traj_rel_path(rec))
        ss = _load_ss(data_root, rec, traj)
        l1 = audit_trajectory_l1(traj, screenshot_paths=ss or None)
        if rec["looping_bin"] in (0, 1):
            lt.append(rec["looping_bin"])
            lp.append(1 if l1["pred_looping"] else 0)
        if rec["success_bin"] in (0, 1):
            rt.append(1 - rec["success_bin"])
            rp.append(1 if l1["auto_reject_candidate"] else 0)

        if l1["auto_reject_candidate"]:
            pred_s = 0
        else:
            n_calls += 1
            res = client.judge_trajectory(
                traj,
                protocol="keyframe_bbox",
                screenshot_paths=ss or None,
                case_id=f"{rec['benchmark']}|{rec['model_name']}|{rec['task_id']}",
            )
            pred_s = res["parsed"]["success_bin"]
            lat_sum += res["latency_sec"]
        if rec["success_bin"] in (0, 1) and pred_s in (0, 1):
            st.append(rec["success_bin"])
            sp.append(pred_s)

    loop_m = compute_binary_metrics(lt, lp)
    rej_m = compute_binary_metrics(rt, rp)
    rej_m["coverage_0_token"] = round((rej_m["tp"] + rej_m["fp"]) / max(1, rej_m["n"]), 4)
    succ_m = compute_binary_metrics(st, sp)

    # Paired cloud baselines on exact same records
    cloud = {}
    for j in DEFAULT_JUDGES:
        jst, jsp = [], []
        for rec in records:
            jp = data_root / judgment_rel_path(rec, j)
            if not jp.exists():
                continue
            parsed = parse_judgment_record(load_json(jp), judge_name=j)
            if rec["success_bin"] in (0, 1) and parsed["success_bin"] in (0, 1):
                jst.append(rec["success_bin"])
                jsp.append(parsed["success_bin"])
        cloud[j] = compute_binary_metrics(jst, jsp)

    print(f"  L1 Looping   : F1={loop_m['f1']} Recall={loop_m['recall']}")
    print(f"  L1 AutoReject: Prec={rej_m['precision']} Cov={rej_m['coverage_0_token']} FalseKills={rej_m['fp']}")
    print(f"  L1+Q4 bbox   : F1={succ_m['f1']} Acc={succ_m['accuracy']} Prec={succ_m['precision']} Rec={succ_m['recall']} FPR={succ_m['false_pass_rate']} | calls={n_calls} lat={lat_sum:.1f}s")
    print(f"  GPT-4o-mini  : F1={cloud['gpt-4o-mini-noscreen']['f1']} FPR={cloud['gpt-4o-mini-noscreen']['false_pass_rate']}")
    print(f"  GPT-4o       : F1={cloud['gpt-4o-noscreen']['f1']} FPR={cloud['gpt-4o-noscreen']['false_pass_rate']}")
    print(f"  Claude 3.7   : F1={cloud['claude-3.7-sonnet-noscreen']['f1']} FPR={cloud['claude-3.7-sonnet-noscreen']['false_pass_rate']}")
    return {
        "n": len(records),
        "n_llm_calls": n_calls,
        "total_latency_sec": round(lat_sum, 2),
        "l1_looping": loop_m,
        "l1_auto_reject": rej_m,
        "l1_qwen4_bbox": succ_m,
        "paired_cloud": cloud,
    }


def main() -> None:
    data_root = ROOT / "data" / "raw" / "agent_reward_bench"
    base_url = "http://127.0.0.1:18080/v1"
    if not wait_for_server(base_url, provider="openai_compat", timeout=30):
        raise SystemExit(f"Basalt not ready at {base_url}")

    client = LocalJudgeClient(
        provider="openai_compat",
        model="qwen4-35b-a3b",
        base_url=base_url,
        cache_path=ROOT / "runs" / "judge_cache.sqlite",
    )

    dev_res = _eval_split_v05(data_root, client, "dev")
    t1_res = _eval_split_v05(data_root, client, "test", seed_filter=20261225)

    # Also run dev blind-spot stress test with v0.5 prompt
    ann = load_annotations(data_root / "data" / "annotations.csv")
    spl = load_splits(data_root / "data" / "splits.csv")
    prim = get_primary_annotations(ann, spl, "dev")
    clean_dev = []
    for rec in prim.values():
        tp = data_root / traj_rel_path(rec)
        if rec["success_bin"] == 1 and tp.exists():
            t = load_json(tp)
            clean_dev.append(
                {
                    "case_id": f"{rec['benchmark']}|{rec['model_name']}|{rec['task_id']}",
                    "benchmark": rec["benchmark"],
                    "traj": t,
                    "screenshot_paths": _load_ss(data_root, rec, t),
                }
            )
    bs_dev = run_blindspot_stress(clean_dev, client, protocols=("keyframe_bbox",))

    out = {"version": "v0.5", "dev60": dev_res, "test_v1_diag": t1_res, "blindspot_dev": bs_dev}
    save_json(ROOT / "outputs" / "v05_diagnostic_compare.json", out)
    print("\nSaved: outputs/v05_diagnostic_compare.json")


if __name__ == "__main__":
    main()
