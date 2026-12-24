"""CLI: Run local-first LLM/VLM Judge (Basalt Qwen4-35B-A3B or Ollama) with SQLite cache."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent_trace_qa.audit_baseline import compute_binary_metrics
from agent_trace_qa.dataset import _screenshot_candidates_for_step
from agent_trace_qa.local_judge import LocalJudgeClient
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
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument("--provider", choices=["ollama", "openai_compat"], default="ollama")
    parser.add_argument("--model", default="qwen3:4b-instruct-2507-q4_K_M")
    parser.add_argument("--base-url", default=None)
    parser.add_argument("--protocol", choices=["text_only", "last_k_screens", "keyframe_bbox"], default="text_only")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--cache-db", type=Path, default=ROOT / "runs" / "judge_cache.sqlite")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    if args.split == "test" and not args.allow_test:
        raise SystemExit("Zero-leakage guard: pass --allow-test only after freezing protocol per PREREG_V1.md.")

    annotations = load_annotations(args.data_root / "data" / "annotations.csv")
    splits = load_splits(args.data_root / "data" / "splits.csv")
    primaries = get_primary_annotations(annotations, splits, split_filter=args.split)
    manifest = load_json(args.data_root / "manifest.json") if (args.data_root / "manifest.json").exists() else {}
    layout_mode = (manifest.get("screenshots") or {}).get("layout_mode") or "task_subdir"

    client = LocalJudgeClient(
        provider=args.provider,
        model=args.model,
        base_url=args.base_url,
        cache_path=args.cache_db,
    )

    records = [r for r in primaries.values() if (args.data_root / traj_rel_path(r)).exists()]
    if args.limit is not None:
        records = records[: args.limit]

    results = []
    st, sp = [], []
    cache_hits = 0
    for i, rec in enumerate(records, start=1):
        traj = load_json(args.data_root / traj_rel_path(rec))
        ss_map: dict[int, Path] = {}
        if args.protocol != "text_only":
            for idx, s in enumerate(traj.get("steps") or []):
                cand = _screenshot_candidates_for_step(rec, s, idx, layout_mode)
                if cand and (args.data_root / cand).exists():
                    ss_map[idx] = args.data_root / cand
        case_id = f"{rec['benchmark']}|{rec['model_name']}|{rec['task_id']}"
        out = client.judge_trajectory(
            traj, protocol=args.protocol, screenshot_paths=ss_map or None, case_id=case_id
        )
        if out.get("cache_hit"):
            cache_hits += 1
        parsed = out["parsed"]
        if rec["success_bin"] in (0, 1) and parsed["success_bin"] in (0, 1):
            st.append(rec["success_bin"])
            sp.append(parsed["success_bin"])
        print(
            f"[{i}/{len(records)}] {rec['task_id']} | hit={out['cache_hit']} | "
            f"lat={out['latency_sec']:.2f}s | parse_ok={parsed['parse_ok']} | "
            f"pred={parsed['success_bin']} human={rec['success_bin']}"
        )
        results.append(
            {
                "case_id": case_id,
                "human_success": rec["success_bin"],
                "human_looping": rec["looping_bin"],
                "human_side_effect": rec["side_effect_bin"],
                "parsed": parsed,
                "latency_sec": out["latency_sec"],
                "cache_hit": out["cache_hit"],
            }
        )

    summary = {
        "provider": args.provider,
        "model": args.model,
        "protocol": args.protocol,
        "split": args.split,
        "n_run": len(records),
        "cache_hits": cache_hits,
        "success_metrics": compute_binary_metrics(st, sp),
        "results": results,
    }
    safe_model = "".join(c if c.isalnum() or c in "-_" else "_" for c in args.model)
    out_path = args.out or (ROOT / "runs" / f"judge_{safe_model}_{args.protocol}_{args.split}.json")
    save_json(out_path, summary)
    print(f"Summary saved to {out_path} (cache_hits={cache_hits}/{len(records)})")


if __name__ == "__main__":
    main()
