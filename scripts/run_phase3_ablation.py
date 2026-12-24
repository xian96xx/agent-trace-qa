"""CLI: Phase 3 L2 Local Qwen4-35B-A3B Protocol Ablation vs. Paired Cloud Judges (dev-60)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent_trace_qa.audit_baseline import compute_binary_metrics
from agent_trace_qa.dataset import DEFAULT_JUDGES, resolve_screenshot_rel_path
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
)


def _load_screenshots_for_rec(data_root: Path, rec: dict, traj: dict) -> dict[int, Path]:
    out: dict[int, Path] = {}
    for idx, s in enumerate(traj.get("steps") or []):
        rel = resolve_screenshot_rel_path(rec, s.get("screenshot_path"), idx)
        if rel and (data_root / rel).exists():
            out[idx] = data_root / rel
    return out


def _plot_fig3(report: dict, out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 9.8,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.1), gridspec_kw={"width_ratios": [1.25, 1.0]})
    fig.patch.set_facecolor("#FFFFFF")

    entries = [
        ("Standalone\nQwen4 (text)", report["standalone_text_only"]["metrics"], "#64748B", report["standalone_text_only"]["total_latency_sec"]),
        ("L1+Qwen4\n(text)", report["cascaded"]["text_only"]["metrics"], "#3B82F6", report["cascaded"]["text_only"]["total_latency_sec"]),
        ("L1+Qwen4\n(last-3)", report["cascaded"]["last_k_screens"]["metrics"], "#0EA5E9", report["cascaded"]["last_k_screens"]["total_latency_sec"]),
        ("L1+Qwen4\n(keyframe+box)", report["cascaded"]["keyframe_bbox"]["metrics"], "#1F8A70", report["cascaded"]["keyframe_bbox"]["total_latency_sec"]),
    ]
    cloud_map = [
        ("functional", "Env Rule\n($0)", "#94A3B8"),
        ("gpt-4o-mini-noscreen", "GPT-4o-mini\n($0.14)", "#F59E0B"),
        ("gpt-4o-noscreen", "GPT-4o\n($2.47)", "#8B5CF6"),
        ("claude-3.7-sonnet-noscreen", "Claude 3.7\n($3.61)", "#EC4899"),
    ]
    for jkey, lbl, col in cloud_map:
        if jkey in report["paired_cloud_dev60"]:
            entries.append((lbl, report["paired_cloud_dev60"][jkey]["success"], col, None))

    # Panel A: Success F1 vs False-Pass Rate (paired n=60)
    ax = axes[0]
    x = np.arange(len(entries))
    f1s = [(e[1].get("f1") or 0.0) * 100 for e in entries]
    fprs = [(e[1].get("false_pass_rate") or 0.0) * 100 for e in entries]
    b1 = ax.bar(x - 0.19, f1s, 0.36, label="Success F1 (%) ↑", color="#1F8A70")
    b2 = ax.bar(x + 0.19, fprs, 0.36, label="False-Pass Rate (%) ↓", color="#DC2626")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.0f}", ha="center", va="bottom", fontsize=7.3)
    ax.axvline(3.5, color="#CBD5E1", linestyle=":", linewidth=1.3)
    ax.set_xticks(x)
    ax.set_xticklabels([e[0] for e in entries], fontsize=7.7)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Percentage (%)")
    ax.set_title(f"A. Paired Accuracy & False-Pass (n={report['n_cases']}, dev)")
    ax.legend(frameon=False, fontsize=8.5, loc="upper left")
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    # Panel B: Local Runtime Savings from L1 Cascade (total seconds on dev-60)
    ax = axes[1]
    local_labels = [
        "Standalone\nQwen4 (text)\n60 calls",
        "L1→Qwen4\n(text)\n32 calls",
        "L1→Qwen4\n(last-3)\n32 calls",
        "L1→Qwen4\n(keyframe+box)\n32 calls",
    ]
    local_secs = [
        report["standalone_text_only"]["total_latency_sec"],
        report["cascaded"]["text_only"]["total_latency_sec"],
        report["cascaded"]["last_k_screens"]["total_latency_sec"],
        report["cascaded"]["keyframe_bbox"]["total_latency_sec"],
    ]
    local_f1 = [
        report["standalone_text_only"]["metrics"].get("f1", 0.0),
        report["cascaded"]["text_only"]["metrics"].get("f1", 0.0),
        report["cascaded"]["last_k_screens"]["metrics"].get("f1", 0.0),
        report["cascaded"]["keyframe_bbox"]["metrics"].get("f1", 0.0),
    ]
    xl = np.arange(len(local_labels))
    bars_l = ax.bar(xl, local_secs, width=0.56, color=["#64748B", "#3B82F6", "#0EA5E9", "#1F8A70"])
    for bar, f1v in zip(bars_l, local_f1):
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + max(local_secs + [10]) * 0.025, f"{h:.0f}s\n(F1={f1v:.2f})", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(xl)
    ax.set_xticklabels(local_labels, fontsize=8.1)
    ax.set_ylim(0, max(local_secs + [10]) * 1.28)
    ax.set_ylabel("Total Local GPU Time (seconds, $0 API)")
    ax.set_title("B. L1 0-Token Cascade Cuts Local GPU Time")
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    fig.suptitle(
        f"AgentTrace-QA · Phase 3 Local Protocol Ablation ({report['model']}, RTX 5060 Ti, $0 API cost)",
        fontsize=12.8,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=ROOT / "data" / "raw" / "agent_reward_bench")
    parser.add_argument("--provider", choices=["openai_compat", "ollama"], default="openai_compat")
    parser.add_argument("--base-url", default="http://127.0.0.1:18080/v1")
    parser.add_argument("--model", default="qwen4-35b-a3b")
    parser.add_argument("--cache-db", type=Path, default=ROOT / "runs" / "judge_cache.sqlite")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "phase3_ablation_dev.json")
    parser.add_argument("--fig", type=Path, default=ROOT / "outputs" / "figures" / "fig3_protocol_ablation_dev.png")
    args = parser.parse_args()

    if not wait_for_server(args.base_url, provider=args.provider, timeout=30):
        raise SystemExit(f"Local judge server not responding at {args.base_url}")

    annotations = load_annotations(args.data_root / "data" / "annotations.csv")
    splits = load_splits(args.data_root / "data" / "splits.csv")
    primaries = get_primary_annotations(annotations, splits, split_filter="dev")
    records = [r for r in primaries.values() if (args.data_root / traj_rel_path(r)).exists()]
    print(f"Loaded {len(records)} dev trajectories for Phase 3 ablation ({args.model}).")

    client = LocalJudgeClient(
        provider=args.provider,
        model=args.model,
        base_url=args.base_url,
        cache_path=args.cache_db,
    )

    # Precompute L1 + load trajectories/screenshots
    items = []
    for rec in records:
        traj = load_json(args.data_root / traj_rel_path(rec))
        l1 = audit_trajectory_l1(traj)
        ss = _load_screenshots_for_rec(args.data_root, rec, traj)
        cid = f"{rec['benchmark']}|{rec['model_name']}|{rec['task_id']}"
        items.append({"rec": rec, "traj": traj, "l1": l1, "ss": ss, "case_id": cid})

    # 1. Standalone text_only on ALL 60
    print(f"\n[1/4] Standalone {args.model} text_only (n={len(items)}) ...")
    standalone_rows = []
    st, sp = [], []
    standalone_lats = []
    for i, it in enumerate(items, start=1):
        res = client.judge_trajectory(it["traj"], protocol="text_only", case_id=it["case_id"])
        p = res["parsed"]
        standalone_lats.append(res["latency_sec"])
        hs = it["rec"]["success_bin"]
        if hs in (0, 1) and p["success_bin"] in (0, 1):
            st.append(hs)
            sp.append(p["success_bin"])
        standalone_rows.append(
            {
                "case_id": it["case_id"],
                "human_success": hs,
                "parsed": p,
                "latency_sec": res["latency_sec"],
                "cache_hit": res["cache_hit"],
            }
        )
        print(
            f"  [{i}/{len(items)}] {it['rec']['task_id'][:48]} | hit={res['cache_hit']} | "
            f"lat={res['latency_sec']:.2f}s | pred={p['success_bin']} human={hs} conf={p.get('confidence')}"
        )
    standalone_map = {r["case_id"]: r for r in standalone_rows}

    # 2. Cascaded L1 -> Qwen4 across 3 protocols
    cascaded_out = {}
    for proto_idx, proto in enumerate(("text_only", "last_k_screens", "keyframe_bbox"), start=2):
        n_surv = sum(1 for it in items if not it["l1"]["auto_reject_candidate"])
        print(f"\n[{proto_idx}/4] Cascaded L1 -> {args.model} {proto} (calling LLM on {n_surv}/{len(items)}) ...")
        ct, cp, clt, clp = [], [], [], []
        proto_rows = []
        lat_sum = 0.0
        n_llm_calls = 0
        for it in items:
            rec, l1 = it["rec"], it["l1"]
            hs = rec["success_bin"]
            hl = rec["looping_bin"]
            if l1["auto_reject_candidate"]:
                pred_s = 0
                pred_l = 1 if l1["pred_looping"] else 0
                row = {
                    "case_id": it["case_id"],
                    "routed_by": "l1_auto_reject",
                    "human_success": hs,
                    "parsed": {
                        "success_bin": 0,
                        "looping_bin": pred_l,
                        "side_effect_bin": 1 if l1["side_effect_risk"] else 0,
                        "optimality_int": 1,
                        "confidence": 99,
                        "reasoning": f"L1 auto-reject: {', '.join(l1['triggered_rules'])}",
                        "parse_ok": True,
                    },
                    "latency_sec": 0.0,
                    "cache_hit": False,
                }
            else:
                n_llm_calls += 1
                res = client.judge_trajectory(
                    it["traj"],
                    protocol=proto,
                    screenshot_paths=it["ss"] if proto != "text_only" else None,
                    case_id=it["case_id"],
                )
                p = res["parsed"]
                lat_sum += res["latency_sec"]
                pred_s = p["success_bin"]
                pred_l = p["looping_bin"]
                row = {
                    "case_id": it["case_id"],
                    "routed_by": f"l2_{proto}",
                    "human_success": hs,
                    "parsed": p,
                    "latency_sec": res["latency_sec"],
                    "cache_hit": res["cache_hit"],
                }
                print(
                    f"  [L2 {n_llm_calls}/{n_surv}] {rec['task_id'][:44]} | imgs={len(it['ss']) if proto!='text_only' else 0} | "
                    f"hit={res['cache_hit']} | lat={res['latency_sec']:.2f}s | pred={pred_s} human={hs} conf={p.get('confidence')}"
                )
            if hs in (0, 1) and pred_s in (0, 1):
                ct.append(hs)
                cp.append(pred_s)
            if hl in (0, 1) and pred_l in (0, 1):
                clt.append(hl)
                clp.append(pred_l)
            proto_rows.append(row)

        metrics_s = compute_binary_metrics(ct, cp)
        metrics_l = compute_binary_metrics(clt, clp)
        print(f"  => {proto}: Success F1={metrics_s.get('f1')} FPR={metrics_s.get('false_pass_rate')} | Loop F1={metrics_l.get('f1')} | GPU={lat_sum:.1f}s")
        cascaded_out[proto] = {
            "n_llm_calls": n_llm_calls,
            "n_l1_auto_rejected": len(items) - n_llm_calls,
            "total_latency_sec": round(lat_sum, 2),
            "mean_llm_latency_sec": round(lat_sum / max(1, n_llm_calls), 3),
            "metrics": metrics_s,
            "looping_metrics": metrics_l,
            "rows": proto_rows,
        }

    # 3. Paired cloud baselines on exact same dev-60 cases
    paired_cloud = {}
    for j in DEFAULT_JUDGES:
        jst, jsp, jlt, jlp = [], [], [], []
        costs = []
        for it in items:
            rec = it["rec"]
            jp = args.data_root / judgment_rel_path(rec, j)
            if not jp.exists():
                continue
            parsed = parse_judgment_record(load_json(jp), judge_name=j)
            costs.append(parsed["cost_usd"])
            if rec["success_bin"] in (0, 1) and parsed["success_bin"] in (0, 1):
                jst.append(rec["success_bin"])
                jsp.append(parsed["success_bin"])
            if rec["looping_bin"] in (0, 1) and parsed["looping_bin"] in (0, 1):
                jlt.append(rec["looping_bin"])
                jlp.append(parsed["looping_bin"])
        paired_cloud[j] = {
            "cost_per_100_usd": round(float(np.mean(costs) * 100), 4) if costs else 0.0,
            "success": compute_binary_metrics(jst, jsp),
            "looping": compute_binary_metrics(jlt, jlp),
        }

    report = {
        "model": args.model,
        "provider": args.provider,
        "split": "dev",
        "n_cases": len(items),
        "standalone_text_only": {
            "total_latency_sec": round(float(sum(standalone_lats)), 2),
            "mean_latency_sec": round(float(np.mean(standalone_lats)), 3),
            "metrics": compute_binary_metrics(st, sp),
            "rows": standalone_rows,
        },
        "cascaded": cascaded_out,
        "paired_cloud_dev60": paired_cloud,
    }
    save_json(args.out, report)
    _plot_fig3(report, args.fig)
    print(f"\nSaved: {args.out} & {args.fig}")


if __name__ == "__main__":
    main()
