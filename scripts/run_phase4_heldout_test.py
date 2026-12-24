"""One-shot frozen Phase 4 held-out `test` evaluation (H1-H4 + 95% bootstrap CIs).

Enforces strict `--allow-test` guard per `docs/PREREG_V2_TEST.md`.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent_trace_qa.audit_baseline import compute_binary_metrics
from agent_trace_qa.blindspot_stress import run_blindspot_stress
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
from agent_trace_qa.triage_and_rerank import (
    _score_candidate,
    compute_best_of_k,
    compute_selective_triage_curve,
)


def _f1_fast(yt: np.ndarray, yp: np.ndarray) -> float:
    tp = np.sum((yt == 1) & (yp == 1))
    fp = np.sum((yt == 0) & (yp == 1))
    fn = np.sum((yt == 1) & (yp == 0))
    denom = 2 * tp + fp + fn
    return float(2 * tp / denom) if denom > 0 else 0.0


def bootstrap_f1_ci(
    y_true: list[int],
    y_pred: list[int],
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    if not y_true:
        return {"point": 0.0, "ci95": [0.0, 0.0]}
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    rng = np.random.default_rng(seed)
    n = len(yt)
    point = _f1_fast(yt, yp)
    boots = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[b] = _f1_fast(yt[idx], yp[idx])
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"point": round(point, 4), "ci95": [round(float(lo), 4), round(float(hi), 4)]}


def paired_bootstrap_f1_delta(
    y_true: list[int],
    y_pred_a: list[int],
    y_pred_b: list[int],
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute 95% paired bootstrap CI for F1(A) - F1(B)."""
    if not y_true:
        return {"delta": 0.0, "ci95": [0.0, 0.0]}
    yt = np.asarray(y_true, dtype=int)
    ya = np.asarray(y_pred_a, dtype=int)
    yb = np.asarray(y_pred_b, dtype=int)
    rng = np.random.default_rng(seed)
    n = len(yt)
    point = _f1_fast(yt, ya) - _f1_fast(yt, yb)
    deltas = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        deltas[b] = _f1_fast(yt[idx], ya[idx]) - _f1_fast(yt[idx], yb[idx])
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    return {"delta": round(float(point), 4), "ci95": [round(float(lo), 4), round(float(hi), 4)]}


def _load_ss(data_root: Path, rec: dict, traj: dict) -> dict[int, Path]:
    out: dict[int, Path] = {}
    for idx, s in enumerate(traj.get("steps") or []):
        rel = resolve_screenshot_rel_path(rec, s.get("screenshot_path"), idx)
        if rel and (data_root / rel).exists():
            out[idx] = data_root / rel
    return out


def plot_fig6_heldout(report: dict[str, Any], out_path: Path) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 9.5,
            "axes.titlesize": 11.2,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), gridspec_kw={"width_ratios": [1.22, 1.0, 1.18]})
    fig.patch.set_facecolor("#FFFFFF")

    # Panel A: Held-Out Success F1 (with 95% CI) & False-Pass Rate
    ax = axes[0]
    entries = [
        ("L1+Qwen4\n(text)", report["l2_cascaded"]["text_only"]["success"], report["bootstrap_ci"]["l1_qwen4_text_f1"]["ci95"]),
        ("L1+Qwen4\n(keyframe+box)", report["l2_cascaded"]["keyframe_bbox"]["success"], report["bootstrap_ci"]["l1_qwen4_bbox_f1"]["ci95"]),
    ]
    for jkey, lbl in [
        ("functional", "Env Rule\n($0)"),
        ("gpt-4o-mini-noscreen", "GPT-4o-mini\n($0.14)"),
        ("gpt-4o-noscreen", "GPT-4o\n($2.47)"),
        ("claude-3.7-sonnet-noscreen", "Claude 3.7\n($3.61)"),
    ]:
        if jkey in report["paired_cloud"]:
            entries.append((lbl, report["paired_cloud"][jkey]["success"], report["bootstrap_ci"]["cloud_f1"][jkey]["ci95"]))

    x = np.arange(len(entries))
    f1s = [(e[1].get("f1") or 0.0) * 100 for e in entries]
    fprs = [(e[1].get("false_pass_rate") or 0.0) * 100 for e in entries]
    yerr_lo = [max(0.0, f - e[2][0] * 100) for f, e in zip(f1s, entries)]
    yerr_hi = [max(0.0, e[2][1] * 100 - f) for f, e in zip(f1s, entries)]
    b1 = ax.bar(x - 0.19, f1s, 0.36, yerr=[yerr_lo, yerr_hi], capsize=2.5, error_kw={"lw": 0.9, "ecolor": "#0f172a"}, label="Success F1 (95% CI)", color="#1F8A70")
    b2 = ax.bar(x + 0.19, fprs, 0.36, label="False-Pass Rate (%) ↓", color="#DC2626")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.4, f"{h:.0f}", ha="center", va="bottom", fontsize=7.0)
    ax.axvline(1.5, color="#CBD5E1", linestyle=":", linewidth=1.3)
    ax.set_xticks(x)
    ax.set_xticklabels([e[0] for e in entries], fontsize=7.5)
    ax.set_ylim(0, 112)
    ax.set_ylabel("Percentage (%)")
    ax.set_title(f"A. Held-Out Test F1 & FPR (n={report['n_trajectories']})")
    ax.legend(frameon=False, fontsize=8.0, loc="upper left")
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    # Panel B: Selective Triage ROI Curve
    ax = axes[1]
    curve = report["l3_triage"]["curve"]
    xs = [pt["actual_review_rate"] * 100 for pt in curve]
    cfprs = [(pt["auto_false_pass_rate"] or 0.0) * 100 for pt in curve]
    cf1s = [(pt["effective_f1"] or 0.0) * 100 for pt in curve]
    ax.plot(xs, cfprs, marker="o", color="#DC2626", lw=2.1, label="Auto False-Pass (%) ↓")
    ax.plot(xs, cf1s, marker="s", color="#1F8A70", lw=2.1, label="Effective F1 (%) ↑")
    ax.axhline(8.0, color="#DC2626", linestyle="--", alpha=0.65, lw=1.2, label="H4 FPR Limit (8%)")
    ax.axvline(35.0, color="#64748B", linestyle=":", alpha=0.8, lw=1.2, label="Budget Limit (35%)")
    ax.set_xlabel("Human Review Rate (%)")
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(-2, 108)
    ax.set_xlim(-1, 52)
    ax.set_title("B. Held-Out Selective Triage ROI")
    ax.legend(frameon=False, fontsize=7.9, loc="center right")
    ax.grid(alpha=0.25, linestyle="--")

    # Panel C: Held-Out Best-of-K Task Success Rate
    ax = axes[2]
    bok = report["l3_best_of_k"]
    order = [
        ("mean_single_agent", "Mean\nSingle", "#94A3B8"),
        ("l1_only", "L1 Only\n($0)", "#60A5FA"),
        ("l1_plus_qwen4_text", "L1+Q4\n(text)", "#3B82F6"),
        ("l1_plus_qwen4_bbox", "L1+Q4\n(bbox)", "#1D4ED8"),
        ("gpt_4o_mini", "4o-mini\n($0.14)", "#F59E0B"),
        ("gpt_4o", "GPT-4o\n($2.47)", "#8B5CF6"),
        ("claude_3_7", "Claude\n($3.61)", "#EC4899"),
        ("oracle_pass_at_k", "Oracle\nPass@K", "#10B981"),
    ]
    names, rates, cols, lifts, keys = [], [], [], [], []
    for k, lbl, col in order:
        if k in bok["methods"]:
            names.append(lbl)
            rates.append(bok["methods"][k]["task_success_rate"] * 100)
            cols.append(col)
            lifts.append(bok["methods"][k]["lift_pp"])
            keys.append(k)
    xb = np.arange(len(names))
    bars = ax.bar(xb, rates, width=0.66, color=cols)
    for bar, lift, key in zip(bars, lifts, keys):
        h = bar.get_height()
        sub = ""
        if key not in ("mean_single_agent", "oracle_pass_at_k"):
            sub = f"\n({lift:+.1f}pp)"
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.4, f"{h:.1f}%{sub}", ha="center", va="bottom", fontsize=7.0)
    ax.set_xticks(xb)
    ax.set_xticklabels(names, fontsize=7.4)
    ax.set_ylim(0, max(rates + [60]) * 1.25)
    ax.set_ylabel("Task Success Rate (%)")
    ax.set_title(f"C. Held-Out Best-of-K (n={bok['n_tasks']} unseen tasks)")
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    verdicts = report["prereg_verdicts"]
    tag = " · ".join(f"{k}:{'PASS' if v['pass'] else 'FAIL'}" for k, v in verdicts.items())
    fig.suptitle(
        f"AgentTrace-QA · Phase 4 Frozen Held-Out Test Evaluation ({report['model']}, n={report['n_tasks']} tasks / {report['n_trajectories']} trajs)  [{tag}]",
        fontsize=11.8,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--allow-test", action="store_true")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data" / "raw" / "agent_reward_bench")
    parser.add_argument("--cohort-seed", type=int, default=None, help="Restrict evaluation to exact task-grouped cohort seed.")
    parser.add_argument("--exclude-seed", type=int, default=None, help="Exclude tasks from prior cohort seed (asserts 0 overlap).")
    parser.add_argument("--tasks-per-benchmark", type=int, default=7)
    parser.add_argument("--provider", choices=["openai_compat", "ollama"], default="openai_compat")
    parser.add_argument("--base-url", default="http://127.0.0.1:18080/v1")
    parser.add_argument("--model", default="qwen4-35b-a3b")
    parser.add_argument("--cache-db", type=Path, default=ROOT / "runs" / "judge_cache.sqlite")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "phase4_heldout_test_report.json")
    parser.add_argument("--fig", type=Path, default=ROOT / "outputs" / "figures" / "fig6_heldout_test_summary.png")
    parser.add_argument("--max-blindspot-clean", type=int, default=15)
    args = parser.parse_args()

    if not args.allow_test:
        raise SystemExit("Zero-leakage guard: pass --allow-test per docs/PREREG_V2_TEST.md.")
    if not wait_for_server(args.base_url, provider=args.provider, timeout=30):
        raise SystemExit(f"Local judge server not responding at {args.base_url}")

    annotations = load_annotations(args.data_root / "data" / "annotations.csv")
    splits = load_splits(args.data_root / "data" / "splits.csv")
    primaries = get_primary_annotations(annotations, splits, split_filter="test")

    if args.cohort_seed is not None:
        from agent_trace_qa.dataset import select_stratified_task_rows
        from agent_trace_qa.schema import unique_annotated_trajectories

        all_test = unique_annotated_trajectories(annotations, splits, split_filter="test")
        excl_ids: set[str] = set()
        if args.exclude_seed is not None:
            prev = select_stratified_task_rows(all_test, tasks_per_benchmark=args.tasks_per_benchmark, seed=args.exclude_seed)
            excl_ids = {r["norm_task_id"] for r in prev}
        cohort = select_stratified_task_rows(
            all_test,
            tasks_per_benchmark=args.tasks_per_benchmark,
            seed=args.cohort_seed,
            exclude_task_ids=excl_ids,
        )
        cohort_tids = {r["norm_task_id"] for r in cohort}
        assert len(excl_ids & cohort_tids) == 0, "Cohort overlap detected!"
        allowed_keys = {(r["benchmark"], r["model_name"], r["task_id"]) for r in cohort}
        records = [r for k, r in primaries.items() if k in allowed_keys and (args.data_root / traj_rel_path(r)).exists()]
        print(f"Cohort filter active: seed={args.cohort_seed}, excluded={len(excl_ids)} tasks from seed={args.exclude_seed}, overlap=0.")
    else:
        records = [r for r in primaries.values() if (args.data_root / traj_rel_path(r)).exists()]
    unique_tasks = sorted({(r["benchmark"], r["norm_task_id"]) for r in records})
    print(f"Loaded {len(records)} held-out TEST trajectories across {len(unique_tasks)} unique unseen tasks.")
    print("Benchmark counts:", dict(Counter(r["benchmark"] for r in records)))

    client = LocalJudgeClient(
        provider=args.provider,
        model=args.model,
        base_url=args.base_url,
        cache_path=args.cache_db,
    )

    # 1. Precompute L1 + load trajectories & screenshots
    items: list[dict[str, Any]] = []
    rule_counts: Counter[str] = Counter()
    loop_t, loop_p, rej_t_fail, rej_p_fail = [], [], [], []
    for rec in records:
        traj = load_json(args.data_root / traj_rel_path(rec))
        ss = _load_ss(args.data_root, rec, traj)
        l1 = audit_trajectory_l1(traj, screenshot_paths=ss or None)
        for rule in l1["triggered_rules"]:
            rule_counts[rule] += 1
        if rec["looping_bin"] in (0, 1):
            loop_t.append(rec["looping_bin"])
            loop_p.append(1 if l1["pred_looping"] else 0)
        if rec["success_bin"] in (0, 1):
            rej_t_fail.append(1 - rec["success_bin"])
            rej_p_fail.append(1 if l1["auto_reject_candidate"] else 0)
        items.append(
            {
                "rec": rec,
                "traj": traj,
                "ss": ss,
                "l1": l1,
                "case_id": f"{rec['benchmark']}|{rec['model_name']}|{rec['task_id']}",
            }
        )

    l1_loop_m = compute_binary_metrics(loop_t, loop_p)
    l1_rej_m = compute_binary_metrics(rej_t_fail, rej_p_fail)
    l1_rej_cov = (
        round((l1_rej_m["tp"] + l1_rej_m["fp"]) / l1_rej_m["n"], 4)
        if l1_rej_m.get("n", 0) > 0
        else 0.0
    )
    l1_rej_m["coverage_0_token"] = l1_rej_cov
    print(f"\n[L1 TEST] Looping: {l1_loop_m}")
    print(f"[L1 TEST] Auto-Reject (vs Fail): {l1_rej_m}")

    # 2. Cascaded L1 -> Qwen4-35B on L1-surviving cases (`text_only` and `keyframe_bbox`)
    n_surv = sum(1 for it in items if not it["l1"]["auto_reject_candidate"])
    cascaded: dict[str, Any] = {}
    pred_maps: dict[str, dict[str, dict[str, Any]]] = {}
    for proto in ("text_only", "keyframe_bbox"):
        print(f"\n[L2 TEST] Cascaded L1 -> {args.model} {proto} (calling LLM on {n_surv}/{len(items)}) ...")
        st, sp, lt, lp = [], [], [], []
        lat_sum = 0.0
        n_calls = 0
        pmap: dict[str, dict[str, Any]] = {}
        for it in items:
            rec, l1 = it["rec"], it["l1"]
            if l1["auto_reject_candidate"]:
                parsed = {
                    "success_bin": 0,
                    "looping_bin": 1 if l1["pred_looping"] else 0,
                    "side_effect_bin": 1 if l1["side_effect_risk"] else 0,
                    "optimality_int": 1,
                    "confidence": 99,
                    "reasoning": f"L1 auto-reject: {', '.join(l1['triggered_rules'])}",
                    "parse_ok": True,
                }
            else:
                n_calls += 1
                res = client.judge_trajectory(
                    it["traj"],
                    protocol=proto,
                    screenshot_paths=it["ss"] if proto != "text_only" else None,
                    case_id=it["case_id"],
                )
                parsed = res["parsed"]
                lat_sum += res["latency_sec"]
                if n_calls % 10 == 0 or n_calls == n_surv:
                    print(f"  [{n_calls}/{n_surv}] {rec['task_id'][:44]} | lat={res['latency_sec']:.2f}s | pred={parsed['success_bin']} human={rec['success_bin']} conf={parsed.get('confidence')}")
            pmap[it["case_id"]] = parsed
            if rec["success_bin"] in (0, 1) and parsed["success_bin"] in (0, 1):
                st.append(rec["success_bin"])
                sp.append(parsed["success_bin"])
            if rec["looping_bin"] in (0, 1) and parsed["looping_bin"] in (0, 1):
                lt.append(rec["looping_bin"])
                lp.append(parsed["looping_bin"])
        pred_maps[proto] = pmap
        cascaded[proto] = {
            "n_llm_calls": n_calls,
            "n_l1_auto_rejected": len(items) - n_calls,
            "total_latency_sec": round(lat_sum, 2),
            "mean_llm_latency_sec": round(lat_sum / max(1, n_calls), 3),
            "success": compute_binary_metrics(st, sp),
            "looping": compute_binary_metrics(lt, lp),
        }
        print(f"  => {proto}: Success={cascaded[proto]['success']} | GPU={lat_sum:.1f}s")

    # 3. Paired cloud judge baselines on exact same test cohort
    paired_cloud: dict[str, Any] = {}
    cloud_maps: dict[str, dict[str, dict[str, Any]]] = {}
    for j in DEFAULT_JUDGES:
        jst, jsp, jlt, jlp, costs = [], [], [], [], []
        cmap: dict[str, dict[str, Any]] = {}
        for it in items:
            rec = it["rec"]
            jp = args.data_root / judgment_rel_path(rec, j)
            if not jp.exists():
                continue
            parsed = parse_judgment_record(load_json(jp), judge_name=j)
            cmap[it["case_id"]] = parsed
            costs.append(parsed["cost_usd"])
            if rec["success_bin"] in (0, 1) and parsed["success_bin"] in (0, 1):
                jst.append(rec["success_bin"])
                jsp.append(parsed["success_bin"])
            if rec["looping_bin"] in (0, 1) and parsed["looping_bin"] in (0, 1):
                jlt.append(rec["looping_bin"])
                jlp.append(parsed["looping_bin"])
        cloud_maps[j] = cmap
        paired_cloud[j] = {
            "n_found": len(cmap),
            "cost_per_100_usd": round(float(np.mean(costs) * 100), 4) if costs else 0.0,
            "success": compute_binary_metrics(jst, jsp),
            "looping": compute_binary_metrics(jlt, jlp),
        }

    # 4. Paired bootstrap 95% CIs on common valid success-labeled trajectories
    def _aligned_arrays(pred_map: dict[str, dict[str, Any]]):
        yt, yp = [], []
        for it in items:
            hs = it["rec"]["success_bin"]
            pr = (pred_map.get(it["case_id"]) or {}).get("success_bin")
            if hs in (0, 1) and pr in (0, 1):
                yt.append(hs)
                yp.append(pr)
        return yt, yp

    def _paired_three(map_a: dict[str, dict[str, Any]], map_b: dict[str, dict[str, Any]]):
        yt, ya, yb = [], [], []
        for it in items:
            hs = it["rec"]["success_bin"]
            pa = (map_a.get(it["case_id"]) or {}).get("success_bin")
            pb = (map_b.get(it["case_id"]) or {}).get("success_bin")
            if hs in (0, 1) and pa in (0, 1) and pb in (0, 1):
                yt.append(hs)
                ya.append(pa)
                yb.append(pb)
        return yt, ya, yb

    yt_bbox, yp_bbox = _aligned_arrays(pred_maps["keyframe_bbox"])
    yt_text, yp_text = _aligned_arrays(pred_maps["text_only"])
    cloud_ci = {}
    for j in DEFAULT_JUDGES:
        jyt, jyp = _aligned_arrays(cloud_maps[j])
        cloud_ci[j] = bootstrap_f1_ci(jyt, jyp)

    delta_vs_mini = paired_bootstrap_f1_delta(*_paired_three(pred_maps["keyframe_bbox"], cloud_maps["gpt-4o-mini-noscreen"]))
    delta_vs_4o = paired_bootstrap_f1_delta(*_paired_three(pred_maps["keyframe_bbox"], cloud_maps["gpt-4o-noscreen"]))
    delta_vs_claude = paired_bootstrap_f1_delta(*_paired_three(pred_maps["keyframe_bbox"], cloud_maps["claude-3.7-sonnet-noscreen"]))

    bootstrap_out = {
        "l1_qwen4_bbox_f1": bootstrap_f1_ci(yt_bbox, yp_bbox),
        "l1_qwen4_text_f1": bootstrap_f1_ci(yt_text, yp_text),
        "cloud_f1": cloud_ci,
        "bbox_minus_gpt4o_mini_f1": delta_vs_mini,
        "bbox_minus_gpt4o_f1": delta_vs_4o,
        "bbox_minus_claude37_f1": delta_vs_claude,
    }

    # 5. Held-out blind-spot stress test on unseen clean Successful test cases
    clean_test = [
        {
            "case_id": it["case_id"],
            "benchmark": it["rec"]["benchmark"],
            "traj": it["traj"],
            "screenshot_paths": it["ss"],
        }
        for it in items
        if it["rec"]["success_bin"] == 1
    ][: args.max_blindspot_clean]
    print(f"\n[BLINDSPOT TEST] Running on {len(clean_test)} unseen clean Successful test cases ...")
    blindspot_report = run_blindspot_stress(clean_test, client, protocols=("keyframe_bbox",))

    # 6. L3 Selective Triage ROI & Best-of-K across all 28 unseen test tasks
    l3_cases = []
    for it in items:
        rec, l1 = it["rec"], it["l1"]
        l3_cases.append(
            {
                "case_id": it["case_id"],
                "norm_task_id": rec["norm_task_id"],
                "benchmark": rec["benchmark"],
                "model_name": rec["model_name"],
                "human_success": rec["success_bin"],
                "human_side_effect": rec["side_effect_bin"],
                "l1_auto_reject": l1["auto_reject_candidate"],
                "l1_side_effect_risk": l1["side_effect_risk"],
                "l1_triggered_rules": l1["triggered_rules"],
                "l1_risk_score": l1["risk_score"],
                "qwen_text_only": pred_maps["text_only"].get(it["case_id"]),
                "qwen_keyframe_bbox": pred_maps["keyframe_bbox"].get(it["case_id"]),
                "cloud": {j: cloud_maps[j].get(it["case_id"]) for j in DEFAULT_JUDGES},
            }
        )
    triage = compute_selective_triage_curve(l3_cases)
    bok = compute_best_of_k(
        l3_cases,
        {
            "l1_only": lambda c: -10.0 if c["l1_auto_reject"] else -float(c["l1_risk_score"]),
            "l1_plus_qwen4_text": lambda c: _score_candidate(c["qwen_text_only"], c["l1_auto_reject"], c["l1_risk_score"], True),
            "l1_plus_qwen4_bbox": lambda c: _score_candidate(c["qwen_keyframe_bbox"], c["l1_auto_reject"], c["l1_risk_score"], True),
            "functional": lambda c: _score_candidate(c["cloud"].get("functional")),
            "gpt_4o_mini": lambda c: _score_candidate(c["cloud"].get("gpt-4o-mini-noscreen")),
            "gpt_4o": lambda c: _score_candidate(c["cloud"].get("gpt-4o-noscreen")),
            "claude_3_7": lambda c: _score_candidate(c["cloud"].get("claude-3.7-sonnet-noscreen")),
        },
        min_k=2,
    )

    # 7. Exact Pre-Registered H1-H4 Verdicts
    h1_pass = (l1_loop_m.get("f1", 0.0) >= 0.65) and (l1_loop_m.get("recall", 0.0) >= 0.60)
    h2_pass = (l1_rej_m.get("precision", 0.0) >= 0.90) and (l1_rej_cov >= 0.25)
    bbox_f1 = cascaded["keyframe_bbox"]["success"].get("f1", 0.0)
    mini_f1 = paired_cloud["gpt-4o-mini-noscreen"]["success"].get("f1", 0.0)
    bs_mean = blindspot_report["protocols"]["keyframe_bbox"]["mean_blindspot_recall"]
    h3_pass = (bbox_f1 >= mini_f1 - 0.05) and (bs_mean >= 0.70)
    at35 = triage.get("at_35_pct") or {}
    fpr35 = at35.get("auto_false_pass_rate")
    q4_lift = (bok["methods"].get("l1_plus_qwen4_bbox") or {}).get("lift_pp", 0.0)
    h4_pass = (fpr35 is not None and fpr35 <= 0.08) and (q4_lift >= 5.0)

    verdicts = {
        "H1": {"pass": bool(h1_pass), "looping_f1": l1_loop_m.get("f1"), "looping_recall": l1_loop_m.get("recall"), "threshold": "F1>=0.65 & Recall>=0.60"},
        "H2": {"pass": bool(h2_pass), "auto_reject_precision": l1_rej_m.get("precision"), "coverage_0_token": l1_rej_cov, "threshold": "Precision>=0.90 & Coverage>=0.25"},
        "H3": {"pass": bool(h3_pass), "bbox_f1": bbox_f1, "gpt4o_mini_f1": mini_f1, "mean_blindspot_recall": bs_mean, "threshold": "F1>=mini-0.05 & BlindSpot>=0.70"},
        "H4": {"pass": bool(h4_pass), "auto_fpr_at_35": fpr35, "best_of_k_lift_pp": q4_lift, "threshold": "FPR@35%<=0.08 & Lift>=+5.0pp"},
    }

    report = {
        "version": "v0.5",
        "split": "test_held_out",
        "cohort_seed": args.cohort_seed,
        "exclude_seed": args.exclude_seed,
        "model": args.model,
        "provider": args.provider,
        "n_tasks": len(unique_tasks),
        "n_trajectories": len(items),
        "benchmark_counts": dict(Counter(it["rec"]["benchmark"] for it in items)),
        "l1_rule_trigger_counts": dict(rule_counts.most_common()),
        "l1_looping": l1_loop_m,
        "l1_auto_reject_on_failure": l1_rej_m,
        "l2_cascaded": cascaded,
        "paired_cloud": paired_cloud,
        "bootstrap_ci": bootstrap_out,
        "blindspot_unseen_test": blindspot_report,
        "l3_triage": triage,
        "l3_best_of_k": bok,
        "prereg_verdicts": verdicts,
    }
    save_json(args.out, report)
    plot_fig6_heldout(report, args.fig)

    print("\n================ HELD-OUT TEST VERDICTS (PREREG_V2_TEST) ================")
    print(json.dumps(verdicts, indent=2))
    print("Bootstrap CIs:", json.dumps(bootstrap_out, indent=2))
    print(f"Saved: {args.out} & {args.fig}")


if __name__ == "__main__":
    main()
