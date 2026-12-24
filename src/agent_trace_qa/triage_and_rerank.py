"""L3 selective automation risk triage ROI curve & Best-of-K downstream lift."""

from __future__ import annotations

from collections import defaultdict
from typing import Any
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .audit_baseline import compute_binary_metrics


def _compute_escalation_score(case: dict[str, Any]) -> tuple[float, list[str]]:
    """Compute human-review escalation priority for a non-auto-rejected case."""
    reasons: list[str] = []
    if case.get("l1_auto_reject"):
        return (-1.0, ["l1_auto_reject"])

    score = 0.0
    kb = case.get("qwen_keyframe_bbox") or {}
    to = case.get("qwen_text_only") or {}

    if case.get("l1_side_effect_risk"):
        score += 2.0
        reasons.append("l1_side_effect_risk")
    if "state_rollback_to_initial" in (case.get("l1_triggered_rules") or []):
        score += 1.8
        reasons.append("state_rollback_to_initial")
    if kb.get("side_effect_bin") == 1 or to.get("side_effect_bin") == 1:
        score += 2.2
        reasons.append("l2_side_effect_flag")
    if (
        kb.get("success_bin") in (0, 1)
        and to.get("success_bin") in (0, 1)
        and kb.get("success_bin") != to.get("success_bin")
    ):
        score += 2.5
        reasons.append("protocol_disagreement")

    conf = kb.get("confidence")
    if isinstance(conf, (int, float)):
        # Lower confidence => higher priority
        if conf < 85:
            score += (85.0 - float(conf)) / 30.0
            reasons.append(f"low_conf({int(conf)})")
        else:
            score += (100.0 - float(conf)) / 100.0
    else:
        score += 0.3

    l1_risk = float(case.get("l1_risk_score") or 0.0)
    if 0.2 <= l1_risk <= 0.65:
        score += 0.6
        reasons.append("borderline_l1_risk")
    else:
        score += l1_risk * 0.4

    # Slight extra caution when judge predicts pass (false pass is costlier than false reject)
    if kb.get("success_bin") == 1:
        score += 0.35

    return (round(score, 4), reasons)


def compute_selective_triage_curve(
    cases: list[dict[str, Any]],
    budgets_pct: list[int] | None = None,
) -> dict[str, Any]:
    """Sweep human review budgets (0%..50%) and compute False-Pass, F1 & Side-Effect catch."""
    budgets = budgets_pct or list(range(0, 55, 5))
    n = len(cases)
    if n == 0:
        return {"n": 0, "curve": [], "h4_at_35": None}

    scored = []
    for c in cases:
        esc_score, reasons = _compute_escalation_score(c)
        kb = c.get("qwen_keyframe_bbox") or {}
        if c.get("l1_auto_reject"):
            auto_pred = 0
        else:
            p = kb.get("success_bin")
            auto_pred = int(p) if p in (0, 1) else 0
        scored.append(
            {
                "case_id": c["case_id"],
                "human_success": c["human_success"],
                "human_side_effect": c.get("human_side_effect"),
                "auto_pred": auto_pred,
                "l1_auto_reject": bool(c.get("l1_auto_reject")),
                "l1_side_effect_risk": bool(c.get("l1_side_effect_risk")),
                "l2_side_effect": (kb.get("side_effect_bin") == 1),
                "escalation_score": esc_score,
                "escalation_reasons": reasons,
            }
        )

    # Sort eligible (non-auto-reject) cases by escalation priority descending
    eligible = sorted(
        [s for s in scored if not s["l1_auto_reject"]],
        key=lambda x: (-x["escalation_score"], x["case_id"]),
    )

    curve = []
    for b_pct in budgets:
        k_review = min(len(eligible), int(round(n * (b_pct / 100.0))))
        reviewed_ids = {x["case_id"] for x in eligible[:k_review]}

        eff_t, eff_p = [], []
        auto_t, auto_p = [], []
        se_total = 0
        se_caught = 0

        for s in scored:
            hs = s["human_success"]
            is_rev = s["case_id"] in reviewed_ids
            if hs in (0, 1):
                eff_t.append(hs)
                eff_p.append(hs if is_rev else s["auto_pred"])
                if not is_rev:
                    auto_t.append(hs)
                    auto_p.append(s["auto_pred"])
            if s["human_side_effect"] == 1:
                se_total += 1
                if is_rev or s["l1_side_effect_risk"] or s["l2_side_effect"] or s["auto_pred"] == 0:
                    se_caught += 1

        auto_m = compute_binary_metrics(auto_t, auto_p)
        eff_m = compute_binary_metrics(eff_t, eff_p)
        curve.append(
            {
                "review_budget_pct": b_pct,
                "actual_review_rate": round(k_review / n, 4),
                "n_reviewed": k_review,
                "n_auto_handled": n - k_review,
                "auto_false_pass_rate": auto_m.get("false_pass_rate"),
                "effective_f1": eff_m.get("f1"),
                "effective_accuracy": eff_m.get("accuracy"),
                "effective_false_pass_rate": eff_m.get("false_pass_rate"),
                "side_effect_catch_rate": round(se_caught / se_total, 4) if se_total else None,
            }
        )

    at_35 = next((pt for pt in curve if pt["review_budget_pct"] == 35), None)
    return {
        "n": n,
        "n_l1_auto_rejected": sum(1 for s in scored if s["l1_auto_reject"]),
        "curve": curve,
        "at_35_pct": at_35,
    }


def _score_candidate(
    verdict: dict[str, Any] | None,
    l1_auto_reject: bool = False,
    l1_risk_score: float = 0.0,
    use_l1_gate: bool = False,
) -> float:
    if use_l1_gate and l1_auto_reject:
        return -10.0 - l1_risk_score
    if not verdict:
        return -1.0 - l1_risk_score * 0.5
    succ = verdict.get("success_bin")
    succ_val = float(succ) if succ in (0, 1) else 0.0
    opt = verdict.get("optimality_int")
    opt_val = float(opt) if isinstance(opt, (int, float)) else 2.0
    side = verdict.get("side_effect_bin")
    side_val = float(side) if side in (0, 1) else 0.0
    conf = verdict.get("confidence")
    conf_val = float(conf) if isinstance(conf, (int, float)) else 70.0
    return succ_val * 4.0 + opt_val * 0.5 - side_val * 1.5 + conf_val / 200.0 - l1_risk_score * 0.5


def compute_best_of_k(
    cases: list[dict[str, Any]],
    methods: dict[str, Any],
    min_k: int = 2,
) -> dict[str, Any]:
    """Evaluate downstream Best-of-K task selection lift vs. mean single-agent & Oracle.

    `methods` maps method_name -> callable(case_dict) -> float score.
    """
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in cases:
        if c.get("human_success") in (0, 1):
            by_task[c["norm_task_id"]].append(c)

    multi_tasks = {tid: cs for tid, cs in sorted(by_task.items()) if len(cs) >= min_k}
    n_tasks = len(multi_tasks)
    if n_tasks == 0:
        return {"n_tasks": 0, "methods": {}}

    mean_single = float(
        np.mean([np.mean([c["human_success"] for c in cs]) for cs in multi_tasks.values()])
    )
    oracle = float(
        np.mean([max(c["human_success"] for c in cs) for cs in multi_tasks.values()])
    )
    gap = oracle - mean_single

    out_methods: dict[str, Any] = {
        "mean_single_agent": {
            "task_success_rate": round(mean_single, 4),
            "lift_pp": 0.0,
            "gap_recovery_pct": 0.0,
        }
    }

    for name, scorer in methods.items():
        picks = []
        for tid, cs in multi_tasks.items():
            # Break exact ties by averaging expected human_success among tied top-scored items
            scored_pairs = [(float(scorer(c)), c["human_success"]) for c in cs]
            max_score = max(s for s, _ in scored_pairs)
            tied = [hs for s, hs in scored_pairs if abs(s - max_score) < 1e-9]
            picks.append(float(np.mean(tied)))
        rate = float(np.mean(picks))
        lift_pp = (rate - mean_single) * 100.0
        rec_pct = ((rate - mean_single) / gap * 100.0) if gap > 1e-9 else 0.0
        out_methods[name] = {
            "task_success_rate": round(rate, 4),
            "lift_pp": round(lift_pp, 2),
            "gap_recovery_pct": round(rec_pct, 1),
        }

    out_methods["oracle_pass_at_k"] = {
        "task_success_rate": round(oracle, 4),
        "lift_pp": round(gap * 100.0, 2),
        "gap_recovery_pct": 100.0,
    }

    return {
        "n_tasks": n_tasks,
        "min_k": min_k,
        "mean_k": round(float(np.mean([len(cs) for cs in multi_tasks.values()])), 2),
        "methods": out_methods,
    }


def evaluate_l3_triage_and_rerank(
    dev60_cases: list[dict[str, Any]],
    dev196_cloud_cases: list[dict[str, Any]],
) -> dict[str, Any]:
    """Run complete L3 selective triage ROI curve + Best-of-K lift (dev-60 & full dev-196)."""
    triage = compute_selective_triage_curve(dev60_cases)

    dev60_methods = {
        "l1_only": lambda c: -10.0 if c.get("l1_auto_reject") else -float(c.get("l1_risk_score") or 0.0),
        "l1_plus_qwen4_text": lambda c: _score_candidate(
            c.get("qwen_text_only"),
            l1_auto_reject=bool(c.get("l1_auto_reject")),
            l1_risk_score=float(c.get("l1_risk_score") or 0.0),
            use_l1_gate=True,
        ),
        "l1_plus_qwen4_bbox": lambda c: _score_candidate(
            c.get("qwen_keyframe_bbox"),
            l1_auto_reject=bool(c.get("l1_auto_reject")),
            l1_risk_score=float(c.get("l1_risk_score") or 0.0),
            use_l1_gate=True,
        ),
        "functional": lambda c: _score_candidate(c.get("cloud", {}).get("functional")),
        "gpt_4o_mini": lambda c: _score_candidate(c.get("cloud", {}).get("gpt-4o-mini-noscreen")),
        "gpt_4o": lambda c: _score_candidate(c.get("cloud", {}).get("gpt-4o-noscreen")),
        "claude_3_7": lambda c: _score_candidate(c.get("cloud", {}).get("claude-3.7-sonnet-noscreen")),
    }
    bok_dev60 = compute_best_of_k(dev60_cases, dev60_methods, min_k=2)

    dev196_methods = {
        "functional": lambda c: _score_candidate(c.get("cloud", {}).get("functional")),
        "gpt_4o_mini": lambda c: _score_candidate(c.get("cloud", {}).get("gpt-4o-mini-noscreen")),
        "gpt_4o": lambda c: _score_candidate(c.get("cloud", {}).get("gpt-4o-noscreen")),
        "claude_3_7": lambda c: _score_candidate(c.get("cloud", {}).get("claude-3.7-sonnet-noscreen")),
    }
    bok_dev196 = compute_best_of_k(dev196_cloud_cases, dev196_methods, min_k=2)

    at35 = triage.get("at_35_pct") or {}
    auto_fpr_35 = at35.get("auto_false_pass_rate")
    qwen_lift = (bok_dev60["methods"].get("l1_plus_qwen4_bbox") or {}).get("lift_pp", 0.0)
    h4_check = {
        "auto_false_pass_rate_at_35pct": auto_fpr_35,
        "best_of_k_lift_pp_qwen4_bbox": qwen_lift,
        "fpr_pass": (auto_fpr_35 is not None and auto_fpr_35 <= 0.08),
        "lift_pass": qwen_lift >= 5.0,
        "overall_pass": (auto_fpr_35 is not None and auto_fpr_35 <= 0.08 and qwen_lift >= 5.0),
    }

    return {
        "selective_triage_dev60": triage,
        "best_of_k_dev60": bok_dev60,
        "best_of_k_dev196_cloud_ref": bok_dev196,
        "prereg_h4_dev_check": h4_check,
    }


def plot_fig5_triage_and_bok(report: dict[str, Any], out_path: Path) -> None:
    """Render 2-panel L3 figure: Selective Triage ROI curve & Best-of-K Task Success Lift."""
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
    fig, axes = plt.subplots(1, 2, figsize=(14.4, 5.2), gridspec_kw={"width_ratios": [1.05, 1.15]})
    fig.patch.set_facecolor("#FFFFFF")

    # Panel A: Selective Triage ROI curve
    ax = axes[0]
    curve = report["selective_triage_dev60"]["curve"]
    xs = [pt["actual_review_rate"] * 100 for pt in curve]
    fprs = [(pt["auto_false_pass_rate"] or 0.0) * 100 for pt in curve]
    f1s = [(pt["effective_f1"] or 0.0) * 100 for pt in curve]

    l1 = ax.plot(xs, fprs, marker="o", color="#DC2626", linewidth=2.2, label="Auto False-Pass Rate (%) ↓")
    l2 = ax.plot(xs, f1s, marker="s", color="#1F8A70", linewidth=2.2, label="Effective System F1 (%) ↑")
    ax.axhline(8.0, color="#DC2626", linestyle="--", alpha=0.65, linewidth=1.2, label="PREREG H4 FPR Limit (8%)")
    ax.axvline(35.0, color="#64748B", linestyle=":", alpha=0.8, linewidth=1.2, label="Budget Limit (35%)")
    ax.set_xlabel("Human Review Rate (% of trajectories)")
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(-2, 106)
    ax.set_xlim(-1, 52)
    ax.set_title(f"A. Selective Triage ROI (L1 + Qwen4-35B, n={report['selective_triage_dev60']['n']})")
    ax.legend(frameon=False, fontsize=8.3, loc="center right")
    ax.grid(alpha=0.25, linestyle="--")

    # Panel B: Best-of-K Downstream Success Rate
    ax = axes[1]
    bok = report["best_of_k_dev60"]
    order = [
        ("mean_single_agent", "Mean Single\nAgent", "#94A3B8"),
        ("l1_only", "L1 Only\n($0)", "#60A5FA"),
        ("l1_plus_qwen4_text", "L1+Qwen4\n(text)", "#3B82F6"),
        ("l1_plus_qwen4_bbox", "L1+Qwen4\n(keyframe)", "#1D4ED8"),
        ("gpt_4o_mini", "GPT-4o-mini\n($0.14)", "#F59E0B"),
        ("gpt_4o", "GPT-4o\n($2.47)", "#8B5CF6"),
        ("claude_3_7", "Claude 3.7\n($3.61)", "#EC4899"),
        ("oracle_pass_at_k", "Oracle\nPass@K", "#10B981"),
    ]
    names, rates, cols, lifts = [], [], [], []
    for key, lbl, col in order:
        if key in bok["methods"]:
            m = bok["methods"][key]
            names.append(lbl)
            rates.append(m["task_success_rate"] * 100)
            cols.append(col)
            lifts.append(m["lift_pp"])
    xb = np.arange(len(names))
    bars = ax.bar(xb, rates, width=0.66, color=cols)
    for bar, lift, key in zip(bars, lifts, [o[0] for o in order if o[0] in bok["methods"]]):
        h = bar.get_height()
        sub = f"\n(+{lift:.1f}pp)" if key not in ("mean_single_agent", "oracle_pass_at_k") and lift >= 0 else ""
        if lift < 0:
            sub = f"\n({lift:.1f}pp)"
        ax.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"{h:.1f}%{sub}", ha="center", va="bottom", fontsize=7.6)
    ax.set_xticks(xb)
    ax.set_xticklabels(names, fontsize=8.0)
    ax.set_ylim(0, max(rates + [60]) * 1.24)
    ax.set_ylabel("Task Success Rate (%)")
    ax.set_title(f"B. Downstream Best-of-K Selection (n={bok['n_tasks']} multi-agent tasks, dev)")
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    h4 = report["prereg_h4_dev_check"]
    fig.suptitle(
        f"AgentTrace-QA · Phase 3 L3 Risk Triage & Best-of-K Lift "
        f"(H4 dev check: FPR@35%={((h4['auto_false_pass_rate_at_35pct'] or 0)*100):.1f}%, "
        f"Lift={h4['best_of_k_lift_pp_qwen4_bbox']:+.1f}pp)",
        fontsize=12.5,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
