"""Phase 1 dataset inventory, human inter-rater reliability (Cohen's kappa), and cloud baseline audit."""

from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import cohen_kappa_score, precision_recall_fscore_support

from .schema import (
    get_primary_annotations,
    judgment_rel_path,
    load_annotations,
    load_json,
    load_splits,
    normalize_task_id,
    numerize_label,
    parse_judgment_record,
    save_json,
)


def compute_binary_metrics(y_true: list[int], y_pred: list[int]) -> dict[str, Any]:
    """Compute binary classification metrics where positive class = 1."""
    if not y_true:
        return {"n": 0}
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    tp = int(np.sum((yt == 1) & (yp == 1)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    tn = int(np.sum((yt == 0) & (yp == 0)))
    fn = int(np.sum((yt == 1) & (yp == 0)))
    acc = float(np.mean(yt == yp))
    prec, rec, f1, _ = precision_recall_fscore_support(
        yt, yp, average="binary", zero_division=0
    )
    # False-pass rate = P(pred=1 | true=0) (how often a failure is falsely passed)
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else None
    # True-negative rate (failure recall / catch rate)
    fail_recall = float(tn / (fp + tn)) if (fp + tn) > 0 else None
    return {
        "n": int(len(yt)),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "accuracy": round(acc, 4),
        "precision": round(float(prec), 4),
        "recall": round(float(rec), 4),
        "f1": round(float(f1), 4),
        "false_pass_rate": round(fpr, 4) if fpr is not None else None,
        "failure_catch_rate": round(fail_recall, 4) if fail_recall is not None else None,
    }


def compute_human_irr(annotations: list[dict[str, str]]) -> dict[str, Any]:
    """Compute Human-vs-Human agreement & Cohen's kappa on double-annotated trajectories."""
    grouped: dict[tuple[str, str, str], list[dict[str, str]]] = defaultdict(list)
    for row in annotations:
        key = (row["benchmark"], row["model_name"], row["task_id"])
        grouped[key].append(row)

    multi_keys = [k for k, v in grouped.items() if len(v) >= 2]
    fields = [
        ("trajectory_success", "binary"),
        ("trajectory_looping", "binary"),
        ("trajectory_side_effect", "binary"),
        ("trajectory_optimality", "ordinal"),
    ]
    results: dict[str, Any] = {
        "n_unique_trajectories": len(grouped),
        "n_total_annotations": len(annotations),
        "n_double_annotated": len(multi_keys),
        "fields": {},
    }

    for field, ftype in fields:
        a_vals: list[int] = []
        b_vals: list[int] = []
        n_skipped = 0
        for key in multi_keys:
            r1, r2 = grouped[key][0], grouped[key][1]
            v1 = numerize_label(r1.get(field))
            v2 = numerize_label(r2.get(field))
            if v1 is None or v2 is None:
                n_skipped += 1
                continue
            a_vals.append(v1)
            b_vals.append(v2)
        if not a_vals:
            results["fields"][field] = {"n_pairs": 0, "n_skipped": n_skipped}
            continue
        labels = [0, 1] if ftype == "binary" else [1, 2, 3, 4]
        raw_agree = float(np.mean(np.array(a_vals) == np.array(b_vals)))
        # Avoid NaN when both annotators assign the exact same single label to every pair
        if len(set(a_vals) | set(b_vals)) == 1:
            kappa = 1.0
        else:
            kappa = float(cohen_kappa_score(a_vals, b_vals, labels=labels))
        entry: dict[str, Any] = {
            "n_pairs": len(a_vals),
            "n_skipped_unsure": n_skipped,
            "raw_agreement": round(raw_agree, 4),
            "cohen_kappa": round(kappa, 4),
        }
        if ftype == "ordinal":
            if len(set(a_vals) | set(b_vals)) == 1:
                w_kappa = 1.0
            else:
                w_kappa = float(
                    cohen_kappa_score(a_vals, b_vals, labels=labels, weights="quadratic")
                )
            entry["quadratic_weighted_kappa"] = round(w_kappa, 4)
        results["fields"][field] = entry

    return results


def compute_dataset_inventory(
    annotations: list[dict[str, str]], splits: dict[str, str]
) -> dict[str, Any]:
    """Summarize failure/loop/side-effect rates across benchmarks, models, and splits."""
    primaries = get_primary_annotations(annotations, splits)
    by_bench: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_model: dict[str, list[dict[str, Any]]] = defaultdict(list)
    by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for rec in primaries.values():
        by_bench[rec["benchmark"]].append(rec)
        by_model[rec["model_name"]].append(rec)
        by_split[rec["split"]].append(rec)

    def _summarize(recs: list[dict[str, Any]]) -> dict[str, Any]:
        succ = [r["success_bin"] for r in recs if r["success_bin"] in (0, 1)]
        loop = [r["looping_bin"] for r in recs if r["looping_bin"] in (0, 1)]
        side = [r["side_effect_bin"] for r in recs if r["side_effect_bin"] in (0, 1)]
        opt = [r["optimality_int"] for r in recs if r["optimality_int"] in (1, 2, 3, 4)]
        return {
            "n": len(recs),
            "success_rate": round(float(np.mean(succ)), 4) if succ else None,
            "failure_rate": round(float(1.0 - np.mean(succ)), 4) if succ else None,
            "looping_rate": round(float(np.mean(loop)), 4) if loop else None,
            "side_effect_rate": round(float(np.mean(side)), 4) if side else None,
            "mean_optimality": round(float(np.mean(opt)), 4) if opt else None,
            "n_unsure_success": sum(1 for r in recs if r["success_bin"] is None),
        }

    # Count multi-model task coverage (for Best-of-K planning)
    task_models: dict[tuple[str, str], set[str]] = defaultdict(set)
    for rec in primaries.values():
        task_models[(rec["split"], rec["norm_task_id"])].add(rec["model_name"])
    multi_k_dist = Counter(len(v) for v in task_models.values())

    return {
        "overall": _summarize(list(primaries.values())),
        "by_benchmark": {k: _summarize(v) for k, v in sorted(by_bench.items())},
        "by_model": {k: _summarize(v) for k, v in sorted(by_model.items())},
        "by_split": {k: _summarize(v) for k, v in sorted(by_split.items())},
        "task_agent_multiplicity": {
            "dev": dict(
                sorted(
                    Counter(
                        len(v) for (sp, _), v in task_models.items() if sp == "dev"
                    ).items()
                )
            ),
            "test": dict(
                sorted(
                    Counter(
                        len(v) for (sp, _), v in task_models.items() if sp == "test"
                    ).items()
                )
            ),
            "all": dict(sorted(multi_k_dist.items())),
        },
        "split_unique_tasks": {
            "dev": sum(1 for (sp, _) in task_models if sp == "dev"),
            "test": sum(1 for (sp, _) in task_models if sp == "test"),
        },
    }


def evaluate_downloaded_judges(
    data_root: Path,
    annotations: list[dict[str, str]],
    splits: dict[str, str],
    split: str,
    judges: list[str],
) -> dict[str, Any]:
    """Evaluate downloaded cloud/functional judge JSONs on the requested split."""
    primaries = get_primary_annotations(annotations, splits, split_filter=split)
    out: dict[str, Any] = {}
    for j in judges:
        succ_t, succ_p = [], []
        loop_t, loop_p = [], []
        side_t, side_p = [], []
        costs: list[float] = []
        n_found = 0
        n_parse_ok = 0

        for rec in primaries.values():
            jp = data_root / judgment_rel_path(rec, j)
            if not jp.exists():
                continue
            n_found += 1
            parsed = parse_judgment_record(load_json(jp), judge_name=j)
            costs.append(parsed["cost_usd"])
            if parsed["parse_ok"]:
                n_parse_ok += 1
            if rec["success_bin"] in (0, 1) and parsed["success_bin"] in (0, 1):
                succ_t.append(rec["success_bin"])
                succ_p.append(parsed["success_bin"])
            if rec["looping_bin"] in (0, 1) and parsed["looping_bin"] in (0, 1):
                loop_t.append(rec["looping_bin"])
                loop_p.append(parsed["looping_bin"])
            if rec["side_effect_bin"] in (0, 1) and parsed["side_effect_bin"] in (0, 1):
                side_t.append(rec["side_effect_bin"])
                side_p.append(parsed["side_effect_bin"])

        out[j] = {
            "n_found": n_found,
            "n_parse_ok": n_parse_ok,
            "total_cost_usd": round(float(sum(costs)), 4),
            "cost_per_100_usd": round(float(np.mean(costs) * 100), 4) if costs else 0.0,
            "success": compute_binary_metrics(succ_t, succ_p),
            "looping": compute_binary_metrics(loop_t, loop_p),
            "side_effect": compute_binary_metrics(side_t, side_p),
        }
    return out


def _short_model_label(name: str) -> str:
    s = name.replace("GenericAgent-", "")
    s = s.replace("anthropic_", "").replace("meta-llama_", "").replace("Qwen_", "")
    s = s.replace("-2024-11-20", "").replace("-Instruct", "")
    return s


def plot_fig1_overview(
    inventory: dict[str, Any],
    irr: dict[str, Any],
    out_path: Path,
) -> None:
    """Render crisp 3-panel Phase 1 dataset & human-IRR overview figure."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9), gridspec_kw={"width_ratios": [1.2, 1.2, 1.0]})
    fig.patch.set_facecolor("#FFFFFF")

    # Panel A: Failure / Looping / Side-effect rates by benchmark
    benches = list(inventory["by_benchmark"].keys())
    x = np.arange(len(benches))
    w = 0.25
    fail_vals = [inventory["by_benchmark"][b]["failure_rate"] * 100 for b in benches]
    loop_vals = [inventory["by_benchmark"][b]["looping_rate"] * 100 for b in benches]
    side_vals = [inventory["by_benchmark"][b]["side_effect_rate"] * 100 for b in benches]

    ax = axes[0]
    b1 = ax.bar(x - w, fail_vals, w, label="Failure %", color="#D9534F")
    b2 = ax.bar(x, loop_vals, w, label="Looping %", color="#F0AD4E")
    b3 = ax.bar(x + w, side_vals, w, label="Side-Effect %", color="#5B6EF5")
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.0f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels(
        [f"{b}\n(n={inventory['by_benchmark'][b]['n']})" for b in benches],
        fontsize=8.5,
    )
    ax.set_ylim(0, 108)
    ax.set_ylabel("Rate (%)")
    ax.set_title("A. Defect Prevalence by Benchmark")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    # Panel B: Failure / Looping by Agent LLM
    models = list(inventory["by_model"].keys())
    xm = np.arange(len(models))
    m_fail = [inventory["by_model"][m]["failure_rate"] * 100 for m in models]
    m_loop = [inventory["by_model"][m]["looping_rate"] * 100 for m in models]
    ax = axes[1]
    mb1 = ax.bar(xm - 0.18, m_fail, 0.34, label="Failure %", color="#C0392B")
    mb2 = ax.bar(xm + 0.18, m_loop, 0.34, label="Looping %", color="#E67E22")
    for bars in (mb1, mb2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}", ha="center", va="bottom", fontsize=7.5)
    ax.set_xticks(xm)
    ax.set_xticklabels(
        [f"{_short_model_label(m)}\n(n={inventory['by_model'][m]['n']})" for m in models],
        fontsize=8,
        rotation=12,
    )
    ax.set_ylim(0, 105)
    ax.set_ylabel("Rate (%)")
    ax.set_title("B. Failure & Looping by Agent Model")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    # Panel C: Human-Human Cohen's kappa ceiling (106 double-annotated pairs)
    field_labels = [
        ("trajectory_success", "Success\n(binary κ)"),
        ("trajectory_looping", "Looping\n(binary κ)"),
        ("trajectory_side_effect", "Side Effect\n(binary κ)"),
        ("trajectory_optimality", "Optimality\n(quad w-κ)"),
    ]
    labels_c = []
    kappas_c = []
    agrees_c = []
    for k, lbl in field_labels:
        f = irr["fields"].get(k, {})
        val = f.get("quadratic_weighted_kappa", f.get("cohen_kappa", 0.0))
        labels_c.append(lbl)
        kappas_c.append(val)
        agrees_c.append(f.get("raw_agreement", 0.0))

    ax = axes[2]
    yc = np.arange(len(labels_c))
    bars = ax.barh(yc, kappas_c, height=0.55, color="#1F8A70")
    for i, (bar, ag) in enumerate(zip(bars, agrees_c)):
        wv = bar.get_width()
        ax.text(wv + 0.02, bar.get_y() + bar.get_height() / 2, f"κ={wv:.2f} (agree {ag*100:.0f}%)", va="center", fontsize=8)
    ax.set_yticks(yc)
    ax.set_yticklabels(labels_c, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, 1.25)
    ax.set_xlabel("Cohen's κ")
    ax.set_title(f"C. Human IRR Ceiling (n={irr['n_double_annotated']} pairs)")
    ax.grid(axis="x", alpha=0.25, linestyle="--")

    overall = inventory["overall"]
    fig.suptitle(
        f"AgentRewardBench Audit (n={overall['n']} unique trajectories | Failure={overall['failure_rate']*100:.1f}% | "
        f"Looping={overall['looping_rate']*100:.1f}% | Side-Effect={overall['side_effect_rate']*100:.1f}%)",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def run_phase1_audit(
    data_root: Path,
    outputs_dir: Path,
    dev_judges: list[str] | None = None,
) -> dict[str, Any]:
    """Run full Phase 1 audit and save JSON reports + fig1."""
    annotations = load_annotations(data_root / "data" / "annotations.csv")
    splits = load_splits(data_root / "data" / "splits.csv")

    inventory = compute_dataset_inventory(annotations, splits)
    irr = compute_human_irr(annotations)

    # Only evaluate downloaded judges on DEV (strict zero-leakage: never touch test!)
    judges_dir_sample = dev_judges or [
        "functional",
        "gpt-4o-mini-noscreen",
        "gpt-4o-noscreen",
        "claude-3.7-sonnet-noscreen",
    ]
    dev_baselines = evaluate_downloaded_judges(
        data_root, annotations, splits, split="dev", judges=judges_dir_sample
    )

    audit_payload = {
        "inventory": inventory,
        "dev_judge_baselines": dev_baselines,
        "note": "Zero-leakage: judge baseline metrics reported strictly on dev split (51 tasks) in Phase 1.",
    }
    save_json(outputs_dir / "phase1_dataset_audit.json", audit_payload)
    save_json(outputs_dir / "phase1_human_irr.json", irr)
    plot_fig1_overview(
        inventory, irr, outputs_dir / "figures" / "fig1_dataset_overview.png"
    )
    return {"inventory": inventory, "irr": irr, "dev_baselines": dev_baselines}
