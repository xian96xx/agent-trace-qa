"""L1 zero-model deterministic trajectory QA engine (0 tokens, millisecond latency)."""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from .audit_baseline import compute_binary_metrics
from .schema import (
    get_primary_annotations,
    judgment_rel_path,
    load_annotations,
    load_json,
    load_splits,
    parse_action_target_bid,
    parse_judgment_record,
    save_json,
    traj_rel_path,
)


SIDE_EFFECT_RE = re.compile(
    r"\b(delete|remove|trash|purge|cancel|refund|order|place\s+order|buy|purchase|"
    r"checkout|pay|payment|submit|send|post|publish|reply|comment|transfer|approve|"
    r"close\s+account|unsubscribe|deactivate|archive|reset|overwrite|confirm)\b",
    re.IGNORECASE,
)

# Actions that don't actually interact with page controls
PASSIVE_ACTION_RE = re.compile(
    r"^\s*(noop|wait|scroll|send_msg_to_user|report_infeasible|go_back|go_forward)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class L1Config:
    """Configurable thresholds for L1 deterministic QA (tuned on dev only)."""

    action_repeat_consec: int = 3
    action_repeat_window: int = 6
    action_repeat_in_window: int = 4
    state_stall_consec: int = 3
    error_streak_consec: int = 2
    error_ratio_thresh: float = 0.40
    max_steps_timeout: int = 30
    max_keyframes: int = 6


def _normalize_action(action: str | None) -> str:
    if not action:
        return ""
    s = " ".join(str(action).strip().split())
    return s.lower()


def _axtree_hash(step: dict[str, Any]) -> str:
    text = step.get("axtree_pruned") or step.get("axtree") or ""
    if not isinstance(text, str):
        text = str(text)
    norm = " ".join(text.split())
    return hashlib.sha1(norm.encode("utf-8", errors="ignore")).hexdigest()[:12]


def _lookup_element_label(step: dict[str, Any], bid: str | None) -> str:
    """Find concise text description for a targeted `bid` inside axtree_pruned."""
    if not bid:
        return ""
    ax = step.get("axtree_pruned") or step.get("axtree") or ""
    if not isinstance(ax, str):
        return ""
    # BrowserGym axtree lines typically look like: [123] button 'Place Order' ...
    pat = re.compile(rf"\[{re.escape(bid)}\]\s*([^\n]{{0,120}})")
    m = pat.search(ax)
    return m.group(1).strip() if m else ""


def _is_final_answer_action(action: str | None) -> bool:
    if not action:
        return False
    a = action.strip().lower()
    return a.startswith("send_msg_to_user(") and len(a) > len("send_msg_to_user('')")


def _select_keyframes(
    n_steps: int,
    urls: list[str],
    state_hashes: list[str],
    step_anomalies: list[list[str]],
    max_keyframes: int,
) -> list[int]:
    """Select compact, high-information keyframes (first, transitions/anomalies, last)."""
    if n_steps == 0:
        return []
    if n_steps <= max_keyframes:
        return list(range(n_steps))

    chosen: set[int] = {0, n_steps - 1}
    # Priority 1: error / side_effect / loop onset frames
    for idx, tags in enumerate(step_anomalies):
        if any(t in ("side_effect_risk", "error_streak", "state_stall") for t in tags):
            chosen.add(idx)
            if len(chosen) >= max_keyframes:
                return sorted(chosen)
    # Priority 2: URL transition frames
    for idx in range(1, n_steps):
        if urls[idx] != urls[idx - 1]:
            chosen.add(idx)
            if len(chosen) >= max_keyframes:
                return sorted(chosen)
    # Priority 3: state hash change frames
    for idx in range(1, n_steps):
        if state_hashes[idx] != state_hashes[idx - 1]:
            chosen.add(idx)
            if len(chosen) >= max_keyframes:
                return sorted(chosen)
    # Fill evenly if still under budget
    if len(chosen) < max_keyframes:
        for idx in np.linspace(0, n_steps - 1, max_keyframes, dtype=int):
            chosen.add(int(idx))
    return sorted(chosen)[:max_keyframes]


def image_dhash(path: Path, hash_size: int = 8) -> int | None:
    """Compute a 64-bit grayscale perceptual difference hash (dHash) using Pillow."""
    try:
        with Image.open(path) as im:
            gray = im.convert("L").resize(
                (hash_size + 1, hash_size), Image.Resampling.LANCZOS
            )
            pixels = list(gray.get_flattened_data()) if hasattr(gray, "get_flattened_data") else list(gray.getdata())
        bits = 0
        width = hash_size + 1
        for row in range(hash_size):
            offset = row * width
            for col in range(hash_size):
                bits = (bits << 1) | (1 if pixels[offset + col] > pixels[offset + col + 1] else 0)
        return bits
    except Exception:
        return None


def dhash_hamming(h1: int, h2: int) -> int:
    """Return Hamming distance between two integer perceptual hashes."""
    return (h1 ^ h2).bit_count()


def audit_trajectory_l1(
    traj: dict[str, Any],
    config: L1Config | None = None,
    screenshot_paths: dict[int, Path] | None = None,
) -> dict[str, Any]:
    """Run deterministic L1 QA checks on a single AgentRewardBench-format trajectory."""
    cfg = config or L1Config()
    steps: list[dict[str, Any]] = traj.get("steps") or []
    n_steps = len(steps)
    valid = bool(traj.get("valid", True))
    summary = traj.get("summary_info") or {}
    reported_n_steps = summary.get("n_steps")
    effective_n_steps = max(
        n_steps,
        int(reported_n_steps) if isinstance(reported_n_steps, (int, float)) else 0,
    )

    step_anomalies: list[list[str]] = [[] for _ in range(n_steps)]
    triggered_rules: list[str] = []
    evidence: dict[str, Any] = {}

    if not valid or n_steps == 0:
        triggered_rules.append("empty_or_aborted_end")
        evidence["empty_or_aborted_end"] = f"valid={valid}, n_steps={n_steps}"
        return {
            "n_steps": n_steps,
            "pred_looping": False,
            "auto_reject_candidate": True,
            "side_effect_risk": False,
            "risk_score": 1.0,
            "triggered_rules": triggered_rules,
            "evidence": evidence,
            "step_anomalies": step_anomalies,
            "keyframe_indices": [],
        }

    norm_actions = [_normalize_action(s.get("action")) for s in steps]
    urls = [str(s.get("url") or "").strip() for s in steps]
    state_hashes = [_axtree_hash(s) for s in steps]
    errors = [bool(str(s.get("last_action_error") or "").strip()) for s in steps]

    # 1. action_repeat_loop: >=3 consec OR >=4 in window of 6 OR A->B->A->B oscillation
    action_loop_steps: list[int] = []
    for i in range(n_steps):
        a = norm_actions[i]
        if not a:
            continue
        if (
            i >= cfg.action_repeat_consec - 1
            and len(set(norm_actions[i - cfg.action_repeat_consec + 1 : i + 1])) == 1
        ):
            action_loop_steps.append(i)
            continue
        # Sliding window repeat check
        lo = max(0, i - cfg.action_repeat_window + 1)
        win = [x for x in norm_actions[lo : i + 1] if x]
        if len(win) >= cfg.action_repeat_in_window:
            most_common_count = Counter(win).most_common(1)[0][1]
            if most_common_count >= cfg.action_repeat_in_window:
                action_loop_steps.append(i)
                continue
        # 2-step alternating oscillation A -> B -> A -> B
        if (
            i >= 3
            and norm_actions[i] == norm_actions[i - 2]
            and norm_actions[i - 1] == norm_actions[i - 3]
            and norm_actions[i] != norm_actions[i - 1]
        ):
            action_loop_steps.append(i)
    if action_loop_steps:
        triggered_rules.append("action_repeat_loop")
        evidence["action_repeat_loop"] = f"steps={action_loop_steps[:8]}"
        for i in action_loop_steps:
            step_anomalies[i].append("action_repeat_loop")

    # 2. url_oscillation: URL cycle A -> B -> A -> B (with identical/revisited state)
    url_osc_steps: list[int] = []
    for i in range(3, n_steps):
        if (
            urls[i]
            and urls[i - 1]
            and urls[i] == urls[i - 2]
            and urls[i - 1] == urls[i - 3]
            and urls[i] != urls[i - 1]
        ):
            url_osc_steps.append(i)
    if url_osc_steps:
        triggered_rules.append("url_oscillation")
        evidence["url_oscillation"] = f"steps={url_osc_steps[:8]}"
        for i in url_osc_steps:
            step_anomalies[i].append("url_oscillation")

    # 3. error_streak: >=2 consecutive last_action_error or ratio >= 0.40
    error_indices = [i for i, e in enumerate(errors) if e]
    error_ratio = len(error_indices) / n_steps if n_steps else 0.0
    max_err_run = 0
    cur = 0
    err_streak_steps: list[int] = []
    for i, e in enumerate(errors):
        if e:
            cur += 1
            max_err_run = max(max_err_run, cur)
            if cur >= cfg.error_streak_consec:
                err_streak_steps.append(i)
        else:
            cur = 0
    if max_err_run >= cfg.error_streak_consec or (
        n_steps >= 3 and error_ratio >= cfg.error_ratio_thresh
    ):
        triggered_rules.append("error_streak")
        evidence["error_streak"] = (
            f"max_run={max_err_run}, ratio={error_ratio:.2f} ({len(error_indices)}/{n_steps})"
        )
        mark_steps = err_streak_steps if err_streak_steps else error_indices
        for i in mark_steps:
            step_anomalies[i].append("error_streak")

    # 4. state_stall: >=3 consec steps with identical (url, axtree_hash) & active actions
    stall_steps: list[int] = []
    run_len = 1
    for i in range(1, n_steps):
        same_state = urls[i] == urls[i - 1] and state_hashes[i] == state_hashes[i - 1]
        active = bool(norm_actions[i - 1]) and not PASSIVE_ACTION_RE.match(
            norm_actions[i - 1]
        )
        if same_state and active:
            run_len += 1
            if run_len >= cfg.state_stall_consec:
                stall_steps.append(i)
        else:
            run_len = 1
    if stall_steps:
        triggered_rules.append("state_stall")
        evidence["state_stall"] = f"steps={stall_steps[:8]}"
        for i in stall_steps:
            step_anomalies[i].append("state_stall")

    # Identify real action step indices (in BrowserGym, steps[-1] is typically a terminal obs with action=None)
    act_indices = [i for i, s in enumerate(steps) if str(s.get("action") or "").strip()]
    last_action = str(steps[act_indices[-1]].get("action") or "") if act_indices else ""
    has_final_msg = any(
        _is_final_answer_action(str(steps[i].get("action") or ""))
        for i in act_indices[-2:]
    ) if act_indices else False

    # 5. max_step_timeout
    if effective_n_steps >= cfg.max_steps_timeout and not has_final_msg:
        triggered_rules.append("max_step_timeout")
        evidence["max_step_timeout"] = f"effective_n_steps={effective_n_steps}"
        step_anomalies[-1].append("max_step_timeout")

    # 6. empty_or_aborted_end (WARNING-ONLY in v0.5: terminal errors can happen after valid submit!)
    ends_with_error = errors[-1]
    ends_with_noop_run = (
        len(act_indices) >= 2
        and all(norm_actions[i].startswith("noop(") for i in act_indices[-2:])
    )
    ends_infeasible = (
        bool(act_indices) and norm_actions[act_indices[-1]].startswith("report_infeasible(")
    )
    if ends_with_error or ends_with_noop_run or ends_infeasible or not act_indices:
        triggered_rules.append("empty_or_aborted_end")
        reasons = []
        if not act_indices:
            reasons.append("no_actions")
        if ends_with_error:
            reasons.append("trailing_error")
        if ends_with_noop_run:
            reasons.append("trailing_noop_run")
        if ends_infeasible:
            reasons.append("report_infeasible")
        evidence["empty_or_aborted_end"] = ",".join(reasons)
        step_anomalies[-1].append("empty_or_aborted_end")

    # 7. side_effect_sentinel: state-mutating / duplicate submit actions
    se_steps: list[int] = []
    se_reasons: list[str] = []
    submit_signatures: Counter[str] = Counter()
    for i, step in enumerate(steps):
        act = str(step.get("action") or "")
        act_low = act.lower()
        if act_low.startswith("send_msg_to_user(") or act_low.startswith("noop("):
            continue
        bid = parse_action_target_bid(act)
        el_label = _lookup_element_label(step, bid)
        combined = f"{act} {el_label}"
        m = SIDE_EFFECT_RE.search(combined)
        if m:
            # Exclude read-only typing into search fields
            if not (act_low.startswith("fill(") and "search" in el_label.lower()):
                se_steps.append(i)
                se_reasons.append(f"s{i}:{m.group(1).lower()}")
        if act_low.startswith("click(") and m and m.group(1).lower() in ("submit", "order", "post", "send", "buy", "pay", "checkout"):
            submit_signatures[f"{urls[i]}::{bid}"] += 1

    dup_submits = [k for k, v in submit_signatures.items() if v >= 2]
    if se_steps or dup_submits:
        triggered_rules.append("side_effect_sentinel")
        evidence["side_effect_sentinel"] = ", ".join(se_reasons[:6]) + (
            f" | dup_submit={dup_submits}" if dup_submits else ""
        )
        for i in se_steps:
            step_anomalies[i].append("side_effect_risk")

    # 8. state_rollback_to_initial: final page reverted identically to Step 0 after intermediate departure
    # Non-auto-rejecting warning signal (avoids false rejects on legitimate return-to-home tasks).
    if n_steps >= 3 and urls[0]:
        departed = any(
            urls[i] != urls[0] or state_hashes[i] != state_hashes[0]
            for i in range(1, n_steps - 1)
        )
        same_final_url = urls[-1] == urls[0]
        same_final_dom = state_hashes[-1] == state_hashes[0]
        dhash_dist: int | None = None
        same_final_img = False
        if (
            screenshot_paths
            and 0 in screenshot_paths
            and (n_steps - 1) in screenshot_paths
            and screenshot_paths[0].exists()
            and screenshot_paths[n_steps - 1].exists()
        ):
            h0 = image_dhash(screenshot_paths[0])
            hl = image_dhash(screenshot_paths[n_steps - 1])
            if h0 is not None and hl is not None:
                dhash_dist = dhash_hamming(h0, hl)
                same_final_img = dhash_dist <= 2
        if departed and same_final_url and (same_final_dom or same_final_img):
            triggered_rules.append("state_rollback_to_initial")
            evidence["state_rollback_to_initial"] = (
                f"init_vs_final: dom_match={same_final_dom}, img_dhash_dist={dhash_dist}"
            )
            step_anomalies[-1].append("state_rollback_to_initial")

    # Aggregate decisions
    pred_looping = any(
        r in triggered_rules
        for r in ("action_repeat_loop", "url_oscillation", "state_stall")
    )
    side_effect_risk = "side_effect_sentinel" in triggered_rules

    # High-precision 0-token Tail-Stuck Auto-Reject (v0.5):
    # Only hard-reject when the agent ENDED stuck in a loop/stall or hit >=4 consecutive errors
    # without sending a final answer. Trailing errors, mid-run recovered loops, and feasible
    # 31-step tasks pass through to L2 VLM instead of being falsely killed!
    tail_act_idxs = act_indices[-4:]
    tail_action_loop = any(
        "action_repeat_loop" in step_anomalies[i] for i in tail_act_idxs
    )
    tail_5_idxs = range(max(0, n_steps - 5), n_steps)
    timeout_with_tail_loop = effective_n_steps >= cfg.max_steps_timeout and any(
        any(x in step_anomalies[i] for x in ("action_repeat_loop", "state_stall", "url_oscillation"))
        for i in tail_5_idxs
    )
    tail_state_stall = any(
        "state_stall" in step_anomalies[i] for i in range(max(0, n_steps - 3), n_steps)
    )
    severe_error_streak = max_err_run >= 4

    auto_reject_candidate = (not valid) or (len(act_indices) == 0) or (
        (not has_final_msg)
        and (
            tail_action_loop
            or timeout_with_tail_loop
            or tail_state_stall
            or severe_error_streak
        )
    )

    # Risk score in [0, 1] for triage sorting
    weights = {
        "max_step_timeout": 0.45,
        "empty_or_aborted_end": 0.40,
        "action_repeat_loop": 0.30,
        "url_oscillation": 0.25,
        "state_stall": 0.20,
        "error_streak": 0.25,
        "side_effect_sentinel": 0.30,
        "state_rollback_to_initial": 0.35,
    }
    risk_score = min(1.0, sum(weights.get(r, 0.0) for r in triggered_rules))

    keyframes = _select_keyframes(
        n_steps, urls, state_hashes, step_anomalies, cfg.max_keyframes
    )

    return {
        "n_steps": n_steps,
        "effective_n_steps": effective_n_steps,
        "error_ratio": round(error_ratio, 4),
        "has_final_msg": has_final_msg,
        "pred_looping": pred_looping,
        "auto_reject_candidate": auto_reject_candidate,
        "side_effect_risk": side_effect_risk,
        "risk_score": round(risk_score, 4),
        "triggered_rules": triggered_rules,
        "evidence": evidence,
        "step_anomalies": step_anomalies,
        "keyframe_indices": keyframes,
    }


def evaluate_l1_on_split(
    data_root: Path,
    split: str = "dev",
    judges: list[str] | None = None,
    config: L1Config | None = None,
) -> dict[str, Any]:
    """Evaluate L1 rules and compare against downloaded cloud judges on `split`."""
    annotations = load_annotations(data_root / "data" / "annotations.csv")
    splits = load_splits(data_root / "data" / "splits.csv")
    primaries = get_primary_annotations(annotations, splits, split_filter=split)

    cfg = config or L1Config()
    rule_counts: Counter[str] = Counter()
    loop_t, loop_p = [], []
    se_t, se_p = [], []
    # Auto-reject metric: positive class = human Unsuccessful (1=Fail, 0=Success)
    rej_t_fail, rej_p_fail = [], []
    per_case: list[dict[str, Any]] = []

    for rec in primaries.values():
        tp = data_root / traj_rel_path(rec)
        if not tp.exists():
            continue
        traj = load_json(tp)
        res = audit_trajectory_l1(traj, config=cfg)
        for r in res["triggered_rules"]:
            rule_counts[r] += 1
        if rec["looping_bin"] in (0, 1):
            loop_t.append(rec["looping_bin"])
            loop_p.append(1 if res["pred_looping"] else 0)
        if rec["side_effect_bin"] in (0, 1):
            se_t.append(rec["side_effect_bin"])
            se_p.append(1 if res["side_effect_risk"] else 0)
        if rec["success_bin"] in (0, 1):
            rej_t_fail.append(1 - rec["success_bin"])  # 1 = human Unsuccessful
            rej_p_fail.append(1 if res["auto_reject_candidate"] else 0)
        per_case.append(
            {
                "benchmark": rec["benchmark"],
                "model_name": rec["model_name"],
                "task_id": rec["task_id"],
                "human_success": rec["success_bin"],
                "human_looping": rec["looping_bin"],
                "human_side_effect": rec["side_effect_bin"],
                "l1_pred_looping": res["pred_looping"],
                "l1_auto_reject": res["auto_reject_candidate"],
                "l1_side_effect_risk": res["side_effect_risk"],
                "l1_risk_score": res["risk_score"],
                "triggered_rules": res["triggered_rules"],
                "n_steps": res["n_steps"],
            }
        )

    rej_metrics = compute_binary_metrics(rej_t_fail, rej_p_fail)
    rej_coverage = (
        round((rej_metrics["tp"] + rej_metrics["fp"]) / rej_metrics["n"], 4)
        if rej_metrics.get("n", 0) > 0
        else 0.0
    )
    rej_metrics["coverage_0_token"] = rej_coverage

    # Compare against downloaded judges on exact same split
    judge_list = judges or [
        "functional",
        "gpt-4o-mini-noscreen",
        "gpt-4o-noscreen",
        "claude-3.7-sonnet-noscreen",
    ]
    judge_comparison: dict[str, Any] = {}
    for j in judge_list:
        st, sp, lt, lp, sit, sip = [], [], [], [], [], []
        costs = []
        for rec in primaries.values():
            jp = data_root / judgment_rel_path(rec, j)
            if not jp.exists():
                continue
            parsed = parse_judgment_record(load_json(jp), judge_name=j)
            costs.append(parsed["cost_usd"])
            if rec["success_bin"] in (0, 1) and parsed["success_bin"] in (0, 1):
                st.append(rec["success_bin"])
                sp.append(parsed["success_bin"])
            if rec["looping_bin"] in (0, 1) and parsed["looping_bin"] in (0, 1):
                lt.append(rec["looping_bin"])
                lp.append(parsed["looping_bin"])
            if rec["side_effect_bin"] in (0, 1) and parsed["side_effect_bin"] in (0, 1):
                sit.append(rec["side_effect_bin"])
                sip.append(parsed["side_effect_bin"])
        judge_comparison[j] = {
            "cost_per_100_usd": round(float(np.mean(costs) * 100), 4) if costs else 0.0,
            "success": compute_binary_metrics(st, sp),
            "looping": compute_binary_metrics(lt, lp),
            "side_effect": compute_binary_metrics(sit, sip),
        }

    return {
        "split": split,
        "n_evaluated": len(per_case),
        "config": cfg.__dict__,
        "rule_trigger_counts": dict(rule_counts.most_common()),
        "l1_looping": compute_binary_metrics(loop_t, loop_p),
        "l1_side_effect_sentinel": compute_binary_metrics(se_t, se_p),
        "l1_auto_reject_on_failure": rej_metrics,
        "judge_comparison": judge_comparison,
        "cases": per_case,
    }


def plot_fig2_l1_vs_cloud(result: dict[str, Any], out_path: Path) -> None:
    """Render 3-panel comparison: L1 rule triggers, Looping F1, and Success/Cost Pareto."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.9))
    fig.patch.set_facecolor("#FFFFFF")
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False})

    # Panel A: L1 Rule trigger prevalence
    ax = axes[0]
    counts = result["rule_trigger_counts"]
    n_eval = max(1, result["n_evaluated"])
    items = sorted(counts.items(), key=lambda x: x[1], reverse=True)
    labels_a = [k for k, _ in items]
    vals_a = [v / n_eval * 100 for _, v in items]
    ya = np.arange(len(labels_a))
    bars = ax.barh(ya, vals_a, color="#4C6EF5", height=0.6)
    for bar, (_, cnt) in zip(bars, items):
        wv = bar.get_width()
        ax.text(wv + 1.0, bar.get_y() + bar.get_height() / 2, f"{wv:.1f}% ({cnt})", va="center", fontsize=8)
    ax.set_yticks(ya)
    ax.set_yticklabels(labels_a, fontsize=8.5)
    ax.invert_yaxis()
    ax.set_xlim(0, max(vals_a + [20]) * 1.32)
    ax.set_xlabel("Triggered Trajectories (%)")
    ax.set_title(f"A. L1 Rule Triggers (n={n_eval}, {result['split']})")
    ax.grid(axis="x", alpha=0.25, linestyle="--")

    # Panel B: Looping Detection (F1 vs Recall) — L1 (0-token) vs Cloud Judges
    ax = axes[1]
    names_b = ["L1 Rules\n($0)"]
    f1s_b = [result["l1_looping"].get("f1", 0.0)]
    recs_b = [result["l1_looping"].get("recall", 0.0)]
    for j, jd in result["judge_comparison"].items():
        if jd["looping"].get("n", 0) > 0:
            short = (
                j.replace("-noscreen", "")
                .replace("-noaxtree", "")
                .replace("claude-3.7-sonnet", "claude-3.7")
            )
            names_b.append(f"{short}\n(${jd['cost_per_100_usd']:.2f}/100)")
            f1s_b.append(jd["looping"]["f1"])
            recs_b.append(jd["looping"]["recall"])
    xb = np.arange(len(names_b))
    b1 = ax.bar(xb - 0.18, f1s_b, 0.34, label="F1", color="#1F8A70")
    b2 = ax.bar(xb + 0.18, recs_b, 0.34, label="Recall", color="#F0AD4E")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}", ha="center", va="bottom", fontsize=7.8)
    ax.set_xticks(xb)
    ax.set_xticklabels(names_b, fontsize=8)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score")
    ax.set_title("B. Looping Detection: L1 vs. Cloud Judges")
    ax.legend(frameon=False, fontsize=8.5, loc="upper right")
    ax.grid(axis="y", alpha=0.25, linestyle="--")

    # Panel C: Cloud Judge Success F1 vs Cost per 100 Trajectories + L1 Auto-Reject Box
    ax = axes[2]
    xs, ys, lbls = [], [], []
    n_cloud = 0
    for j, jd in result["judge_comparison"].items():
        if jd["success"].get("n", 0) > 0:
            n_cloud = max(n_cloud, jd["success"]["n"])
            cost = jd["cost_per_100_usd"]
            f1 = jd["success"]["f1"]
            xs.append(cost)
            ys.append(f1)
            lbls.append((
                j.replace("-noscreen", "").replace("-noaxtree", ""),
                f1,
                jd["success"].get("false_pass_rate"),
            ))
    colors_c = ["#7F8C8D", "#3498DB", "#9B59B6", "#E74C3C"]
    offsets = [(10, 14), (12, -26), (-52, 16), (-98, -32)]
    for idx, (cx, cy, (name, f1, fpr)) in enumerate(zip(xs, ys, lbls)):
        ax.scatter(cx, cy, s=110, color=colors_c[idx % len(colors_c)], zorder=4, edgecolor="#222")
        fpr_txt = f", FPR={fpr*100:.1f}%" if fpr is not None else ""
        ox, oy = offsets[idx % len(offsets)]
        ax.annotate(
            f"{name}\nF1={f1:.2f}{fpr_txt}",
            (cx, cy),
            textcoords="offset points",
            xytext=(ox, oy),
            fontsize=7.6,
            arrowprops=dict(arrowstyle="-", color="#94A3B8", lw=0.7),
        )
    rej = result["l1_auto_reject_on_failure"]
    note = (
        f"L1 0-token Auto-Reject (n={n_eval}):\n"
        f"  Fail Precision = {rej.get('precision', 0)*100:.1f}%\n"
        f"  Coverage       = {rej.get('coverage_0_token', 0)*100:.1f}%\n"
        f"  API Cost       = $0.00"
    )
    ax.text(
        0.04,
        0.06,
        note,
        transform=ax.transAxes,
        fontsize=8,
        bbox=dict(boxstyle="round,pad=0.4", facecolor="#F4F6FA", edgecolor="#CBD5E1"),
        va="bottom",
    )
    ax.set_xlabel("API Cost (USD / 100 trajectories)")
    ax.set_ylabel("Success Classification F1")
    ax.set_xlim(-0.25, max(xs + [1.0]) * 1.25)
    ax.set_ylim(0.0, 1.05)
    ax.set_title(f"C. Cloud Baselines (n={n_cloud}, {result['split']})")
    ax.grid(alpha=0.25, linestyle="--")

    fig.suptitle(
        f"AgentTrace-QA · Phase 2 L1 Deterministic QA (n={n_eval}) vs. Published Cloud Judges (n={n_cloud}, {result['split']} split)",
        fontsize=13,
        fontweight="bold",
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.93])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
