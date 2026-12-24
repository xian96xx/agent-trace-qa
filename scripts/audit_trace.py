"""Reusable single-trajectory (or directory) QA scorecard CLI (`audit_trace.py`)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from agent_trace_qa.l1_rules import _lookup_element_label, audit_trajectory_l1
from agent_trace_qa.local_judge import LocalJudgeClient
from agent_trace_qa.schema import load_json, parse_action_target_bid


def audit_one(
    trace_path: Path,
    client: LocalJudgeClient | None = None,
) -> dict:
    traj = load_json(trace_path)
    l1 = audit_trajectory_l1(traj)
    steps = traj.get("steps") or []

    timeline = []
    for i, s in enumerate(steps):
        act = str(s.get("action") or "").strip()
        bid = parse_action_target_bid(act) if act else None
        label = _lookup_element_label(s, bid) if bid else ""
        timeline.append(
            {
                "step": i + 1,
                "url": str(s.get("url") or "")[:90],
                "action": act or "[FINAL POST-ACTION OBSERVATION]",
                "target": label[:80] if label else None,
                "error": str(s.get("last_action_error") or "").strip()[:120] or None,
                "anomalies": l1["step_anomalies"][i],
            }
        )

    l2_verdict = None
    if l1["auto_reject_candidate"]:
        decision = "AUTO_REJECT"
    elif client is not None:
        out = client.judge_trajectory(traj, protocol="text_only", case_id=trace_path.stem)
        l2_verdict = out["parsed"]
        if (
            l1["side_effect_risk"]
            or "state_rollback_to_initial" in l1["triggered_rules"]
            or l2_verdict.get("side_effect_bin") == 1
            or (l2_verdict.get("confidence") is not None and l2_verdict["confidence"] < 80)
        ):
            decision = "HUMAN_REVIEW"
        elif l2_verdict.get("success_bin") == 1:
            decision = "AUTO_PASS"
        else:
            decision = "AUTO_REJECT_L2"
    elif l1["side_effect_risk"] or "state_rollback_to_initial" in l1["triggered_rules"]:
        decision = "HUMAN_REVIEW"
    else:
        decision = "PASS_TO_L2"

    return {
        "file": str(trace_path),
        "goal": str(traj.get("goal") or "").strip(),
        "n_steps": l1["n_steps"],
        "decision": decision,
        "l1": {
            "auto_reject_candidate": l1["auto_reject_candidate"],
            "pred_looping": l1["pred_looping"],
            "side_effect_risk": l1["side_effect_risk"],
            "risk_score": l1["risk_score"],
            "triggered_rules": l1["triggered_rules"],
            "evidence": l1["evidence"],
            "keyframes": l1["keyframe_indices"],
        },
        "l2_verdict": l2_verdict,
        "timeline": timeline,
    }


def _print_scorecard(card: dict) -> None:
    print("=" * 72)
    print(f"FILE     : {card['file']}")
    print(f"GOAL     : {card['goal'][:140]}")
    print(f"STEPS    : {card['n_steps']} | RISK: {card['l1']['risk_score']:.2f} | DECISION: {card['decision']}")
    print(f"L1 RULES : {', '.join(card['l1']['triggered_rules']) or 'none'}")
    if card["l2_verdict"]:
        lv = card["l2_verdict"]
        print(
            f"L2 JUDGE : success={lv.get('success_bin')} side={lv.get('side_effect_bin')} "
            f"loop={lv.get('looping_bin')} opt={lv.get('optimality_int')} conf={lv.get('confidence')}"
        )
        print(f"REASON   : {str(lv.get('reasoning') or '')[:260]}")
    print("TIMELINE :")
    for row in card["timeline"][:12]:
        tag = f"  !! {','.join(row['anomalies'])}" if row["anomalies"] else ""
        tgt = f" -> [{row['target']}]" if row["target"] else ""
        err = f" [ERR: {row['error']}]" if row["error"] else ""
        print(f"  S{row['step']:02d}: {row['action'][:64]}{tgt}{err}{tag}")
    if len(card["timeline"]) > 12:
        print(f"  ... ({len(card['timeline']) - 12} more steps; use --json for full trace)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit one GUI agent trajectory JSON.")
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--local-judge", action="store_true")
    parser.add_argument("--provider", choices=["openai_compat", "ollama"], default="openai_compat")
    parser.add_argument("--base-url", default="http://127.0.0.1:18080/v1")
    parser.add_argument("--model", default="qwen4-35b-a3b")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    client = (
        LocalJudgeClient(provider=args.provider, model=args.model, base_url=args.base_url)
        if args.local_judge
        else None
    )
    card = audit_one(args.trace, client=client)
    if args.json:
        print(json.dumps(card, ensure_ascii=False, indent=2))
    else:
        _print_scorecard(card)


if __name__ == "__main__":
    main()
