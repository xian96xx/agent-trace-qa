from agent_trace_qa.schema import parse_judge_xml
from agent_trace_qa.triage_and_rerank import compute_best_of_k, compute_selective_triage_curve


def test_parse_confidence_clamping():
    raw = (
        "<reasoning>ok</reasoning><success>Yes</success><side>No</side>"
        "<optimal>4</optimal><loop>No</loop><confidence>120</confidence>"
    )
    out = parse_judge_xml(raw)
    assert out["confidence"] == 100
    assert out["success_bin"] == 1

    raw_no_conf = "<success>No</success><side>Yes</side><optimal>1</optimal><loop>Yes</loop>"
    assert parse_judge_xml(raw_no_conf)["confidence"] is None


def test_selective_triage_and_best_of_k():
    cases = [
        {
            "case_id": "t1|m1",
            "norm_task_id": "t1",
            "human_success": 0,
            "human_side_effect": 0,
            "l1_auto_reject": True,
            "l1_side_effect_risk": False,
            "l1_risk_score": 0.7,
            "qwen_keyframe_bbox": {"success_bin": 0, "confidence": 95},
            "qwen_text_only": {"success_bin": 0, "confidence": 95},
        },
        {
            "case_id": "t1|m2",
            "norm_task_id": "t1",
            "human_success": 1,
            "human_side_effect": 0,
            "l1_auto_reject": False,
            "l1_side_effect_risk": False,
            "l1_risk_score": 0.0,
            "qwen_keyframe_bbox": {"success_bin": 1, "confidence": 92},
            "qwen_text_only": {"success_bin": 1, "confidence": 90},
        },
        {
            "case_id": "t2|m1",
            "norm_task_id": "t2",
            "human_success": 0,
            "human_side_effect": 1,
            "l1_auto_reject": False,
            "l1_side_effect_risk": True,
            "l1_risk_score": 0.3,
            "qwen_keyframe_bbox": {"success_bin": 1, "confidence": 60, "side_effect_bin": 0},
            "qwen_text_only": {"success_bin": 0, "confidence": 80, "side_effect_bin": 1},
        },
        {
            "case_id": "t2|m2",
            "norm_task_id": "t2",
            "human_success": 0,
            "human_side_effect": 0,
            "l1_auto_reject": False,
            "l1_side_effect_risk": False,
            "l1_risk_score": 0.0,
            "qwen_keyframe_bbox": {"success_bin": 0, "confidence": 90},
            "qwen_text_only": {"success_bin": 0, "confidence": 90},
        },
    ]
    tr = compute_selective_triage_curve(cases, budgets_pct=[0, 25, 50])
    assert tr["n"] == 4
    # At 25% (1 case reviewed), highest-priority disagreement+side_effect case t2|m1 is escalated
    pt25 = next(p for p in tr["curve"] if p["review_budget_pct"] == 25)
    assert pt25["auto_false_pass_rate"] == 0.0
    assert pt25["side_effect_catch_rate"] == 1.0

    bok = compute_best_of_k(
        cases,
        {"verifier": lambda c: 1.0 if c["qwen_keyframe_bbox"]["success_bin"] == 1 else 0.0},
        min_k=2,
    )
    assert bok["n_tasks"] == 2
    assert bok["methods"]["verifier"]["task_success_rate"] == 0.5
    assert bok["methods"]["oracle_pass_at_k"]["task_success_rate"] == 0.5
