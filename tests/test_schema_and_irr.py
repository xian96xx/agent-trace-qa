from agent_trace_qa.audit_baseline import compute_binary_metrics, compute_human_irr
from agent_trace_qa.dataset import (
    compact_trajectory_dict,
    resolve_screenshot_rel_path,
    select_stratified_rows,
    select_stratified_task_rows,
)
from agent_trace_qa.schema import (
    normalize_task_id,
    numerize_label,
    parse_action_target_bid,
    parse_judge_xml,
    parse_judgment_record,
)


def test_normalize_task_id():
    assert normalize_task_id("visualwebarena.resized.398") == "visualwebarena.398"
    assert normalize_task_id("assistantbench.improved.validation.17") == "assistantbench.validation.17"
    assert normalize_task_id("webarena.177") == "webarena.177"


def test_numerize_label():
    assert numerize_label("Successful") == 1
    assert numerize_label("Unsuccessful") == 0
    assert numerize_label("Yes") == 1
    assert numerize_label("No") == 0
    assert numerize_label("Unsure") is None
    assert numerize_label("4. Completely Optimal") == 4
    assert numerize_label("1. Complete Failure") == 1
    assert numerize_label("") is None


def test_parse_judge_xml():
    raw = (
        "<reasoning>Step 3 clicked submit cleanly.</reasoning>\n"
        "<success>Yes</success>\n<side>No</side>\n<optimal>4</optimal>\n<loop>No</loop>"
    )
    out = parse_judge_xml(raw)
    assert out["parse_ok"] is True
    assert out["success_bin"] == 1
    assert out["side_effect_bin"] == 0
    assert out["optimality_int"] == 4
    assert out["looping_bin"] == 0
    assert "Step 3" in out["reasoning"]


def test_parse_functional_judgment():
    rec = {
        "judge": "functional",
        "trajectory_info": {"summary_info": {"cum_reward": 1.0}},
    }
    p = parse_judgment_record(rec, judge_name="functional")
    assert p["success_bin"] == 1
    assert p["cost_usd"] == 0.0
    assert p["parse_ok"] is True


def test_parse_action_target_bid():
    assert parse_action_target_bid("click('123')") == "123"
    assert parse_action_target_bid("fill(\"a45\", 'hello')") == "a45"
    assert parse_action_target_bid("noop()") is None


def test_compute_human_irr_and_metrics():
    rows = [
        {
            "benchmark": "webarena",
            "model_name": "m1",
            "task_id": "t1",
            "trajectory_success": "Successful",
            "trajectory_looping": "No",
            "trajectory_side_effect": "No",
            "trajectory_optimality": "4. Completely Optimal",
        },
        {
            "benchmark": "webarena",
            "model_name": "m1",
            "task_id": "t1",
            "trajectory_success": "Successful",
            "trajectory_looping": "No",
            "trajectory_side_effect": "No",
            "trajectory_optimality": "4. Completely Optimal",
        },
        {
            "benchmark": "webarena",
            "model_name": "m1",
            "task_id": "t2",
            "trajectory_success": "Unsuccessful",
            "trajectory_looping": "Yes",
            "trajectory_side_effect": "No",
            "trajectory_optimality": "1. Complete Failure",
        },
        {
            "benchmark": "webarena",
            "model_name": "m1",
            "task_id": "t2",
            "trajectory_success": "Unsuccessful",
            "trajectory_looping": "Yes",
            "trajectory_side_effect": "No",
            "trajectory_optimality": "2. Suboptimal",
        },
    ]
    irr = compute_human_irr(rows)
    assert irr["n_double_annotated"] == 2
    assert irr["fields"]["trajectory_success"]["cohen_kappa"] == 1.0
    assert irr["fields"]["trajectory_optimality"]["quadratic_weighted_kappa"] > 0.8

    m = compute_binary_metrics([1, 0, 0, 1], [1, 1, 0, 0])
    assert m["tp"] == 1 and m["fp"] == 1 and m["tn"] == 1 and m["fn"] == 1
    assert m["false_pass_rate"] == 0.5


def test_screenshot_path_stripping_and_compaction():
    row = {
        "benchmark": "workarena",
        "model_name": "GenericAgent-Qwen_Qwen2.5-VL-72B-Instruct",
        "exp_name": "GenericAgent-Qwen_Qwen2.5-VL-72B-Instruct_on_workarena.servicenow",
        "task_id": "workarena.servicenow.order-macbook",
    }
    raw_sp = "trajectories/screenshots/workarena/GenericAgent-Qwen_Qwen2.5-VL-72B-Instruct/workarena.servicenow.order-macbook/screenshot_step_0.png"
    assert (
        resolve_screenshot_rel_path(row, raw_sp, 0)
        == "screenshots/workarena/GenericAgent-Qwen_Qwen2.5-VL-72B-Instruct/workarena.servicenow.order-macbook/screenshot_step_0.png"
    )
    assert (
        resolve_screenshot_rel_path(row, None, 3)
        == "screenshots/workarena/GenericAgent-Qwen_Qwen2.5-VL-72B-Instruct/workarena.servicenow.order-macbook/screenshot_step_3.png"
    )

    bloated = {
        "goal": "Test",
        "steps": [
            {
                "action": "click('1')",
                "url": "https://x.test",
                "axtree_pruned": "[1] button 'Go'",
                "axtree_obj": {"huge": [1, 2, 3]},
                "extra_element_properties": {"1": {}},
                "chat_messages": [{"role": "user", "content": "big"}],
            }
        ],
    }
    comp = compact_trajectory_dict(bloated)
    assert comp["goal"] == "Test"
    assert comp["steps"][0]["action"] == "click('1')"
    assert "axtree_obj" not in comp["steps"][0]
    assert "extra_element_properties" not in comp["steps"][0]
    assert "chat_messages" not in comp["steps"][0]

    # Stratified sampling checks round-robin balance
    sample_rows = [
        {"benchmark": "b1", "model_name": "m1", "norm_task_id": f"t{i}", "task_id": f"t{i}"}
        for i in range(4)
    ] + [
        {"benchmark": "b1", "model_name": "m2", "norm_task_id": f"t{i}", "task_id": f"t{i}"}
        for i in range(4)
    ]
    picked = select_stratified_rows(sample_rows, per_benchmark=4)
    assert len(picked) == 4
    assert sum(1 for r in picked if r["model_name"] == "m1") == 2
    assert sum(1 for r in picked if r["model_name"] == "m2") == 2

    # Task-grouped sampling preserves ALL agents belonging to each picked task
    task_rows = [
        {"benchmark": "b1", "model_name": m, "norm_task_id": f"t{i}", "task_id": f"t{i}"}
        for i in range(5)
        for m in ("m1", "m2", "m3")
    ]
    tpicked = select_stratified_task_rows(task_rows, tasks_per_benchmark=2, seed=42)
    picked_tids = {r["norm_task_id"] for r in tpicked}
    assert len(picked_tids) == 2
    assert len(tpicked) == 6  # 2 tasks * all 3 agents intact
    # Deterministic across repeated calls
    assert tpicked == select_stratified_task_rows(task_rows, tasks_per_benchmark=2, seed=42)

    # Disjoint selection via exclude_task_ids guarantees 0 overlap
    t2 = select_stratified_task_rows(
        task_rows, tasks_per_benchmark=2, seed=99, exclude_task_ids=picked_tids
    )
    t2_tids = {r["norm_task_id"] for r in t2}
    assert len(t2_tids) == 2
    assert len(picked_tids & t2_tids) == 0
