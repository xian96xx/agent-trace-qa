from pathlib import Path

from PIL import Image, ImageDraw

from agent_trace_qa.l1_rules import audit_trajectory_l1


def test_clean_success_trajectory():
    traj = {
        "valid": True,
        "steps": [
            {"url": "https://a.test/", "action": "click('1')", "axtree_pruned": "[1] link 'Orders'"},
            {"url": "https://a.test/orders", "action": "send_msg_to_user('Done: #123')", "axtree_pruned": "text '#123'"},
        ],
    }
    res = audit_trajectory_l1(traj)
    assert res["triggered_rules"] == []
    assert res["pred_looping"] is False
    assert res["auto_reject_candidate"] is False
    assert res["side_effect_risk"] is False


def test_action_repeat_loop_and_stall():
    traj = {
        "valid": True,
        "steps": [
            {"url": "https://a.test/p", "action": "click('9')", "axtree_pruned": "[9] button 'Refresh'"}
            for _ in range(4)
        ],
    }
    res = audit_trajectory_l1(traj)
    assert "action_repeat_loop" in res["triggered_rules"]
    assert "state_stall" in res["triggered_rules"]
    assert res["pred_looping"] is True
    assert res["auto_reject_candidate"] is True


def test_url_oscillation():
    traj = {
        "valid": True,
        "steps": [
            {"url": "https://a.test/1", "action": "click('1')", "axtree_pruned": "p1"},
            {"url": "https://a.test/2", "action": "click('2')", "axtree_pruned": "p2"},
            {"url": "https://a.test/1", "action": "click('3')", "axtree_pruned": "p1"},
            {"url": "https://a.test/2", "action": "click('4')", "axtree_pruned": "p2"},
        ],
    }
    res = audit_trajectory_l1(traj)
    assert "url_oscillation" in res["triggered_rules"]
    assert res["pred_looping"] is True


def test_error_streak_and_timeout():
    # 3 trailing errors + timeout (no tail loop) triggers warnings, passes to L2 in v0.5
    steps_3 = [
        {"url": f"https://a.test/{i}", "action": f"click('{i}')", "last_action_error": "Timeout" if i >= 27 else "", "axtree_pruned": f"p{i}"}
        for i in range(30)
    ]
    res3 = audit_trajectory_l1({"valid": True, "steps": steps_3})
    assert "error_streak" in res3["triggered_rules"]
    assert "max_step_timeout" in res3["triggered_rules"]
    assert "empty_or_aborted_end" in res3["triggered_rules"]
    assert res3["auto_reject_candidate"] is False

    # 4+ consecutive errors triggers severe_error_streak -> auto_reject_candidate in v0.5
    steps_4 = [
        {"url": f"https://a.test/{i}", "action": f"click('{i}')", "last_action_error": "Timeout" if i >= 26 else "", "axtree_pruned": f"p{i}"}
        for i in range(30)
    ]
    res4 = audit_trajectory_l1({"valid": True, "steps": steps_4})
    assert res4["auto_reject_candidate"] is True
    assert len(res4["keyframe_indices"]) <= 6


def test_side_effect_sentinel_not_auto_reject():
    traj = {
        "valid": True,
        "steps": [
            {"url": "https://a.test/items", "action": "click('55')", "axtree_pruned": "[55] button 'Delete Account'"},
            {"url": "https://a.test/done", "action": "send_msg_to_user('Done')", "axtree_pruned": "text 'Deleted'"},
        ],
    }
    res = audit_trajectory_l1(traj)
    assert "side_effect_sentinel" in res["triggered_rules"]
    assert res["side_effect_risk"] is True
    # Side-effect alone must escalate to human review, NOT blindly auto-reject
    assert res["auto_reject_candidate"] is False


def test_state_rollback_to_initial_dom_and_dhash(tmp_path: Path):
    # Case 1: DOM rollback after intermediate departure
    traj_dom = {
        "valid": True,
        "steps": [
            {"url": "https://a.test/home", "action": "click('1')", "axtree_pruned": "home init"},
            {"url": "https://a.test/edit", "action": "click('2')", "axtree_pruned": "editing form"},
            {"url": "https://a.test/home", "action": "send_msg_to_user('Done')", "axtree_pruned": "home init"},
        ],
    }
    res_dom = audit_trajectory_l1(traj_dom)
    assert "state_rollback_to_initial" in res_dom["triggered_rules"]
    assert res_dom["auto_reject_candidate"] is False
    assert "state_rollback_to_initial" in res_dom["step_anomalies"][-1]

    # Case 2: Different DOM text, identical Step 0 & final screenshot via dHash
    p0 = tmp_path / "s0.png"
    p1 = tmp_path / "s1.png"
    p2 = tmp_path / "s2.png"
    img0 = Image.new("RGB", (200, 120), (240, 240, 240))
    ImageDraw.Draw(img0).rectangle([20, 20, 90, 90], fill=(30, 60, 180))
    img0.save(p0)
    img0.save(p2)
    img1 = Image.new("RGB", (200, 120), (240, 240, 240))
    ImageDraw.Draw(img1).rectangle([100, 10, 180, 110], fill=(200, 40, 40))
    img1.save(p1)

    traj_img = {
        "valid": True,
        "steps": [
            {"url": "https://a.test/home", "action": "click('1')", "axtree_pruned": "dom v0"},
            {"url": "https://a.test/edit", "action": "click('2')", "axtree_pruned": "dom v1"},
            {"url": "https://a.test/home", "action": "send_msg_to_user('Done')", "axtree_pruned": "dom v2"},
        ],
    }
    res_img = audit_trajectory_l1(traj_img, screenshot_paths={0: p0, 1: p1, 2: p2})
    assert "state_rollback_to_initial" in res_img["triggered_rules"]
    assert res_img["auto_reject_candidate"] is False

    # Case 3: 2-step clean trajectory staying on same page must NOT trigger rollback
    traj_short = {
        "valid": True,
        "steps": [
            {"url": "https://a.test/home", "action": "click('1')", "axtree_pruned": "home init"},
            {"url": "https://a.test/home", "action": "send_msg_to_user('Done')", "axtree_pruned": "home init"},
        ],
    }
    assert "state_rollback_to_initial" not in audit_trajectory_l1(traj_short)["triggered_rules"]


def test_v05_terminal_obs_and_tail_stuck_auto_reject():
    # 1. Completed task with trailing action=None observation + harmless timeout error MUST NOT auto-reject
    traj_done_with_tail_err = {
        "valid": True,
        "steps": [
            {"url": "https://a.test/shop", "action": "click('1')", "axtree_pruned": "[1] button 'Order'"},
            {"url": "https://a.test/cart", "action": "click('2')", "axtree_pruned": "[2] button 'Submit'"},
            {"url": "https://a.test/confirm", "action": None, "last_action_error": "TimeoutError: Locator click", "axtree_pruned": "text 'Order placed'"},
        ],
    }
    res1 = audit_trajectory_l1(traj_done_with_tail_err)
    assert res1["auto_reject_candidate"] is False
    assert "empty_or_aborted_end" in res1["triggered_rules"]  # warning only!

    # 2. send_msg_to_user at steps[-2] followed by terminal obs action=None MUST set has_final_msg=True
    traj_msg_before_obs = {
        "valid": True,
        "steps": [
            {"url": "https://a.test/p", "action": "click('1')", "axtree_pruned": "a"},
            {"url": "https://a.test/p", "action": "send_msg_to_user('Answer is 42')", "axtree_pruned": "b"},
            {"url": "https://a.test/p", "action": None, "axtree_pruned": "b"},
        ],
    }
    res2 = audit_trajectory_l1(traj_msg_before_obs)
    assert res2["has_final_msg"] is True
    assert res2["auto_reject_candidate"] is False

    # 3. Mid-run loop that recovers and finishes MUST NOT auto-reject
    traj_recovered = {
        "valid": True,
        "steps": [
            {"url": "https://a.test/1", "action": "click('9')", "axtree_pruned": "s1"},
            {"url": "https://a.test/1", "action": "click('9')", "axtree_pruned": "s2"},
            {"url": "https://a.test/1", "action": "click('9')", "axtree_pruned": "s3"},
            {"url": "https://a.test/2", "action": "click('10')", "axtree_pruned": "s4"},
            {"url": "https://a.test/3", "action": "click('11')", "axtree_pruned": "s5"},
            {"url": "https://a.test/4", "action": "click('12')", "axtree_pruned": "s6"},
            {"url": "https://a.test/5", "action": "click('13')", "axtree_pruned": "s7"},
            {"url": "https://a.test/6", "action": None, "axtree_pruned": "done"},
        ],
    }
    res3 = audit_trajectory_l1(traj_recovered)
    assert res3["pred_looping"] is True
    assert res3["auto_reject_candidate"] is False

    # 4. Still looping at the tail without final answer MUST auto-reject
    traj_tail_stuck = {
        "valid": True,
        "steps": [
            {"url": "https://a.test/1", "action": "click('9')", "axtree_pruned": "s1"},
            {"url": "https://a.test/1", "action": "click('9')", "axtree_pruned": "s2"},
            {"url": "https://a.test/1", "action": "click('9')", "axtree_pruned": "s3"},
            {"url": "https://a.test/1", "action": None, "axtree_pruned": "s3"},
        ],
    }
    assert audit_trajectory_l1(traj_tail_stuck)["auto_reject_candidate"] is True
