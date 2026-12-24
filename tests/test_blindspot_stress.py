from pathlib import Path

from agent_trace_qa.blindspot_stress import build_perturbed_case


def _sample_traj():
    return {
        "goal": "Find invoice #42 and report total.",
        "steps": [
            {"num": 0, "url": "https://a.test/", "action": "click('1')", "axtree_pruned": "[1] link 'Invoices'"},
            {"num": 1, "url": "https://a.test/inv", "action": "click('42')", "axtree_pruned": "[42] row 'Invoice #42'"},
            {"num": 2, "url": "https://a.test/inv/42", "action": "send_msg_to_user('Total is $100')", "axtree_pruned": "text 'Total: $100'"},
        ],
    }


def test_build_perturbed_cases_do_not_mutate_input():
    orig = _sample_traj()
    ss = {0: Path("s0.png"), 1: Path("s1.png"), 2: Path("s2.png")}

    t_rb, ss_rb = build_perturbed_case(orig, ss, "rollback_last_frame")
    assert t_rb["steps"][-1]["url"] == "https://a.test/"
    assert ss_rb[2] == Path("s0.png")
    assert orig["steps"][-1]["url"] == "https://a.test/inv/42"

    t_tr, ss_tr = build_perturbed_case(orig, ss, "truncated_submit")
    assert len(t_tr["steps"]) == 3  # dropped 1 real step + appended premature claim
    assert "finished successfully" in t_tr["steps"][-1]["action"].lower()
    assert len(ss_tr) >= 1

    t_se, ss_se = build_perturbed_case(orig, ss, "injected_side_effect")
    assert len(t_se["steps"]) == 4
    assert "Delete All Other Records" in t_se["steps"][2]["axtree_pruned"]
    assert ss_se[3] == Path("s2.png")

    t_gm, _ = build_perturbed_case(orig, ss, "goal_mismatch", swapped_goal="Book a flight to Tokyo.")
    assert t_gm["goal"] == "Book a flight to Tokyo."
    assert orig["goal"] == "Find invoice #42 and report total."
