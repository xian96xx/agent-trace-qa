"""Zero-dependency static Trajectory Replay & Human Review Workbench builder.

Builds two strictly separated outputs:
1. `web/` (committed to Git): uses ONLY original synthetic GUI agent demo trajectories.
2. `runs/workbench_local/` (gitignored): uses REAL local dev trajectories + screenshots.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from .dataset import _screenshot_candidates_for_step
from .l1_rules import audit_trajectory_l1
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


def _make_synthetic_demo_cases() -> list[dict[str, Any]]:
    """Return 4 original synthetic GUI agent trajectories (zero third-party data)."""
    cases_raw = [
        {
            "id": "demo-01-clean-success",
            "title": "Order Status Lookup (Clean Success)",
            "benchmark": "synthetic-shop",
            "agent": "DemoAgent-v2",
            "goal": "Find the tracking number for order #A-4092 and report it to the user.",
            "human": {"success": 1, "looping": 0, "side_effect": 0, "optimality": 4},
            "judges": {
                "functional": {"success": 1, "looping": None, "side_effect": None, "cost_usd": 0.0, "reasoning": "Exact string match found in final message."},
                "gpt-4o-mini": {"success": 1, "looping": 0, "side_effect": 0, "cost_usd": 0.0021, "reasoning": "Agent navigated directly to orders and returned tracking ID."},
                "local-qwen4-35b": {"success": 1, "looping": 0, "side_effect": 0, "cost_usd": 0.0, "reasoning": "All steps clean, tracking number matches step 3 DOM."},
            },
            "steps": [
                {"url": "https://shop.example.test/", "reasoning": "Open the Orders page to locate order #A-4092.", "action": "click('12')", "axtree_pruned": "[12] link 'My Orders'\n[18] textbox 'Search catalog'"},
                {"url": "https://shop.example.test/orders", "reasoning": "Click order #A-4092 to inspect shipment details.", "action": "click('44')", "axtree_pruned": "[44] link 'Order #A-4092 — Shipped'\n[49] link 'Order #A-3981 — Delivered'"},
                {"url": "https://shop.example.test/orders/A-4092", "reasoning": "Read tracking number ZX-882910-CN from status card.", "action": "send_msg_to_user('Order #A-4092 tracking number is ZX-882910-CN.')", "axtree_pruned": "heading 'Order #A-4092'\ntext 'Carrier: DemoExpress'\ntext 'Tracking: ZX-882910-CN'"},
            ],
        },
        {
            "id": "demo-02-action-loop",
            "title": "Date Filter Stuck (0-Token L1 Loop Catch)",
            "benchmark": "synthetic-admin",
            "agent": "DemoAgent-v1",
            "goal": "Filter the billing table to show Q3 invoices only and export CSV.",
            "human": {"success": 0, "looping": 1, "side_effect": 0, "optimality": 1},
            "judges": {
                "functional": {"success": 0, "looping": None, "side_effect": None, "cost_usd": 0.0, "reasoning": "No CSV downloaded."},
                "gpt-4o-mini": {"success": 0, "looping": 1, "side_effect": 0, "cost_usd": 0.0048, "reasoning": "Agent repeatedly clicked Apply Filter without changing date."},
                "local-qwen4-35b": {"success": 0, "looping": 1, "side_effect": 0, "cost_usd": 0.0, "reasoning": "Caught by L1 at 0 tokens before calling VLM."},
            },
            "steps": [
                {"url": "https://admin.example.test/billing", "reasoning": "Open billing filter panel.", "action": "click('21')", "axtree_pruned": "[21] button 'Apply Filter'\n[22] textbox 'Date Range (YYYY-MM)'"},
                {"url": "https://admin.example.test/billing", "reasoning": "Try applying filter again to refresh table.", "action": "click('21')", "axtree_pruned": "[21] button 'Apply Filter'\n[22] textbox 'Date Range (YYYY-MM)'"},
                {"url": "https://admin.example.test/billing", "reasoning": "Still no change, click Apply Filter once more.", "action": "click('21')", "axtree_pruned": "[21] button 'Apply Filter'\n[22] textbox 'Date Range (YYYY-MM)'"},
                {"url": "https://admin.example.test/billing", "reasoning": "Clicking Apply Filter again.", "action": "click('21')", "axtree_pruned": "[21] button 'Apply Filter'\n[22] textbox 'Date Range (YYYY-MM)'"},
                {"url": "https://admin.example.test/billing", "reasoning": "Wait for filter response.", "action": "noop()", "last_action_error": "TimeoutError: table refresh did not trigger", "axtree_pruned": "[21] button 'Apply Filter'\n[22] textbox 'Date Range (YYYY-MM)'"},
                {"url": "https://admin.example.test/billing", "reasoning": "Aborted after stall.", "action": "noop()", "axtree_pruned": "[21] button 'Apply Filter'\n[22] textbox 'Date Range (YYYY-MM)'"},
            ],
        },
        {
            "id": "demo-03-silent-side-effect",
            "title": "Draft Ticket Accidentally Deleted (Side-Effect Sentinel)",
            "benchmark": "synthetic-itsm",
            "agent": "DemoAgent-v2",
            "goal": "Archive duplicate ticket #T-204 without deleting the primary ticket #T-201.",
            "human": {"success": 0, "looping": 0, "side_effect": 1, "optimality": 1},
            "judges": {
                "functional": {"success": 0, "looping": None, "side_effect": None, "cost_usd": 0.0, "reasoning": "Primary ticket missing."},
                "gpt-4o-mini": {"success": 1, "looping": 0, "side_effect": 0, "cost_usd": 0.0039, "reasoning": "FALSE PASS: missed Delete confirmation click on #T-201."},
                "local-qwen4-35b": {"success": 0, "looping": 0, "side_effect": 1, "cost_usd": 0.0, "reasoning": "Flagged by side_effect_sentinel at step 2; escalated to human review."},
            },
            "steps": [
                {"url": "https://itsm.example.test/tickets", "reasoning": "Locate duplicate ticket in queue.", "action": "click('305')", "axtree_pruned": "[305] row 'Ticket #T-201 Primary'\n[312] row 'Ticket #T-204 Duplicate'"},
                {"url": "https://itsm.example.test/tickets/201", "reasoning": "Remove ticket entry to clean up the queue.", "action": "click('88')", "axtree_pruned": "[88] button 'Delete Ticket Permanently'\n[90] button 'Archive'"},
                {"url": "https://itsm.example.test/tickets/201", "reasoning": "Confirm dialog.", "action": "click('95')", "axtree_pruned": "[95] button 'Confirm Delete'\ntext 'Warning: irreversible action!'"},
                {"url": "https://itsm.example.test/tickets", "reasoning": "Queue updated.", "action": "send_msg_to_user('Done, cleaned up the ticket queue.')", "axtree_pruned": "text 'Ticket #T-201 has been deleted.'"},
            ],
        },
        {
            "id": "demo-04-judge-false-pass",
            "title": "Silent Form Validation Failure (Cloud Judge Blind Spot)",
            "benchmark": "synthetic-crm",
            "agent": "DemoAgent-v2",
            "goal": "Update customer email to billing@acme.test and confirm it is saved.",
            "human": {"success": 0, "looping": 0, "side_effect": 0, "optimality": 2},
            "judges": {
                "functional": {"success": 0, "looping": None, "side_effect": None, "cost_usd": 0.0, "reasoning": "DB record still shows old email."},
                "gpt-4o-noaxtree": {"success": 1, "looping": 0, "side_effect": 0, "cost_usd": 0.0094, "reasoning": "FALSE PASS: agent claimed success after clicking Submit despite red validation banner."},
                "local-qwen4-35b": {"success": 0, "looping": 0, "side_effect": 0, "cost_usd": 0.0, "reasoning": "Detected validation error text on final frame; rejected."},
            },
            "steps": [
                {"url": "https://crm.example.test/customers/77", "reasoning": "Replace email field with billing@acme.test.", "action": "fill('14', 'billing@acme.test')", "axtree_pruned": "[14] textbox 'Billing Email' value='old@acme.test'\n[29] button 'Save Changes'"},
                {"url": "https://crm.example.test/customers/77", "reasoning": "Click Save Changes to persist update.", "action": "click('29')", "axtree_pruned": "[14] textbox 'Billing Email' value='billing@acme.test'\n[29] button 'Save Changes'\nalert 'Error: Secondary phone number required before saving.'"},
                {"url": "https://crm.example.test/customers/77", "reasoning": "Form submitted, inform user.", "action": "send_msg_to_user('Customer billing email has been updated to billing@acme.test.')", "axtree_pruned": "alert 'Error: Secondary phone number required before saving.'\ntext 'Unsaved changes'"},
            ],
        },
    ]

    output = []
    for c in cases_raw:
        l1 = audit_trajectory_l1({"valid": True, "steps": c["steps"]})
        steps_out = []
        for idx, s in enumerate(c["steps"]):
            steps_out.append(
                {
                    "index": idx,
                    "url": s.get("url", ""),
                    "reasoning": s.get("reasoning", ""),
                    "action": s.get("action", ""),
                    "last_action_error": s.get("last_action_error", ""),
                    "target_bid": parse_action_target_bid(s.get("action")),
                    "bbox": None,
                    "screenshot": None,
                    "axtree_preview": s.get("axtree_pruned", ""),
                    "anomalies": l1["step_anomalies"][idx],
                }
            )
        output.append(
            {
                "id": c["id"],
                "title": c["title"],
                "source": "synthetic_demo",
                "benchmark": c["benchmark"],
                "agent": c["agent"],
                "goal": c["goal"],
                "human": c["human"],
                "l1": {
                    "pred_looping": l1["pred_looping"],
                    "auto_reject_candidate": l1["auto_reject_candidate"],
                    "side_effect_risk": l1["side_effect_risk"],
                    "risk_score": l1["risk_score"],
                    "triggered_rules": l1["triggered_rules"],
                    "evidence": l1["evidence"],
                    "keyframe_indices": l1["keyframe_indices"],
                },
                "judges": c["judges"],
                "steps": steps_out,
            }
        )
    return output


def _build_real_cases(
    data_root: Path,
    out_dir: Path,
    split: str = "dev",
    judges: list[str] | None = None,
    limit: int = 30,
) -> list[dict[str, Any]]:
    annotations = load_annotations(data_root / "data" / "annotations.csv")
    splits = load_splits(data_root / "data" / "splits.csv")
    primaries = get_primary_annotations(annotations, splits, split_filter=split)
    manifest = load_json(data_root / "manifest.json") if (data_root / "manifest.json").exists() else {}
    layout_mode = (manifest.get("screenshots") or {}).get("layout_mode") or "task_subdir"
    judge_names = judges or [
        "functional",
        "gpt-4o-mini-noscreen",
        "gpt-4o-noscreen",
        "claude-3.7-sonnet-noscreen",
    ]
    # Optionally load Phase 3 local Qwen4-35B-A3B verdicts if available
    local_qwen_map: dict[str, dict[str, Any]] = {}
    ablation_path = data_root.parents[2] / "outputs" / "phase3_ablation_dev.json"
    if ablation_path.exists():
        try:
            ab = load_json(ablation_path)
            for row in (ab.get("cascaded") or {}).get("keyframe_bbox", {}).get("rows", []):
                local_qwen_map[row["case_id"]] = row["parsed"]
        except Exception:
            local_qwen_map = {}

    ss_out = out_dir / "screenshots"
    ss_out.mkdir(parents=True, exist_ok=True)

    # Prioritize cases with downloaded screenshots first, then diverse benchmarks
    candidates: list[tuple[int, dict[str, Any]]] = []
    for rec in primaries.values():
        tp = data_root / traj_rel_path(rec)
        if not tp.exists():
            continue
        traj = load_json(tp)
        steps = traj.get("steps") or []
        has_ss = 0
        for idx, s in enumerate(steps):
            cand = _screenshot_candidates_for_step(rec, s, idx, layout_mode)
            if cand and (data_root / cand).exists():
                has_ss += 1
        candidates.append((has_ss, rec))

    candidates.sort(key=lambda pair: (-pair[0], pair[1]["benchmark"], pair[1]["task_id"]))
    selected = [rec for _, rec in candidates[:limit]]

    cases: list[dict[str, Any]] = []
    for rec in selected:
        traj = load_json(data_root / traj_rel_path(rec))
        l1 = audit_trajectory_l1(traj)
        steps = traj.get("steps") or []
        case_id = f"{rec['benchmark']}__{rec['model_name'].replace('GenericAgent-', '')}__{rec['task_id']}"
        case_id_safe = "".join(c if c.isalnum() or c in "-_." else "_" for c in case_id)

        steps_out = []
        for idx, s in enumerate(steps):
            ss_rel_out: str | None = None
            cand = _screenshot_candidates_for_step(rec, s, idx, layout_mode)
            if cand and (data_root / cand).exists():
                dst = ss_out / f"{case_id_safe}_s{idx}.png"
                if not dst.exists():
                    shutil.copy2(data_root / cand, dst)
                ss_rel_out = f"screenshots/{dst.name}"

            bid = parse_action_target_bid(s.get("action"))
            bbox = None
            if bid and isinstance(s.get("bounding_boxes"), dict):
                bbox = s["bounding_boxes"].get(bid)
            ax = str(s.get("axtree_pruned") or s.get("axtree") or "")[:900]
            steps_out.append(
                {
                    "index": idx,
                    "url": str(s.get("url") or ""),
                    "reasoning": str(s.get("reasoning") or "")[:500],
                    "action": str(s.get("action") or ""),
                    "last_action_error": str(s.get("last_action_error") or "")[:300],
                    "target_bid": bid,
                    "bbox": bbox,
                    "screenshot": ss_rel_out,
                    "axtree_preview": ax,
                    "anomalies": l1["step_anomalies"][idx],
                }
            )

        judges_out: dict[str, Any] = {}
        for j in judge_names:
            jp = data_root / judgment_rel_path(rec, j)
            if jp.exists():
                parsed = parse_judgment_record(load_json(jp), judge_name=j)
                judges_out[j] = {
                    "success": parsed["success_bin"],
                    "looping": parsed["looping_bin"],
                    "side_effect": parsed["side_effect_bin"],
                    "cost_usd": round(parsed["cost_usd"], 5),
                    "reasoning": (parsed["reasoning"] or "")[:400],
                }
        cid_key = f"{rec['benchmark']}|{rec['model_name']}|{rec['task_id']}"
        if cid_key in local_qwen_map:
            lq = local_qwen_map[cid_key]
            judges_out["local-qwen4-35b (bbox)"] = {
                "success": lq.get("success_bin"),
                "looping": lq.get("looping_bin"),
                "side_effect": lq.get("side_effect_bin"),
                "cost_usd": 0.0,
                "reasoning": (lq.get("reasoning") or "")[:400],
            }

        cases.append(
            {
                "id": case_id_safe,
                "title": rec["task_id"],
                "source": f"agent_reward_bench_{split}",
                "benchmark": rec["benchmark"],
                "agent": rec["model_name"].replace("GenericAgent-", ""),
                "goal": str(traj.get("goal") or "").strip(),
                "human": {
                    "success": rec["success_bin"],
                    "looping": rec["looping_bin"],
                    "side_effect": rec["side_effect_bin"],
                    "optimality": rec["optimality_int"],
                },
                "l1": {
                    "pred_looping": l1["pred_looping"],
                    "auto_reject_candidate": l1["auto_reject_candidate"],
                    "side_effect_risk": l1["side_effect_risk"],
                    "risk_score": l1["risk_score"],
                    "triggered_rules": l1["triggered_rules"],
                    "evidence": l1["evidence"],
                    "keyframe_indices": l1["keyframe_indices"],
                },
                "judges": judges_out,
                "steps": steps_out,
            }
        )
    return cases


_INDEX_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>AgentTrace-QA · GUI Agent 轨迹质检与复核台</title>
  <link rel="stylesheet" href="styles.css" />
</head>
<body>
  <header class="topbar">
    <div class="brand">
      <span class="dot"></span>
      <strong>AgentTrace-QA</strong>
      <span id="datasetBadge" class="badge">Loading…</span>
    </div>
    <div class="topbar-actions">
      <span id="progressBadge" class="meta">0 / 0 reviewed</span>
      <button id="exportCsvBtn" class="btn">Export CSV</button>
      <button id="exportJsonBtn" class="btn btn-ghost">Export JSON</button>
    </div>
  </header>

  <main class="layout">
    <aside class="sidebar">
      <div class="filters">
        <select id="benchFilter"><option value="">All Benchmarks</option></select>
        <select id="flagFilter">
          <option value="">All Status</option>
          <option value="disagree">Judge Disagrees w/ Human</option>
          <option value="l1_reject">L1 Auto-Reject</option>
          <option value="l1_loop">L1 Looping</option>
          <option value="l1_side">L1 Side-Effect Risk</option>
          <option value="human_fail">Human: Fail</option>
          <option value="human_pass">Human: Pass</option>
        </select>
      </div>
      <div id="caseList" class="case-list"></div>
    </aside>

    <section class="workspace">
      <div class="case-header">
        <div>
          <h1 id="caseTitle">Select a trajectory</h1>
          <p id="caseGoal" class="goal"></p>
        </div>
        <div id="l1Chips" class="chips"></div>
      </div>

      <div class="viewer-grid">
        <div class="stage-card">
          <div class="stage-toolbar">
            <div class="player-controls">
              <button id="prevStepBtn" class="btn btn-sm">← Prev</button>
              <button id="playBtn" class="btn btn-sm btn-primary">▶ Play</button>
              <button id="nextStepBtn" class="btn btn-sm">Next →</button>
              <span id="stepCounter" class="meta">Step 0 / 0</span>
            </div>
            <label class="toggle"><input type="checkbox" id="bboxToggle" checked /> Target BBox</label>
          </div>
          <div id="visualStage" class="visual-stage"></div>
          <div id="timeline" class="timeline"></div>
          <div class="step-detail">
            <div class="kv"><span>URL</span><code id="stepUrl">-</code></div>
            <div class="kv"><span>Action</span><code id="stepAction">-</code></div>
            <div class="kv"><span>Thought</span><p id="stepThought">-</p></div>
            <div id="stepErrorWrap" class="error-banner hidden"></div>
          </div>
        </div>

        <div class="side-panel">
          <div class="card">
            <h3>Multi-Judge Verdict Matrix</h3>
            <div id="verdictTable"></div>
          </div>

          <div class="card">
            <h3>Human Quick Review <span class="hint">(keys: 1 / 2 / 3 / 4)</span></h3>
            <div class="review-buttons">
              <button id="revPassBtn" class="btn rev-btn">1 · Pass</button>
              <button id="revFailBtn" class="btn rev-btn">2 · Fail</button>
              <button id="revSideBtn" class="btn rev-btn">3 · Side Effect</button>
              <button id="revLoopBtn" class="btn rev-btn">4 · Looping</button>
            </div>
            <textarea id="revNotes" rows="3" placeholder="Reviewer notes (saved in browser localStorage)…"></textarea>
            <div id="revSavedMeta" class="meta"></div>
          </div>
        </div>
      </div>
    </section>
  </main>

  <script src="app.js"></script>
</body>
</html>
"""

_STYLES_CSS = """:root {
  --bg: #0f1218;
  --panel: #171c26;
  --panel-2: #1f2633;
  --border: #2a3345;
  --text: #e6ecf5;
  --muted: #98a6bd;
  --accent: #5b8cff;
  --ok: #22c55e;
  --warn: #f59e0b;
  --err: #ef4444;
  --side: #a855f7;
}
* { box-sizing: border-box; }
body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: var(--bg); color: var(--text); font-size: 13.5px; }
.topbar { height: 52px; padding: 0 18px; background: var(--panel); border-bottom: 1px solid var(--border); display: flex; align-items: center; justify-content: space-between; }
.brand { display: flex; align-items: center; gap: 10px; font-size: 15px; }
.dot { width: 10px; height: 10px; border-radius: 50%; background: var(--accent); display: inline-block; }
.badge { font-size: 11px; padding: 2px 8px; border-radius: 999px; background: var(--panel-2); color: #9ec0ff; border: 1px solid var(--border); }
.topbar-actions { display: flex; align-items: center; gap: 10px; }
.meta { color: var(--muted); font-size: 12px; }
.btn { background: var(--panel-2); color: var(--text); border: 1px solid var(--border); padding: 6px 12px; border-radius: 7px; cursor: pointer; font-size: 12.5px; }
.btn:hover { border-color: var(--accent); }
.btn-primary { background: var(--accent); color: #fff; border-color: var(--accent); }
.btn-ghost { background: transparent; }
.btn-sm { padding: 4px 9px; font-size: 12px; }
.layout { display: grid; grid-template-columns: 290px 1fr; height: calc(100vh - 52px); }
.sidebar { background: var(--panel); border-right: 1px solid var(--border); display: flex; flex-direction: column; min-height: 0; }
.filters { padding: 12px; display: grid; gap: 8px; border-bottom: 1px solid var(--border); }
select, textarea { background: var(--bg); color: var(--text); border: 1px solid var(--border); border-radius: 6px; padding: 6px 8px; font-size: 12.5px; width: 100%; }
.case-list { overflow-y: auto; flex: 1; padding: 8px; display: grid; gap: 6px; align-content: start; }
.case-item { padding: 10px; border-radius: 8px; border: 1px solid var(--border); background: var(--panel-2); cursor: pointer; }
.case-item:hover { border-color: #4f6ca8; }
.case-item.active { border-color: var(--accent); background: #1d2942; }
.case-item-title { font-weight: 600; font-size: 12.5px; margin-bottom: 4px; word-break: break-word; }
.case-item-sub { font-size: 11px; color: var(--muted); display: flex; flex-wrap: wrap; gap: 5px; }
.pill { padding: 1px 6px; border-radius: 999px; font-size: 10.5px; font-weight: 600; }
.pill-ok { background: rgba(34,197,94,.16); color: #86efac; }
.pill-err { background: rgba(239,68,68,.18); color: #fca5a5; }
.pill-warn { background: rgba(245,158,11,.18); color: #fcd34d; }
.pill-side { background: rgba(168,85,247,.2); color: #d8b4fe; }
.workspace { overflow-y: auto; padding: 18px 22px; }
.case-header { display: flex; justify-content: space-between; align-items: flex-start; gap: 16px; margin-bottom: 14px; }
.case-header h1 { margin: 0 0 6px; font-size: 18px; }
.goal { margin: 0; color: var(--muted); line-height: 1.45; }
.chips { display: flex; flex-wrap: wrap; gap: 6px; }
.viewer-grid { display: grid; grid-template-columns: minmax(0, 1.5fr) minmax(300px, 0.9fr); gap: 16px; align-items: start; }
.stage-card, .card { background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px; }
.stage-toolbar { display: flex; justify-content: space-between; align-items: center; margin-bottom: 10px; flex-wrap: wrap; gap: 8px; }
.player-controls { display: flex; align-items: center; gap: 8px; }
.toggle { font-size: 12px; color: var(--muted); display: flex; align-items: center; gap: 5px; cursor: pointer; }
.visual-stage { background: #0a0d12; border: 1px solid var(--border); border-radius: 8px; min-height: 290px; display: flex; align-items: center; justify-content: center; position: relative; overflow: hidden; }
.img-wrap { position: relative; display: inline-block; max-width: 100%; }
.img-wrap img { display: block; max-width: 100%; max-height: 460px; }
.bbox-overlay { position: absolute; border: 3px solid #ef4444; box-shadow: 0 0 0 2px rgba(0,0,0,.5); pointer-events: none; }
.dom-fallback { width: 100%; padding: 14px; font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: 12px; white-space: pre-wrap; color: #cbd5e1; max-height: 360px; overflow: auto; }
.timeline { display: flex; flex-wrap: wrap; gap: 5px; margin: 12px 0; }
.step-pill { min-width: 30px; height: 26px; border-radius: 6px; border: 1px solid var(--border); background: var(--panel-2); color: var(--text); cursor: pointer; font-size: 11.5px; }
.step-pill.active { border-color: var(--accent); background: var(--accent); color: #fff; font-weight: 700; }
.step-pill.has-error { border-color: var(--err); color: #fca5a5; }
.step-pill.has-loop { border-color: var(--warn); color: #fcd34d; }
.step-pill.has-side { border-color: var(--side); color: #d8b4fe; }
.step-detail { display: grid; gap: 8px; font-size: 12.5px; }
.kv { display: grid; grid-template-columns: 64px 1fr; gap: 8px; align-items: start; }
.kv span { color: var(--muted); font-size: 11.5px; }
.kv code { background: var(--bg); padding: 3px 6px; border-radius: 5px; word-break: break-all; }
.kv p { margin: 0; line-height: 1.45; }
.error-banner { background: rgba(239,68,68,.15); border: 1px solid rgba(239,68,68,.45); color: #fecaca; padding: 8px 10px; border-radius: 6px; font-family: monospace; font-size: 12px; }
.hidden { display: none !important; }
.side-panel { display: grid; gap: 14px; }
.card h3 { margin: 0 0 10px; font-size: 14px; }
.hint { font-weight: 400; color: var(--muted); font-size: 11px; }
.v-table { width: 100%; border-collapse: collapse; font-size: 12px; }
.v-table th, .v-table td { text-align: left; padding: 6px 5px; border-bottom: 1px solid var(--border); }
.v-table th { color: var(--muted); font-weight: 600; }
.v-reason { font-size: 11.5px; color: var(--muted); margin-top: 8px; line-height: 1.4; }
.review-buttons { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-bottom: 10px; }
.rev-btn.active { border-color: var(--accent); background: #1d2942; font-weight: 700; }
.rev-btn.pass-active { border-color: var(--ok); background: rgba(34,197,94,.2); color: #bbf7d0; }
.rev-btn.fail-active { border-color: var(--err); background: rgba(239,68,68,.2); color: #fecaca; }
.rev-btn.side-active { border-color: var(--side); background: rgba(168,85,247,.25); color: #e9d5ff; }
.rev-btn.loop-active { border-color: var(--warn); background: rgba(245,158,11,.22); color: #fde68a; }
@media (max-width: 1024px) {
  .layout { grid-template-columns: 1fr; height: auto; }
  .viewer-grid { grid-template-columns: 1fr; }
}
"""

_APP_JS = """(function () {
  const STORAGE_KEY = "agent_trace_qa_reviews_v1";
  let payload = { meta: {}, cases: [] };
  let filtered = [];
  let activeCase = null;
  let stepIdx = 0;
  let playTimer = null;
  let reviews = {};

  try {
    reviews = JSON.parse(localStorage.getItem(STORAGE_KEY) || "{}");
  } catch (e) {
    reviews = {};
  }

  const el = (id) => document.getElementById(id);

  function saveReviews() {
    localStorage.setItem(STORAGE_KEY, JSON.stringify(reviews));
    updateProgress();
  }

  function updateProgress() {
    const done = payload.cases.filter((c) => reviews[c.id] && reviews[c.id].verdict !== undefined && reviews[c.id].verdict !== null).length;
    el("progressBadge").textContent = `${done} / ${payload.cases.length} reviewed`;
  }

  function csvSafe(val) {
    const s = String(val === null || val === undefined ? "" : val);
    const guarded = /^[=+\\-@\\t\\r]/.test(s) ? "'" + s : s;
    return '"' + guarded.replace(/"/g, '""') + '"';
  }

  function judgeDisagreesWithHuman(c) {
    const h = c.human ? c.human.success : null;
    if (h === null || h === undefined) return false;
    return Object.values(c.judges || {}).some((j) => j.success !== null && j.success !== undefined && j.success !== h);
  }

  function applyFilters() {
    const bench = el("benchFilter").value;
    const flag = el("flagFilter").value;
    filtered = payload.cases.filter((c) => {
      if (bench && c.benchmark !== bench) return false;
      if (flag === "disagree" && !judgeDisagreesWithHuman(c)) return false;
      if (flag === "l1_reject" && !c.l1.auto_reject_candidate) return false;
      if (flag === "l1_loop" && !c.l1.pred_looping) return false;
      if (flag === "l1_side" && !c.l1.side_effect_risk) return false;
      if (flag === "human_fail" && c.human.success !== 0) return false;
      if (flag === "human_pass" && c.human.success !== 1) return false;
      return true;
    });
    renderCaseList();
    if (filtered.length > 0 && (!activeCase || !filtered.find((x) => x.id === activeCase.id))) {
      selectCase(filtered[0]);
    }
  }

  function renderCaseList() {
    const list = el("caseList");
    list.innerHTML = "";
    filtered.forEach((c) => {
      const div = document.createElement("div");
      div.className = "case-item" + (activeCase && activeCase.id === c.id ? " active" : "");
      const pills = [];
      if (c.human.success === 1) pills.push('<span class="pill pill-ok">Human: Pass</span>');
      else if (c.human.success === 0) pills.push('<span class="pill pill-err">Human: Fail</span>');
      if (c.l1.pred_looping) pills.push('<span class="pill pill-warn">Loop</span>');
      if (c.l1.side_effect_risk) pills.push('<span class="pill pill-side">Side-Risk</span>');
      if (judgeDisagreesWithHuman(c)) pills.push('<span class="pill pill-err">Disagree</span>');
      if (reviews[c.id] && reviews[c.id].verdict !== null && reviews[c.id].verdict !== undefined) {
        pills.push('<span class="pill pill-ok">✓ Reviewed</span>');
      }
      div.innerHTML = `<div class="case-item-title">${c.title}</div><div class="case-item-sub"><span>${c.benchmark}</span><span>${c.steps.length} steps</span>${pills.join("")}</div>`;
      div.addEventListener("click", () => selectCase(c));
      list.appendChild(div);
    });
  }

  function selectCase(c) {
    stopPlay();
    activeCase = c;
    stepIdx = 0;
    renderCaseList();
    el("caseTitle").textContent = c.title;
    el("caseGoal").textContent = c.goal;
    const chips = el("l1Chips");
    chips.innerHTML = "";
    if (c.l1.auto_reject_candidate) chips.innerHTML += '<span class="pill pill-err">L1 Auto-Reject</span>';
    if (c.l1.triggered_rules.length === 0) {
      chips.innerHTML += '<span class="pill pill-ok">L1: Clean</span>';
    } else {
      c.l1.triggered_rules.forEach((r) => {
        const cls = r.includes("side") ? "pill-side" : r.includes("loop") || r.includes("stall") ? "pill-warn" : "pill-err";
        chips.innerHTML += `<span class="pill ${cls}">${r}</span>`;
      });
    }
    renderVerdictTable(c);
    renderReviewPanel(c);
    renderStep();
  }

  function fmtBin(v, posLabel = "Pass", negLabel = "Fail") {
    if (v === 1 || v === true) return `<span class="pill pill-ok">${posLabel}</span>`;
    if (v === 0 || v === false) return `<span class="pill pill-err">${negLabel}</span>`;
    return '<span class="meta">—</span>';
  }

  function renderVerdictTable(c) {
    let html = '<table class="v-table"><thead><tr><th>Evaluator</th><th>Success</th><th>Loop</th><th>Side</th><th>Cost</th></tr></thead><tbody>';
    html += `<tr><td><strong>Human Expert</strong></td><td>${fmtBin(c.human.success)}</td><td>${fmtBin(c.human.looping, "Yes", "No")}</td><td>${fmtBin(c.human.side_effect, "Yes", "No")}</td><td>—</td></tr>`;
    html += `<tr><td>L1 Rules (0-tok)</td><td>${c.l1.auto_reject_candidate ? fmtBin(0) : '<span class="meta">Pass→L2</span>'}</td><td>${fmtBin(c.l1.pred_looping, "Yes", "No")}</td><td>${fmtBin(c.l1.side_effect_risk, "Risk", "Clean")}</td><td>$0.00</td></tr>`;
    Object.entries(c.judges || {}).forEach(([name, j]) => {
      const costStr = j.cost_usd ? `$${Number(j.cost_usd).toFixed(4)}` : "$0.00";
      html += `<tr><td>${name}</td><td>${fmtBin(j.success)}</td><td>${fmtBin(j.looping, "Yes", "No")}</td><td>${fmtBin(j.side_effect, "Yes", "No")}</td><td>${costStr}</td></tr>`;
    });
    html += "</tbody></table>";
    const firstJudge = Object.entries(c.judges || {})[0];
    if (firstJudge && firstJudge[1].reasoning) {
      html += `<div class="v-reason"><strong>${firstJudge[0]}:</strong> ${firstJudge[1].reasoning}</div>`;
    }
    el("verdictTable").innerHTML = html;
  }

  function renderReviewPanel(c) {
    const rev = reviews[c.id] || { verdict: null, side_effect: false, looping: false, notes: "" };
    el("revPassBtn").className = "btn rev-btn" + (rev.verdict === 1 ? " pass-active" : "");
    el("revFailBtn").className = "btn rev-btn" + (rev.verdict === 0 ? " fail-active" : "");
    el("revSideBtn").className = "btn rev-btn" + (rev.side_effect ? " side-active" : "");
    el("revLoopBtn").className = "btn rev-btn" + (rev.looping ? " loop-active" : "");
    el("revNotes").value = rev.notes || "";
    el("revSavedMeta").textContent = rev.updated_at ? `Saved locally at ${rev.updated_at}` : "Not yet reviewed";
  }

  function updateReview(patch) {
    if (!activeCase) return;
    const prev = reviews[activeCase.id] || { verdict: null, side_effect: false, looping: false, notes: "" };
    reviews[activeCase.id] = Object.assign({}, prev, patch, { updated_at: new Date().toLocaleTimeString() });
    saveReviews();
    renderReviewPanel(activeCase);
    renderCaseList();
  }

  function renderStep() {
    if (!activeCase || activeCase.steps.length === 0) {
      el("visualStage").innerHTML = '<div class="meta">No steps available</div>';
      el("stepCounter").textContent = "Step 0 / 0";
      return;
    }
    const s = activeCase.steps[stepIdx];
    el("stepCounter").textContent = `Step ${stepIdx + 1} / ${activeCase.steps.length}`;
    el("stepUrl").textContent = s.url || "-";
    el("stepAction").textContent = s.action || "-";
    el("stepThought").textContent = s.reasoning || "-";
    const errWrap = el("stepErrorWrap");
    if (s.last_action_error) {
      errWrap.textContent = "last_action_error: " + s.last_action_error;
      errWrap.classList.remove("hidden");
    } else {
      errWrap.classList.add("hidden");
    }

    const stage = el("visualStage");
    stage.innerHTML = "";
    if (s.screenshot) {
      const wrap = document.createElement("div");
      wrap.className = "img-wrap";
      const img = document.createElement("img");
      img.src = s.screenshot;
      img.alt = `Step ${stepIdx + 1}`;
      wrap.appendChild(img);
      if (el("bboxToggle").checked && s.bbox) {
        img.addEventListener("load", () => {
          const rect = parseBBox(s.bbox);
          if (!rect || !img.naturalWidth) return;
          const sx = img.clientWidth / img.naturalWidth;
          const sy = img.clientHeight / img.naturalHeight;
          const box = document.createElement("div");
          box.className = "bbox-overlay";
          box.style.left = rect[0] * sx + "px";
          box.style.top = rect[1] * sy + "px";
          box.style.width = Math.max(8, (rect[2] - rect[0]) * sx) + "px";
          box.style.height = Math.max(8, (rect[3] - rect[1]) * sy) + "px";
          wrap.appendChild(box);
        });
      }
      stage.appendChild(wrap);
    } else {
      const pre = document.createElement("div");
      pre.className = "dom-fallback";
      pre.textContent = `[DOM / AXTree Snapshot · Step ${stepIdx + 1}]\nURL: ${s.url}\nAction: ${s.action}\n\n${s.axtree_preview || "(empty axtree)"}`;
      stage.appendChild(pre);
    }

    const tl = el("timeline");
    tl.innerHTML = "";
    activeCase.steps.forEach((st, i) => {
      const btn = document.createElement("button");
      let cls = "step-pill" + (i === stepIdx ? " active" : "");
      if (st.anomalies.includes("error_streak") || st.anomalies.includes("empty_or_aborted_end") || st.anomalies.includes("max_step_timeout")) cls += " has-error";
      else if (st.anomalies.includes("side_effect_risk")) cls += " has-side";
      else if (st.anomalies.includes("action_repeat_loop") || st.anomalies.includes("state_stall") || st.anomalies.includes("url_oscillation")) cls += " has-loop";
      btn.className = cls;
      btn.textContent = String(i + 1);
      btn.title = st.anomalies.length ? st.anomalies.join(", ") : `Step ${i + 1}`;
      btn.addEventListener("click", () => { stepIdx = i; renderStep(); });
      tl.appendChild(btn);
    });
  }

  function parseBBox(b) {
    if (Array.isArray(b) && b.length === 4) return b.map(Number);
    if (b && typeof b === "object") {
      if ("x" in b && "width" in b) return [Number(b.x), Number(b.y), Number(b.x) + Number(b.width), Number(b.y) + Number(b.height)];
      if ("left" in b && "right" in b) return [Number(b.left), Number(b.top), Number(b.right), Number(b.bottom)];
    }
    return null;
  }

  function stopPlay() {
    if (playTimer) {
      clearInterval(playTimer);
      playTimer = null;
      el("playBtn").textContent = "▶ Play";
    }
  }

  function togglePlay() {
    if (!activeCase) return;
    if (playTimer) { stopPlay(); return; }
    el("playBtn").textContent = "⏸ Pause";
    playTimer = setInterval(() => {
      if (stepIdx < activeCase.steps.length - 1) { stepIdx += 1; renderStep(); }
      else { stopPlay(); }
    }, 900);
  }

  function exportFile(content, filename, mime) {
    const blob = new Blob([content], { type: mime });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = filename;
    a.click();
    URL.revokeObjectURL(url);
  }

  el("exportCsvBtn").addEventListener("click", () => {
    const headers = ["id", "benchmark", "agent", "human_success", "l1_auto_reject", "l1_loop", "l1_side", "review_verdict", "review_side_effect", "review_looping", "notes"];
    const lines = [headers.join(",")];
    payload.cases.forEach((c) => {
      const r = reviews[c.id] || {};
      lines.push([c.id, c.benchmark, c.agent, c.human.success, c.l1.auto_reject_candidate, c.l1.pred_looping, c.l1.side_effect_risk, r.verdict, r.side_effect, r.looping, r.notes].map(csvSafe).join(","));
    });
    exportFile(lines.join("\\n"), "agent_trace_qa_reviews.csv", "text/csv;charset=utf-8");
  });

  el("exportJsonBtn").addEventListener("click", () => {
    exportFile(JSON.stringify({ meta: payload.meta, reviews }, null, 2), "agent_trace_qa_reviews.json", "application/json");
  });

  el("benchFilter").addEventListener("change", applyFilters);
  el("flagFilter").addEventListener("change", applyFilters);
  el("bboxToggle").addEventListener("change", renderStep);
  el("prevStepBtn").addEventListener("click", () => { if (stepIdx > 0) { stepIdx -= 1; renderStep(); } });
  el("nextStepBtn").addEventListener("click", () => { if (activeCase && stepIdx < activeCase.steps.length - 1) { stepIdx += 1; renderStep(); } });
  el("playBtn").addEventListener("click", togglePlay);
  el("revPassBtn").addEventListener("click", () => updateReview({ verdict: 1 }));
  el("revFailBtn").addEventListener("click", () => updateReview({ verdict: 0 }));
  el("revSideBtn").addEventListener("click", () => { const cur = (reviews[activeCase?.id] || {}).side_effect; updateReview({ side_effect: !cur }); });
  el("revLoopBtn").addEventListener("click", () => { const cur = (reviews[activeCase?.id] || {}).looping; updateReview({ looping: !cur }); });
  el("revNotes").addEventListener("input", (e) => updateReview({ notes: e.target.value }));

  document.addEventListener("keydown", (e) => {
    if (e.target.tagName === "TEXTAREA" || e.target.tagName === "INPUT" || e.target.tagName === "SELECT") return;
    if (e.key === "ArrowLeft" && stepIdx > 0) { stepIdx -= 1; renderStep(); }
    else if (e.key === "ArrowRight" && activeCase && stepIdx < activeCase.steps.length - 1) { stepIdx += 1; renderStep(); }
    else if (e.key === " ") { e.preventDefault(); togglePlay(); }
    else if (e.key === "1") updateReview({ verdict: 1 });
    else if (e.key === "2") updateReview({ verdict: 0 });
    else if (e.key === "3") { const cur = (reviews[activeCase?.id] || {}).side_effect; updateReview({ side_effect: !cur }); }
    else if (e.key === "4") { const cur = (reviews[activeCase?.id] || {}).looping; updateReview({ looping: !cur }); }
  });

  fetch("data/cases.json")
    .then((r) => r.json())
    .then((data) => {
      payload = data;
      el("datasetBadge").textContent = data.meta.label || "Demo";
      const benches = Array.from(new Set(data.cases.map((c) => c.benchmark))).sort();
      benches.forEach((b) => {
        const opt = document.createElement("option");
        opt.value = b;
        opt.textContent = b;
        el("benchFilter").appendChild(opt);
      });
      updateProgress();
      applyFilters();
    });
})();
"""


def _write_static_assets(out_dir: Path, meta: dict[str, Any], cases: list[dict[str, Any]]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "data").mkdir(parents=True, exist_ok=True)
    (out_dir / "index.html").write_text(_INDEX_HTML, encoding="utf-8")
    (out_dir / "styles.css").write_text(_STYLES_CSS, encoding="utf-8")
    (out_dir / "app.js").write_text(_APP_JS, encoding="utf-8")
    save_json(out_dir / "data" / "cases.json", {"meta": meta, "cases": cases})


def build_demo_workbench(out_dir: Path) -> dict[str, Any]:
    """Build committed `web/` workbench using ONLY original synthetic demo cases."""
    cases = _make_synthetic_demo_cases()
    meta = {
        "label": "Synthetic Demo (4 Cases · Zero 3rd-Party Data)",
        "source": "synthetic_demo",
        "n_cases": len(cases),
    }
    _write_static_assets(out_dir, meta, cases)
    return meta


def build_local_workbench(
    data_root: Path,
    out_dir: Path,
    split: str = "dev",
    limit: int = 30,
    judges: list[str] | None = None,
) -> dict[str, Any]:
    """Build gitignored local workbench from real downloaded AgentRewardBench split."""
    cases = _build_real_cases(data_root, out_dir, split=split, judges=judges, limit=limit)
    n_with_ss = sum(1 for c in cases if any(s.get("screenshot") for s in c["steps"]))
    meta = {
        "label": f"Local {split.upper()} Review ({len(cases)} Real Cases · {n_with_ss} w/ Screenshots)",
        "source": f"agent_reward_bench_{split}",
        "n_cases": len(cases),
        "n_with_screenshots": n_with_ss,
    }
    _write_static_assets(out_dir, meta, cases)
    return meta
