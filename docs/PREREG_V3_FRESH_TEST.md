# Pre-Registration Protocol v3 — Fresh Disjoint Held-Out `test_v2` Freeze (`v0.5`)

**Status**: FROZEN prior to fetching or evaluating ANY `test_v2_fresh` trajectory  
**Git Tag**: `v0.5-pre-fresh-test-freeze`  
**Unchanged PASS/FAIL Criteria**: Exact same H1–H4 thresholds as [`docs/PREREG_V1.md`](PREREG_V1.md) (no moving goalposts).

## 1. Strictly Disjoint Fresh Cohort (`test_v2_fresh`)

- **Command**: `--split test --allow-test --tasks-per-benchmark 7 --seed 20261226 --exclude-seed 20261225`
- **Zero overlap guarantee**: Explicitly excludes all 28 tasks in `test_v1` (`seed=20261225`) and all 51 tasks in `dev` → **0% overlap** with any data inspected during `v0.4` diagnosis or `v0.5` engineering.
- Keeps ALL 3–4 agents per selected task (28 brand-new multi-agent tasks, ~100–106 unseen trajectories).

## 2. Engineering Changes from `v0.4 → v0.5`

1. **L1 Tail-Stuck Auto-Reject (`src/agent_trace_qa/l1_rules.py`)**: Fixes BrowserGym terminal `action=None` bug (`has_final_msg` now checks `act_indices[-2:]`); demotes `empty_or_aborted_end` to warning-only; hard `auto_reject_candidate` fires only on tail loops, timeout+tail-loop, tail state stall, or `>=4` consecutive errors.
2. **L2 Inline Semantic Action Grounding + Calibrated Prompt (`src/agent_trace_qa/local_judge.py`, `PROMPT_VERSION = "v0.5"`)**: Resolves `[target: ...]` inline from `axtree_pruned`, preserves head+tail of final DOM, highlights `[AGENT FINAL MESSAGE]` and `[FINAL POST-ACTION OBSERVATION]`, and removes paranoid false-reject bias.
3. **Practical Single-Trace QA CLI (`scripts/audit_trace.py`)**: End-to-end grounded scorecard + triage decision for any single trajectory JSON.

## 3. Frozen H1–H4 Acceptance Thresholds

- **H1**: L1 Looping `F1 >= 0.65` AND `Recall >= 0.60`
- **H2**: L1 0-token Auto-Reject `Precision >= 0.90` AND `Coverage >= 0.25`
- **H3**: `L1 → Qwen4-35B (keyframe_bbox)` `Success F1 >= gpt-4o-mini_F1 - 0.05` AND `Mean Blind-Spot Recall >= 0.70`
- **H4**: L3 Selective Triage `Auto FPR@35% <= 0.08` AND `Best-of-K Lift >= +5.0 pp`
