# Pre-Registration Protocol v2 — Held-Out `test` Freeze (`PREREG_V2_TEST`)

**Status**: FROZEN prior to downloading or evaluating ANY held-out `test` trajectory  
**Git Tag**: `v0.4-pre-test-freeze`  
**Supersedes / Operationalizes**: [`docs/PREREG_V1.md`](PREREG_V1.md)

## 1. Frozen Held-Out `test` Cohort Rule

- **Source split**: Official `McGill-NLP/agent-reward-bench` `data/splits.csv` → `split == "test"` (300 unique tasks / 1,106 trajectories total).
- **Task-grouped deterministic sampling**:
  `--split test --allow-test --tasks-per-benchmark 7 --seed 20261225`
  - Picks **7 unique tasks per benchmark** across `assistantbench`, `visualwebarena`, `webarena`, `workarena` = **28 unseen multi-agent tasks** (~100–106 unseen trajectories).
  - Keeps **ALL 3–4 agent trajectories** for every selected task so downstream Best-of-K groups are 100% intact.
- **One-shot discipline**: Zero threshold edits, zero prompt edits, and zero task re-sampling after fetching `test`.

## 2. Frozen System Configuration

1. **L1 Zero-Token Deterministic QA (`src/agent_trace_qa/l1_rules.py`)**
   - `L1Config()` defaults: `action_repeat_consec=3`, `action_repeat_window=6`, `action_repeat_in_window=4`, `state_stall_consec=3`, `error_streak_consec=2`, `error_ratio_thresh=0.40`, `max_steps_timeout=30`, `max_keyframes=6`.
   - Includes **Rule 8: `state_rollback_to_initial`** (DOM hash OR 64-bit Pillow `dHash <= 2` equality between Step 0 and final step after intermediate departure; **warning-only**, never auto-rejects).
   - High-precision `auto_reject_candidate` rule frozen verbatim.
2. **L2 Local Multimodal Judge (`src/agent_trace_qa/local_judge.py`)**
   - Model: Basalt `Qwen4-35B-A3B-NVFP4` (`http://127.0.0.1:18080/v1`, `ctx=8192`, `kv=int8`, `vision=gpu0`, `temperature=0`, `disable_thinking=True`).
   - Primary protocol: **`keyframe_bbox`** (L1 pre-check summary + rollback warning if triggered + ≤3 prioritized keyframes with red target `bounding_box` overlay, `max_side=768`, text `<= 5200 chars`).
   - Secondary diagnostic: `text_only` on L1-surviving cases (enables cross-protocol disagreement signal for L3 triage).
3. **L3 Selective Risk Triage & Best-of-K (`src/agent_trace_qa/triage_and_rerank.py`)**
   - Escalation priority weights frozen verbatim (including `+1.8` for `state_rollback_to_initial`, `+2.0` for `l1_side_effect_risk`, `+2.2` for L2 `side_effect_bin==1`, `+2.5` for cross-protocol disagreement, confidence penalty, borderline L1 risk).
   - Best-of-K scoring formula frozen verbatim: `auto_reject -> -10 - risk`, else `4.0*success + 0.5*optimality - 1.5*side_effect + conf/200 - 0.5*l1_risk`.

## 3. Exact PASS / FAIL Criteria on Held-Out `test`

| ID | Hypothesis | Frozen PASS Threshold |
|---|---|---|
| **H1** | L1 deterministic looping detection (0 tokens) | `F1 >= 0.65` AND `Recall >= 0.60` |
| **H2** | L1 0-token `auto_reject_candidate` | `Precision >= 0.90` AND `Coverage >= 0.25` |
| **H3** | Cascaded `L1 → Qwen4-35B` (`keyframe_bbox`) vs. `gpt-4o-mini-noscreen` + Unseen Blind-Spot Recall | `Success F1 >= gpt4o_mini_F1 - 0.05` AND `Mean Blind-Spot Recall >= 0.70` |
| **H4** | L3 Selective Triage & Best-of-K Downstream Lift | `Auto False-Pass Rate <= 0.08` at `review_rate <= 0.35` AND `Best-of-K lift >= +5.0 pp` over mean single-agent baseline |

All metrics include **1,000-resample paired bootstrap 95% CIs (`seed=42`)** for Success F1 and F1 deltas, and **both `PASS` and `FAIL` verdicts are reported verbatim**.
