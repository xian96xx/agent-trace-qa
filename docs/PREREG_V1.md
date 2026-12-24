# Pre-Registration Protocol v1 (`PREREG_V1`)

**Status**: LOCKED (written prior to any `test`-split evaluation)  
**Dataset**: `McGill-NLP/agent-reward-bench` (official `data/splits.csv`: `dev` = 51 tasks, `test` = 300 tasks)  
**Task-ID Join Rule**: Strip `.resized` and `.improved` suffixes (`normalize_task_id`) when joining `annotations.csv` to `splits.csv`; preserve raw `task_id` and `exp_name` when loading raw trajectory/judgment files.

## 1. Zero-Leakage Discipline

1. **Development Split (`dev`, 51 tasks)**: Used exclusively for L1 rule inspection, threshold adjustment, prompt iteration, local model smoke tests, and workbench debugging.
2. **Held-Out Test Split (`test`, 300 tasks)**: **MUST NOT** be inspected or evaluated until L1 rules, L2 prompts/protocols, and L3 routing thresholds are frozen in a tagged commit. `test` evaluation runs **once** per frozen configuration.
3. **Human Ceiling**: Computed across the 106 double-annotated trajectories (reporting Cohen's κ, weighted κ for optimality, and raw agreement) as the reference ceiling for automated judges.
4. **Unsure Exclusion**: Rows labeled `Unsure` or missing are counted in inventory tables and excluded from binary classification denominators (matching AgentRewardBench convention).

## 2. Primary Falsifiable Hypotheses (PASS/FAIL Criteria on Held-Out `test`)

| ID | Hypothesis | Metric (vs. Human Primary Consensus) | PASS Threshold | FAIL Meaning |
|---|---|---|---|---|
| **H1** | L1 deterministic rules accurately detect looping at 0-token cost | `pred_looping` F1 and Recall | `F1 >= 0.65` AND `Recall >= 0.60` | Rule-based looping misses semantic/paraphrased loops; L2/semantic loop check required |
| **H2** | L1 high-precision `auto_reject_candidate` safely filters obvious failures with 0 LLM tokens | Precision on human `Unsuccessful` & Coverage | `Precision >= 0.90` AND `Coverage >= 0.25` | Auto-reject gate is too noisy to skip L2 judging safely |
| **H3** | Local multimodal judge (`keyframe_bbox` protocol) matches or approaches cloud `gpt-4o-mini` on success classification while flagging injected fake-success defects | Success F1 gap vs. `gpt-4o-mini` AND Synthetic Blind-Spot Recall | `F1 >= gpt4o_mini_F1 - 0.05` AND `Mean Blind-Spot Recall >= 0.70` | Local model/protocol cannot reliably replace low-cost cloud judge or misses silent visual failures |
| **H4** | Three-way selective triage (L1 + Local Judge + Side-Effect Sentinel) cuts false passes and yields positive Best-of-K downstream lift | False-Pass rate at ≤35% human review budget & Best-of-K success delta | `False-Pass Rate <= 0.08` at `review_rate <= 0.35` AND `Best-of-K lift >= +5.0 pp` over mean single-agent baseline | Triage routing lacks calibration; must widen human review budget or add secondary verifier |

## 3. Reporting Commitments

- Report **both** `PASS` and `FAIL` outcomes transparently without post-hoc threshold cherry-picking.
- Report exact denominators (`n`), 95% bootstrap confidence intervals where applicable, API USD cost (from upstream `cost.total_price` for cloud baselines; `$0` API cost + wall-clock latency for local models), and hardware context (RTX 5060 Ti 16GB).
- Clearly separate real benchmark numbers (`data/raw/`) from synthetic blind-spot or synthetic workbench demo records (`web/`).
