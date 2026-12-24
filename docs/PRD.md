# PRD: AgentTrace-QA (Local-First GUI/Web Agent Trajectory QA Platform)

## 1. Problem Statement

Production GUI / Web Agent pipelines fail silently and expensively:
- On public real-world trajectories (`McGill-NLP/agent-reward-bench`: 1,302 unique trajectories / 1,408 human expert annotations across `WebArena`, `WorkArena`, `VisualWebArena`, `AssistantBench`), **~72% of trajectories fail**, **~50% exhibit looping**, and **~6.5% cause unintended side effects**.
- Calling frontier cloud VLM judges (e.g., GPT-4o, Claude 3.7 Sonnet) on every trajectory is costly, slow, and **still produces false passes** on subtle silent failures.
- Naive environment-rule checkers (`functional`) miss semantic partial completions, hidden side effects, and loop waste.

**Product Goal**: Build a reproducible, zero-cloud-API trajectory QA & risk triage platform running on a single consumer GPU (RTX 5060 Ti 16GB) that:
1. Intercepts obvious loops, stalls, and broken runs at **0-token cost** (L1 deterministic rules).
2. Audits **local LLM/VLM judge protocols** (Basalt `Qwen4-35B-A3B` and Ollama `qwen3:4b` / `qwen3-vl:8b` / `gemma4:12b`) against published cloud judges and exposes their blind spots via controlled synthetic defect injection (L2).
3. Routes uncertain or high-risk trajectories (especially side-effect candidates) to humans via **selective automation** and demonstrates downstream **Best-of-K success-rate lift** (L3).
4. Ships a **zero-build-dependency Trajectory Replay & Review Workbench** for fast human verification.

## 2. Target Users & Core Workflows

| User Persona | Pain Point | Core Capability |
|---|---|---|
| **AI Product Manager / Eval Lead** | Cannot justify cloud Judge spend or tell which errors break users | Precision/Recall/False-Pass vs. USD-cost Pareto chart + Human κ ceiling |
| **Agent Platform Engineer** | Agents loop endlessly or silently submit bad state | L1 0-token rule engine + `side_effect_sentinel` + keyframe bbox extractor |
| **QA Reviewer / Human Annotator** | Reading 30-step raw JSON logs is slow and error-prone | Synchronized step-timeline replay + target bbox overlay + keyboard triage (`1/2/3/4`) |

## 3. Three-Tier Architecture

1. **L1 · Deterministic Trajectory QA (`src/agent_trace_qa/l1_rules.py`)**
   - Pure Python, millisecond latency, 0 tokens.
   - Rules: `action_repeat_loop`, `url_oscillation`, `error_streak`, `state_stall`, `max_step_timeout`, `empty_or_aborted_end`, `side_effect_sentinel`.
   - Emits per-step anomaly attributions, `pred_looping`, `auto_reject_candidate`, `side_effect_risk`, and compact `keyframe_indices` for L2.
2. **L2 · Local VLM/LLM Judge & Blind-Spot Audit (`src/agent_trace_qa/local_judge.py`)**
   - Supports OpenAI-compatible local servers (Basalt `Qwen4-35B-A3B` at `http://127.0.0.1:8080/v1`) and Ollama (`http://127.0.0.1:11434`).
   - Strict localhost proxy bypass (`trust_env=False`) + SQLite content-addressed resume cache.
   - Input protocol ablation: `text_only` vs. `last_k_screens` vs. `keyframe_bbox` (red pixel box overlay on targeted `bid` from `bounding_boxes`).
   - Planned synthetic "fake success" blind-spot stress test (rollback last frame, injected side effect, truncated submit step, mismatched goal).
3. **L3 · Selective Risk Triage & Best-of-K Downstream Lift (Phase 3/4)**
   - Three-way routing: `Auto-Pass` / `Auto-Reject` / `Human-Review`.
   - ROI curve: Human review budget (%) vs. False-Pass rate & Side-Effect recall.
   - Downstream Best-of-K selection across the 4 real Agent trajectories per task (`GPT-4o`, `Claude 3.7 Sonnet`, `Qwen2.5-VL-72B`, `Llama 3.3 70B`) vs. Oracle ceiling.
4. **Interactive Trajectory Replay & Review Workbench (`src/agent_trace_qa/workbench_builder.py`)**
   - Zero-dependency static HTML/CSS/JS.
   - `web/`: committed synthetic demo (4 representative scenarios, zero third-party data).
   - `runs/workbench_local/`: gitignored local review UI over real `dev` trajectories & screenshots.

## 4. Non-Goals & Compliance

- Does NOT redistribute third-party trajectories, screenshots, or judge responses.
- Does NOT run untrusted live browser actions against production sites.
- Never tunes thresholds or prompts on the official held-out `test` split (300 tasks).

## 5. Phased Delivery Roadmap

- **Phase 1 (Current)**: Repo scaffold, PRD & pre-registration, `dev` data pull, full 1,408-row dataset inventory, 106-pair human Cohen's κ ceiling, cloud judge baseline table & `fig1`.
- **Phase 2 (Current)**: L1 deterministic engine evaluation on `dev` vs. cloud judges (`fig2`), local Ollama smoke test with SQLite resume cache, zero-dependency synthetic + local real Trajectory Replay Workbench.
- **Phase 3 (Next)**: Full L2 local ablation (`Qwen4-35B-A3B` / `gemma4:12b` / `qwen3-vl:8b` / `qwen3:4b`) across `text_only` / `last_k_screens` / `keyframe_bbox` + 4-type synthetic blind-spot test.
- **Phase 4 (Next)**: Lock parameters, run **once** on held-out `test` (300 tasks), publish L3 triage ROI curve, Best-of-K lift, and final showcase README.
