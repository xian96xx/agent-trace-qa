# Third-Party Data & Attribution

This repository contains original code, pre-registration docs, evaluation reports, aggregate figures, and a zero-dependency synthetic demo workbench (`web/`). It does **NOT** redistribute any third-party trajectories, screenshots, DOM trees, or raw cloud judge outputs.

## Benchmark Dataset: AgentRewardBench

All real-world evaluation scripts download data directly to the gitignored `data/raw/agent_reward_bench/` directory from the public Hugging Face dataset:

- **Dataset**: `McGill-NLP/agent-reward-bench` (public, non-gated)
- **Repository**: https://github.com/McGill-NLP/agent-reward-bench
- **Hugging Face**: https://huggingface.co/datasets/McGill-NLP/agent-reward-bench
- **Paper**: Xing Han Lù, Amirhossein Kazemnejad, Nicholas Meade, Arkil Patel, Dongchan Shin, Alejandra Zambrano, Karolina Stańczak, Peter Shaw, Christopher J. Pal, and Siva Reddy. *AgentRewardBench: Evaluating Automatic Evaluations of Web Agent Trajectories*. arXiv:2504.08942 (2025).

## Redistribution & Compliance Boundary

1. `data/raw/`, `runs/`, and `runs/workbench_local/` are strictly excluded by `.gitignore`.
2. The committed static demo in `web/` uses only **original synthetic GUI agent demo trajectories** authored for this repository (no WebArena, WorkArena, VisualWebArena, AssistantBench, or AgentRewardBench screenshots/traces).
3. Local inference uses user-hosted open-weight models (e.g., Basalt `Qwen4-35B-A3B` or Ollama models). No data is sent to external cloud APIs during evaluation.
4. Any downstream use of `AgentRewardBench` or its underlying benchmarks (`WebArena`, `WorkArena`, `VisualWebArena`, `AssistantBench`) must follow the upstream dataset licenses and terms of use.
