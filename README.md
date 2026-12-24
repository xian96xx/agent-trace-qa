# AgentTrace-QA

**面向 GUI / Web Agent 的全本地分层轨迹质检、Judge 盲点审计与人机风险分流平台**

基于公开数据集 [`McGill-NLP/agent-reward-bench`](https://huggingface.co/datasets/McGill-NLP/agent-reward-bench)（1,302 条真实多模型执行轨迹 / 1,408 条专家标注 / 106 条双人复标），在单张消费级显卡（RTX 5060 Ti 16GB）上运行 **L1 零 Token 确定性规则 + L2 本地多模态 `Qwen4-35B-A3B`（Basalt）+ L3 三路风险分流与 Best-of-K 闭环**，实现**零云端 API、可断点续跑、严格防泄漏**的 Agent 质检体系。

> **当前进度**：已完成 **Phase 1（全量盘点 + 人类 κ 上限）**、**Phase 2（L1 确定性引擎 + 交互审核台）** 与 **Phase 3（本地 `Qwen4-35B-A3B` 协议消融 + 4 类伪成功盲点压测 + L3 分流 ROI & Best-of-K 闭环）**。所有实验与调参严格限制在官方 `dev`（51 任务 / 196 轨迹）上；留出 `test`（300 任务）按 [`docs/PREREG_V1.md`](docs/PREREG_V1.md) 保持未触碰，待 Phase 4 冻结一次性验收。

---

## 核心实测总览（Phase 1 – Phase 3，`dev` 分割）

### 1. 协议消融与级联收益：L1 + `keyframe_bbox` 零 API 超越云端商业 Judge

![Phase 3 Local Protocol Ablation](outputs/figures/fig3_protocol_ablation_dev.png)

严格配对同一批 **`dev-60`** 真实轨迹（4 大基准 × 15 条，RTX 5060 Ti 16GB 上运行本地 Basalt `Qwen4-35B-A3B-NVFP4`）：

| 评估方案 | API 成本 (`/100`) | 本地 GPU 耗时 (`n=60`) | Success F1 | Accuracy | False-Pass (失败误放行) | Looping F1 |
|---|---:|---:|---:|---:|---:|---:|
| Standalone `Qwen4-35B` (`text_only`) | `$0.000` | `96.1s` (60 calls) | `0.593` | `81.7%` | `8.9%` | — |
| `L1 → Qwen4` (`text_only`) | `$0.000` | **`47.1s`** (32 calls, **-51%**) | `0.640` | `85.0%` | `4.4%` | `0.852` |
| `L1 → Qwen4` (`last_k_screens`, `n=58`) | `$0.000` | `62.9s` (32 calls) | `0.750` | `89.7%` | **`2.3%`** | `0.885` |
| **`L1 → Qwen4` (`keyframe_bbox`)** | **`$0.000`** | **`57.2s`** (32 calls) | **`0.800`** | **`90.0%`** | **`6.7%`** | **`0.885`** |
| `functional` (环境规则, 参考上限) | `$0.000` | — | `0.897` | `95.0%` | `2.2%` | — |
| `gpt-4o-mini-noscreen` (云端) | `$0.146` | — | `0.650` | `76.7%` | **`26.7%`** | `0.487` |
| `gpt-4o-noscreen` (云端) | `$2.513` | — | `0.667` | `81.7%` | `15.6%` | `0.923` |
| `claude-3.7-sonnet-noscreen` (云端) | `$3.730` | — | `0.743` | `85.0%` | `15.6%` | `0.902` |

> **关键发现**：
> 1. **L1 0-token 级联**：纯 Python 规则在 `dev-60` 上以 **`100.0%` 精确率（28/28 零误杀）提前拦掉 `46.7%` 显然废轨迹**，把本地大模型推理耗时直接砍半（`96.1s → 47.1s`）。
> 2. **协议设计胜过堆云端参数**：仅改用「L1 预检摘要 + 3 张高价值关键帧红框叠加」(`keyframe_bbox`)，同一颗 `Qwen4-35B-A3B` 的 Success F1 从 `0.593 →` **`0.800`（+20.7 pts）**，在配对 `dev-60` 上领先 `gpt-4o-mini`（`0.650`）、`gpt-4o`（`0.667`）和 `claude-3.7-sonnet`（`0.743`），误放行率压低 **2.3–4×**，且 API 成本为 `$0`。
> 3. *注：`dev` 全量（`n=194–195`）云端基线指标见 [`outputs/phase1_dataset_audit.json`](outputs/phase1_dataset_audit.json) 与 [`fig2_l1_vs_cloud_dev.png`](outputs/figures/fig2_l1_vs_cloud_dev.png)（`functional` 0.731 / `gpt-4o-mini` 0.727 / `gpt-4o` 0.803 / `claude-3.7` 0.813）。*

### 2. 四类合成“伪成功”盲点压测（暴露真实失败边界）

![Phase 3 Blind-Spot Stress Test](outputs/figures/fig4_blindspot_stress_dev.png)

在 `dev-60` 全部 **15 条人工验证真成功轨迹**上构造 4 类可控扰动（共 60 条扰动样本）：

| 协议 | Clean Specificity ↑ | `rollback_last_frame` | `truncated_submit` | `injected_side_effect` (Flag Recall) | `goal_mismatch` | Mean Defect Recall (H3 `>=70%`) |
|---|---:|---:|---:|---:|---:|---:|
| `Qwen4-35B` (`text_only`) | `53.3%` (偏保守误杀) | `60.0%` | **`100.0%`** (14/14) | **`100.0%`** (`100%`) | **`100.0%`** | **`90.0%`** (PASS) |
| **`Qwen4-35B` (`keyframe_bbox`)** | **`80.0%`** (**+26.7 pp**) | **`33.3%` (盲区!)** | `86.7%` (13/15) | **`100.0%`** (`100%`) | **`100.0%`** | **`80.0%`** (PASS) |

> **坦诚的失败边界**：`keyframe_bbox` 将正常成功轨迹的误杀大幅压低（Specificity `53.3% → 80.0%`），并对目标错配、破坏性副作用和提前截断具备极强检出率；但对 **`rollback_last_frame`（动作声称完成但末帧回滚到初始页）检出率仅 `33.3%`**——单次 VLM 容易被动作历史文本带节奏，后续需叠加独立的「初/末帧视觉与 DOM 状态跃迁校验器」补位。

### 3. L3 三路风险分流 ROI 与下游 Best-of-K 选优闭环

![Phase 3 L3 Triage and Best-of-K](outputs/figures/fig5_triage_and_best_of_k_dev.png)

- **Selective Automation 风险分流（`dev-60`）**：在 **`35%` 人工复核预算**下（21/60 优先送审副作用、跨协议分歧与低置信度样本）：
  - **`Auto False-Pass Rate = 0.0%`**（PREREG H4 `<= 8%`：**PASS**）
  - **Effective System F1 = `96.6%`** · **Accuracy = `98.3%`** · **Side-Effect Catch Rate = `100.0%`**
- **下游 Best-of-K 轨迹选优（`dev-60` 中 `n=17` 个多模型任务）**：
  - Mean Single-Agent：`29.9%`
  - `L1 Only ($0)`：`33.3%` (**`+3.4 pp`**, 追回 `20.0%` Oracle 差距)
  - **`L1 + Qwen4-35B (keyframe_bbox, $0)`**：**`35.3%`（`+5.4 pp`，H4 `>= +5.0 pp`：PASS，追回 `31.4%` 差距，追平 `$2.47/100` 的 GPT-4o）**
  - `claude-3.7-sonnet ($3.73/100)`：`38.2%` (`+8.3 pp`) · Oracle Pass@K 上限：`47.1%` (`+17.2 pp`)
  - *（完整 `dev-196` 51 任务云端参考表见 [`outputs/phase3_triage_rerank_dev.json`](outputs/phase3_triage_rerank_dev.json)：均值 `31.9%` → `gpt-4o` `39.2%` / `claude-3.7` `41.0%` / `functional` `41.3%` / Oracle `49.0%`。）*

### 4. Phase 1 全量盘点与人类一致率上限（`n = 1,302`）

![AgentRewardBench Audit](outputs/figures/fig1_dataset_overview.png)

- 整体**失败率 `72.7%`**、**死循环率 `51.9%`**、**隐性副作用率 `6.5%`**、平均最优度 `2.19 / 4`。
- **106 对双人复标 Cohen's κ 上限**：Success **`0.755`**（一致率 `88.6%`）· Looping **`0.770`**（`89.6%`）· Side-Effect **`0.647`**（`96.2%`）· Optimality 加权 κ **`0.837`**（`61.0%`）。

### 5. L1 零 Token 确定性体检（Phase 2，`dev-60` vs. 全量 `dev-195`）

![Phase 2 L1 vs Cloud Judges](outputs/figures/fig2_l1_vs_cloud_dev.png)

- **死循环检测 F1 = `0.902`（Recall `0.958`）**：领先 `gpt-4o-mini`（`0.553`）**+35 pts**，追平 `gpt-4o` / `claude-3.7-sonnet`（`0.896`）。
- **0-Token `auto_reject`**：Precision **`100.0%`**（28/28 零误杀），覆盖率 **`46.7%`**。

---

## 系统架构

```mermaid
flowchart LR
  IN["Agent 执行轨迹<br/>(action / url / axtree / bbox / 截图)"] --> L1["L1 确定性体检引擎<br/>(0 Token · 7 类规则)"]
  L1 -->|"高置信失败 (46.7%)"| REJ["Auto-Reject (0 成本)"]
  L1 -->|"副作用哨兵"| HR["人工复核队列"]
  L1 -->|"提取关键帧 + 目标红框"| L2["L2 本地 Qwen4-35B-A3B<br/>(Basalt :18080 / Ollama :11434<br/>+ SQLite 续跑缓存)"]
  L2 --> L3["L3 三路风险分流 & Best-of-K<br/>(Auto-Pass / Reject / Review)"]
  L3 --> HR
  HR --> WB["零依赖交互复盘审核台<br/>(时间轴 + 红框 + 1/2/3/4 快捷键)"]
```

---

## 本机快速复现（PowerShell）

```powershell
# 1. 环境与测试（18 passed）
python -m venv .venv --system-site-packages
.\.venv\Scripts\python.exe -m pip install pytest
.\.venv\Scripts\python.exe -m pytest --basetemp .pytest_tmp -v

# 2. 下载公开 dev 数据（gzip + 自动裁剪冗余字段 + 非拒绝样本关键帧截图）
.\.venv\Scripts\python.exe -u scripts\fetch_arb_data.py --split dev --per-benchmark 15 --screenshots-for-non-rejected --max-workers 12

# 3. Phase 1 盘点 & Phase 2 L1 评估
.\.venv\Scripts\python.exe scripts\run_phase1_audit.py
.\.venv\Scripts\python.exe scripts\run_l1_eval.py --split dev

# 4. 启动本地 Basalt Qwen4-35B-A3B（端口 18080）并运行 Phase 3 全套实验
# （注：8080 可能被本机 Steam 占用，默认使用 basalt_config_18080.json）
cd D:\GPU-Workspace\Tools\basalt; .\start_basalt.ps1 -Config D:\GPU-Workspace\Tools\basalt\basalt_config_18080.json
cd D:\agent-trace-qa
.\.venv\Scripts\python.exe -u scripts\run_phase3_ablation.py --base-url http://127.0.0.1:18080/v1 --model qwen4-35b-a3b
.\.venv\Scripts\python.exe -u scripts\run_blindspot_stress.py --base-url http://127.0.0.1:18080/v1 --model qwen4-35b-a3b
.\.venv\Scripts\python.exe -u scripts\run_triage_and_rerank.py

# 5. 构建并打开交互式审核台（含 local-qwen4-35b 对比列与 28/30 真实截图）
.\.venv\Scripts\python.exe scripts\build_workbench.py --build-demo --build-local --local-limit 30
.\.venv\Scripts\python.exe scripts\serve_workbench.py --target local
```

> 也可随时切换 `--provider ollama --model qwen3:4b-instruct-2507-q4_K_M`（已实测 3/3 冒烟通过，缓存命中 `3/3`）。

---

## 文档与合规边界

- [`docs/PRD.md`](docs/PRD.md)：产品需求与三层架构设计
- [`docs/PREREG_V1.md`](docs/PREREG_V1.md)：H1–H4 预注册零泄漏验收协议
- [`THIRD_PARTY.md`](THIRD_PARTY.md)：第三方数据归属与非再分发说明
- **严格不入库**：`data/raw/`、`runs/`、`runs/workbench_local/`、`*.sqlite*` 均已加入 `.gitignore`；`web/` 仅含 4 条原创合成演示轨迹。

## 下一步（Phase 4 终局锁定）

- [ ] 针对 `rollback_last_frame`（33.3%）盲区补齐轻量「初/末帧像素 & DOM 跃迁校验器」
- [ ] 冻结所有规则、Prompt 与分流阈值后，在留出 **`test` 集（300 任务）** 上**一次性验收** H1–H4 并输出最终报告
- [ ] 将 `web/` 合成演示页接入 GitHub Pages 与个人作品集主页 [`xian96xx.github.io`](https://xian96xx.github.io)
