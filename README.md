# AgentTrace-QA

**面向 GUI / Web Agent 的全本地分层轨迹质检、Judge 盲点审计与人机风险分流平台**

基于公开数据集 [`McGill-NLP/agent-reward-bench`](https://huggingface.co/datasets/McGill-NLP/agent-reward-bench)（1,302 条真实多模型执行轨迹 / 1,408 条专家标注 / 106 条双人复标），在单张消费级显卡（RTX 5060 Ti 16GB）上实现 **L1 零 Token 确定性规则 + L2 本地多模态 `Qwen4-35B-A3B`（Basalt）+ L3 三路风险分流与 Best-of-K 选优**，全程**零云端 API、先写预注册冻结再测留出集、如实报告 `PASS` 与 `FAIL`**。

---

## 一、终局验收：留出 `test` 集预注册结果（`v0.4-pre-test-freeze`）

代码、Prompt 与分流阈值在拉取任何 `test` 数据前已提交冻结（tag: `v0.4-pre-test-freeze` / commit `78b9742`），详见 [`docs/PREREG_V2_TEST.md`](docs/PREREG_V2_TEST.md)。在 **28 个完全未见的多模型 `test` 任务 / 102 条轨迹**上**一次性验收**结果如下：

![Phase 4 Frozen Held-Out Test Summary](outputs/figures/fig6_heldout_test_summary.png)

| 假设 ID | 核心检验 | 预注册 PASS 门槛 | 留出 `test` 实测（含 95% Bootstrap CI） | 判定 |
|---|---|---|---|---|
| **H1** | L1 零 Token 死循环检测 | `F1 >= 0.65` 且 `Recall >= 0.60` | **F1 = `0.786`** · **Recall = `0.830`**（`n=102`） | **PASS** |
| **H2** | L1 零 Token `auto_reject` | `Precision >= 0.90` 且 `Coverage >= 0.25` | Precision = **`0.845`** (`60/71`) · Coverage = **`69.6%`** | **FAIL** |
| **H3** | `L1 → Qwen4-35B (keyframe_bbox)` vs. `gpt-4o-mini` + 未见盲点召回 | `F1 >= mini - 0.05` 且 `BlindSpot >= 0.70` | **F1 = `0.273`** `[0.00, 0.50]` vs. mini `0.600` (`Δ = -0.327`) · **Blind-Spot = `91.7%`** | **FAIL** *(F1 失败 / 盲点通过)* |
| **H4** | L3 选择性分流 & Best-of-K 选优收益 | `FPR@35% <= 0.08` 且 `Lift >= +5.0 pp` | **Auto FPR = `0.0%`**（@ `30.4%` 复核率, 副作用捕获 `100%`）· **Best-of-K Lift = `+11.9 pp`** | **PASS** |

### 坦诚的 `H2` / `H3` 失败根因复盘（事后只读诊断，不改冻结判定）

`dev-60` 上 `auto_reject` 取得了 `100%` 精确率（28/28），但在未见 `test` 集上 **17 条真成功轨迹中有 11 条在进入 `Qwen4-35B` 前被 L1 硬拒杀掉**，直接压低了 H2 Precision（`84.5%`）与 H3 级联 F1（`0.273`）。根因集中于 3 类 **`dev` 未暴露的真实长尾模式**：

1. **已完成后的尾帧噪声报错/空操作（7/11）**：`workarena.order-apple-watch`（4/4 模型）与 `webarena.468`（3/3 模型）在真正完成任务后于最后一步触发了无害的 `trailing_error` / `trailing_noop_run`，被 `empty_or_aborted_end` 硬拒误杀。
2. **`infeasible-*` 任务合法触达 31 步（2/11）**：`max_step_timeout` 硬拒误杀了两例人工判成功的不可行任务。
3. **中途探索循环后成功跳出（2/11）**：`visualwebarena.resized.52` 与 `296` 在第 8–15 步震荡后恢复完成。

> **核心工程结论**：`auto_reject` 规则**不应作为硬删除阀门**，更安全的生产架构是将其降级为 **「高风险提示信号」喂给 L2 多模态 Judge 复核**，保留 L1 在死循环检测（H1 `0.786`）、副作用哨兵（`100%` 捕获）和 Best-of-K 排位上的全部收益（**`28.0%`, `+11.9 pp`, 追回 `60.6%` Oracle 差距，超越 `functional` `23.5%`、`gpt-4o-mini` `25.0%` 与 `claude-3.7-sonnet` `26.2%`！**）。

### 未见 `test` 集 4 类盲点压测 & `dev` 回滚检测修复前后对比

- **`state_rollback_to_initial` 修复（DOM 哈希 + Pillow 64 位感知 `dHash <= 2` 警示规则）**：
  - 在 `dev` 验证上（[`outputs/phase4_rollback_fix_dev.json`](outputs/phase4_rollback_fix_dev.json)）：`rollback_last_frame` 检出率 **`33.3% (5/15) → 53.3% (8/15)`（`+20.0 pp`）**，平均盲点召回 **`80.0% → 85.0%`**，正常成功轨迹 Specificity **保持 `80.0%`**，`dev-60` Success F1 **保持 `0.800`**（零回归）。
  - 在 **15 条未见 `test` 真成功轨迹**上（`keyframe_bbox`）：**平均盲点召回率 `91.7%`** — `rollback_last_frame` **`80.0%` (12/15)**、`truncated_submit` **`93.3%` (14/15)**、`injected_side_effect` **`100.0%` (15/15)**、`goal_mismatch` **`93.3%` (14/15)**（Clean Specificity `60.0%`）。

---

## 二、Phase 1 – Phase 3 完整证据链（`dev` 分割）

### 1. 全量数据盘点与人类一致率上限（`n = 1,302` 条唯一轨迹）

![AgentRewardBench Audit](outputs/figures/fig1_dataset_overview.png)

- **真实缺陷率**：失败 **`72.7%`** · 死循环 **`51.9%`** · 隐性副作用 **`6.5%`** · 平均最优度 `2.19 / 4`。
- **106 对双人复标 Cohen's κ 上限**：Success **`0.755`**（一致率 `88.6%`）· Looping **`0.770`**（`89.6%`）· Side-Effect **`0.647`**（`96.2%`）· Optimality 加权 κ **`0.837`**（`61.0%`）。

### 2. L1 零 Token 规则与 `Qwen4-35B-A3B` 协议消融（`dev-60`）

![Phase 2 L1 vs Cloud Judges](outputs/figures/fig2_l1_vs_cloud_dev.png)
![Phase 3 Local Protocol Ablation](outputs/figures/fig3_protocol_ablation_dev.png)

| `dev-60` 配对方案 | API 成本 (`/100`) | 本地 GPU 耗时 | Success F1 | Accuracy | False-Pass |
|---|---:|---:|---:|---:|---:|
| Standalone `Qwen4-35B` (`text_only`) | `$0.000` | `96.1s` (60 calls) | `0.593` | `81.7%` | `8.9%` |
| `L1 → Qwen4` (`text_only`) | `$0.000` | **`47.1s`** (-51%) | `0.640` | `85.0%` | `4.4%` |
| `L1 → Qwen4` (`last_k_screens`, `n=58`) | `$0.000` | `62.9s` | `0.750` | `89.7%` | **`2.3%`** |
| **`L1 → Qwen4` (`keyframe_bbox`)** | **`$0.000`** | **`58.0s`** | **`0.800`** | **`90.0%`** | **`6.7%`** |
| `gpt-4o-mini-noscreen` / `gpt-4o-noscreen` / `claude-3.7-sonnet-noscreen` | `$0.15 / $2.51 / $3.73` | — | `0.650 / 0.667 / 0.743` | `76.7% / 81.7% / 85.0%` | `26.7% / 15.6% / 15.6%` |

### 3. `dev` 盲点压测（含回滚修复后）与 L3 分流 / Best-of-K

![Phase 3 Blind-Spot Stress Test](outputs/figures/fig4_blindspot_stress_dev.png)
![Phase 3 L3 Triage and Best-of-K](outputs/figures/fig5_triage_and_best_of_k_dev.png)

---

## 三、系统架构

```mermaid
flowchart LR
  IN["Agent 执行轨迹<br/>(action / url / axtree / bbox / 截图)"] --> L1["L1 确定性体检引擎<br/>(0 Token · 8 类规则<br/>含 DOM+dHash 回滚预警)"]
  L1 -->|"高置信失败 (dev 46.7% / test 69.6%)"| REJ["Auto-Reject<br/>(注: test 暴露误拒风险)"]
  L1 -->|"副作用 / 回滚预警"| HR["人工复核队列"]
  L1 -->|"关键帧 + 目标红框 + 预警"| L2["L2 本地 Qwen4-35B-A3B<br/>(Basalt :18080 / Ollama :11434<br/>+ SQLite 续跑缓存)"]
  L2 --> L3["L3 三路风险分流 & Best-of-K<br/>(Auto-Pass / Reject / Review)"]
  L3 --> HR
  HR --> WB["零依赖交互复盘审核台<br/>(时间轴 + 红框 + 1/2/3/4 快捷键)"]
```

---

## 四、本机复现与使用（PowerShell）

```powershell
# 1. 环境与单元测试（19 passed，零警告）
python -m venv .venv --system-site-packages
.\.venv\Scripts\python.exe -m pip install pytest
.\.venv\Scripts\python.exe -m pytest --basetemp .pytest_tmp -v

# 2. 启动本地 Basalt Qwen4-35B-A3B（端口 18080，避开 8080 Steam）
cd D:\GPU-Workspace\Tools\basalt
.\start_basalt.ps1 -Config D:\GPU-Workspace\Tools\basalt\basalt_config_18080.json

# 3. 复现留出 test 集 28 任务评估（102 轨迹 + 420 云端基线 + 219 关键帧截图）
cd D:\agent-trace-qa
.\.venv\Scripts\python.exe -u scripts\fetch_arb_data.py --split test --allow-test --tasks-per-benchmark 7 --seed 20261225 --screenshots-for-non-rejected --max-workers 12
.\.venv\Scripts\python.exe -u scripts\run_phase4_heldout_test.py --allow-test --base-url http://127.0.0.1:18080/v1 --model qwen4-35b-a3b

# 4. 打开零依赖交互复盘审核台（合成演示版 web/ 或 本地真实 dev 复核台）
.\.venv\Scripts\python.exe scripts\serve_workbench.py --target local
.\.venv\Scripts\python.exe scripts\serve_workbench.py --target demo
```

---

## 文档与合规边界

- [`docs/PRD.md`](docs/PRD.md) · [`docs/PREREG_V1.md`](docs/PREREG_V1.md) · [`docs/PREREG_V2_TEST.md`](docs/PREREG_V2_TEST.md) · [`THIRD_PARTY.md`](THIRD_PARTY.md)
- **严格不入库**：`data/raw/`、`runs/`、`runs/workbench_local/`、`*.sqlite*` 均被 `.gitignore` 忽略；`web/` 仅含 4 条原创合成演示轨迹。
- **关键结果 JSON**：[`phase1_dataset_audit.json`](outputs/phase1_dataset_audit.json) · [`phase1_human_irr.json`](outputs/phase1_human_irr.json) · [`l1_eval_dev.json`](outputs/l1_eval_dev.json) · [`phase3_ablation_dev.json`](outputs/phase3_ablation_dev.json) · [`phase3_blindspot_dev.json`](outputs/phase3_blindspot_dev.json) · [`phase4_rollback_fix_dev.json`](outputs/phase4_rollback_fix_dev.json) · [`phase4_heldout_test_report.json`](outputs/phase4_heldout_test_report.json)
