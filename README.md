# AgentTrace-QA

**面向 GUI / Web Agent 的全本地分层轨迹质检、盲点审计与 Best-of-K 选优平台**

基于公开数据集 [`McGill-NLP/agent-reward-bench`](https://huggingface.co/datasets/McGill-NLP/agent-reward-bench)（1,302 条真实多模型执行轨迹 / 1,408 条专家标注 / 106 条双人复标），在单张消费级显卡（RTX 5060 Ti 16GB）上实现 **L1 零 Token 确定性体检 + L2 本地 `Qwen4-35B-A3B`（Basalt）+ L3 三路风险分流与 Best-of-K 选优**，全程**零云端 API、严格预注册冻结、两轮独立留出集迭代验证**。

### [在线体验轨迹复盘与人工审核台（合成演示版）→](https://xian96xx.github.io/agent-trace-qa/)

---

## 一、核心价值：`v0.4 → v0.5` 工程迭代大反转（两轮零重叠留出集实测）

`v0.4` 在首个留出集 `test_v1` 上暴露出真实工程问题（`H2`、`H3` **FAIL**）。通过根因复盘完成 `v0.5` 升级并重新冻结（tag: `v0.5-pre-fresh-test-freeze` / `a7de275`）后，在 **28 个完全不重叠的全新任务 `test_v2_fresh`（`n = 100` 条轨迹，`0%` 重叠）** 上一次性验收结果如下：

![v0.5 Fresh Disjoint Held-Out Test Summary](outputs/figures/fig7_v05_fresh_test_summary.png)

### 预注册 `H1–H4` 跨版本演进（阈值全程未动）

| 假设 ID | 验收门槛 | `v0.4` (`test_v1`, `n=102`) | **`v0.5` (`test_v2_fresh`, `n=100`, 0% 重叠)** |
|---|---|---|---|
| **H1** L1 零 Token 死循环检测 | `F1 >= 0.65` & `Recall >= 0.60` | `0.786` (`0.830`) · **PASS** | **`0.893` (`0.962`) · PASS** |
| **H2** L1 零 Token Auto-Reject | `Prec >= 0.90` & `Cov >= 0.25` | `84.5%` (`69.6%`) · **FAIL** | **`95.2%` (`42.0%`) · PASS** |
| **H3** `L1+Qwen4 (keyframe_bbox)` vs. `gpt-4o-mini` + 盲点召回 | `F1 >= mini-0.05` & `BS >= 0.70` | `0.273` / `BS 91.7%` · **FAIL** | `0.600` vs `0.737` / **`BS 90.0%` · FAIL** *(注下)* |
| **H4** L3 风险分流 & Best-of-K 选优收益 | `FPR@35% <= 0.08` & `Lift >= +5.0pp` | `0.0%` / `+11.9pp` · **PASS** | **`1.8%` / `+13.3pp` · PASS** |

> **关键反直觉发现（比假全绿更有价值）**：在 `v0.5` 中加入 **DOM 内联语义目标 grounding（`[target: button 'Submit']`）+ 首尾保留 DOM + 终端观察步识别** 后，**`L1 + Qwen4-35B (text_only)` 在全新 `test_v2_fresh` 上全面反超 `keyframe_bbox`**：
> - **Success F1 = `0.732`**（`keyframe_bbox` 为 `0.600`，**+13.2 pts**），追平 `gpt-4o-mini`（`0.737`），超越 `claude-3.7-sonnet`（`0.690`）与 `functional`（`0.571`）；
> - **Accuracy = `89.0%`（全场第一！）**，高于 `gpt-4o`（`87.0%`）、`gpt-4o-mini`（`85.0%`）和 `claude-3.7`（`82.0%`）；
> - **False-Pass Rate = `2.6%`**（比 `gpt-4o-mini` `15.8%` 低 **6×**，比 `gpt-4o` `11.8%` 低 **4.5×**，比 `claude-3.7` `18.4%` 低 **7×**）；
> - **本地 GPU 总耗时 `110.5s` / 100 轨迹（`$0.00` API 成本）**。
> - **原因**：在 `8192` 上下文预算下，3 张低分辨率截图挤占了关键 DOM 文本 token 并导致过度拒判；**精准的语义 DOM grounding 反而比盲目塞缩略图更准、更快、更稳**。

### 下游业务闭环：Best-of-K 选优 & 35% 人工复核 ROI（`test_v2_fresh`）

| 评估器（`test_v2_fresh`, `n=27` 多模型任务） | API 成本 (`/100`) | Accuracy (`n=100`) | False-Pass ↓ | Best-of-K 成功率 | Lift (`+pp`) | Oracle 追回率 |
|---|---:|---:|---:|---:|---:|---:|
| Mean Single-Agent（基线） | — | — | — | `23.8%` | — | `0.0%` |
| `L1 Only`（零模型） | **`$0.000`** | — | — | `35.2%` | `+11.4 pp` | `67.3%` |
| **`L1 + Qwen4-35B (text_only)`** | **`$0.000`** | **`89.0%`** | **`2.6%`** | **`40.7%`** | **`+17.0 pp`** | **`100.0%`** |
| `L1 + Qwen4-35B (keyframe_bbox)` | `$0.000` | `84.0%` | `5.3%` | `37.0%` | `+13.3 pp` | `78.2%` |
| `functional` (环境规则) | `$0.000` | `85.0%` | `1.3%` | `27.8%` | `+4.0 pp` | `23.6%` |
| `gpt-4o-mini-noscreen` | `$0.118` | `85.0%` | `15.8%` | `40.7%` | `+17.0 pp` | `100.0%` |
| `gpt-4o-noscreen` | `$2.013` | `87.0%` | `11.8%` | `37.0%` | `+13.3 pp` | `78.2%` |
| `claude-3.7-sonnet-noscreen` | `$3.960` | `82.0%` | `18.4%` | `39.5%` | `+15.7 pp` | `92.7%` |
| Oracle Pass@K 上限 | — | — | — | `40.7%` | `+17.0 pp` | `100.0%` |

- **35% 人工复核预算下的 L3 选择性分流（`test_v2_fresh`）**：`Auto False-Pass Rate = 1.8%` · **Effective F1 = `86.4%`** · **Effective Accuracy = `94.0%`** · **Side-Effect Catch Rate = `100.0%`**。
- **未见 `test_v2_fresh` 4 类伪成功盲点压测（`n=15` 真成功）**：平均召回率 **`90.0%`** — `rollback_last_frame` **`80.0%`** · `truncated_submit` **`93.3%`** · `injected_side_effect` **`100.0%`** · `goal_mismatch` **`86.7%`**（Clean Specificity `60.0%`）。

---

## 二、`v0.4 → v0.5` 具体改了什么（真问题 → 真修复）

1. **修复 L1 BrowserGym 终端观察步 Bug**：`steps[-1]` 的 `action` 恒为 `None`，导致 `v0.4` 误判“无最终回答”并把已完成任务的尾帧 `TimeoutError`/`noop`（Precision 仅 68%）硬拒杀掉（误杀 `11/17`）。`v0.5` 改用尾卡死高精规则（`tail_action_loop` / `timeout+tail_loop` / `tail_state_stall` / `>=4` 连续报错），使 `test_v1` 误杀从 `11/17` 骤降至 `1/17`，并在全新 `test_v2_fresh` 上稳住 **`95.2%` 精确率 + `42.0%` 零 Token 拦截率**。
2. **DOM 内联语义 Grounding + 平衡校准 Prompt（`PROMPT_VERSION = "v0.5"`）**：将 `click('a452')` 解析为 `click('a452') [target: button 'Submit']`，提取 `[AGENT FINAL MESSAGE]`，显式标注 `[FINAL POST-ACTION OBSERVATION]`，保留末尾 DOM 60% 头 + 40% 尾，使 `test_v1` 诊断集 `keyframe_bbox` F1 从 **`0.273 → 0.588`（+31.5 pts）**。
3. **DOM + 感知 `dHash` 双重回滚预警（`state_rollback_to_initial`）**：在 `dev` 将 `rollback_last_frame` 检出率从 `33.3% → 53.3%`（`+20.0 pp`，零回归），在 `test_v1` / `test_v2_fresh` 上均达 **`80.0%` (12/15)**。
4. **交付即用单轨迹质检 CLI [`scripts/audit_trace.py`](scripts/audit_trace.py)**：对任意轨迹 JSON 一键输出内联语义时间轴、L1 风险分、决策分流（`AUTO_REJECT` / `HUMAN_REVIEW` / `AUTO_PASS`）及可选 JSON 报告。

---

## 三、前期证据链（Phase 1 – Phase 4 档案）

- **Phase 1 全量盘点与人类 κ 上限**（`n=1,302` 失败 `72.7%` / 死循环 `51.9%` / 副作用 `6.5%`；106 对双标 Success κ=`0.755` / Looping κ=`0.770` / Side-Effect κ=`0.647` / Optimality w-κ=`0.837`）：[`fig1_dataset_overview.png`](outputs/figures/fig1_dataset_overview.png)
- **Phase 2 L1 vs 云端 `dev` 全量基线**：[`fig2_l1_vs_cloud_dev.png`](outputs/figures/fig2_l1_vs_cloud_dev.png)
- **Phase 3 `dev-60` 协议消融、盲点压测与 L3**：[`fig3_protocol_ablation_dev.png`](outputs/figures/fig3_protocol_ablation_dev.png) · [`fig4_blindspot_stress_dev.png`](outputs/figures/fig4_blindspot_stress_dev.png) · [`fig5_triage_and_best_of_k_dev.png`](outputs/figures/fig5_triage_and_best_of_k_dev.png)
- **Phase 4 `v0.4` 首次留出集 `test_v1`（如实保留）**：[`fig6_heldout_test_summary.png`](outputs/figures/fig6_heldout_test_summary.png) · [`phase4_heldout_test_report.json`](outputs/phase4_heldout_test_report.json)

---

## 四、快速上手（PowerShell）

```powershell
# 1. 单元测试（20 passed，零警告）
.\.venv\Scripts\python.exe -m pytest --basetemp .pytest_tmp -v

# 2. 单条轨迹即用质检 CLI（输出内联语义时间轴与分流决策）
.\.venv\Scripts\python.exe scripts\audit_trace.py --trace path\to\trajectory.json

# 3. 打开零依赖交互复盘审核台（合成演示版 web/ 或 本地真实 dev 复核台）
.\.venv\Scripts\python.exe scripts\serve_workbench.py --target local
.\.venv\Scripts\python.exe scripts\serve_workbench.py --target demo

# 4. 复现 v0.5 全新留出集 test_v2_fresh（需先启动 Basalt :18080）
.\.venv\Scripts\python.exe -u scripts\fetch_arb_data.py --split test --allow-test --tasks-per-benchmark 7 --seed 20261226 --exclude-seed 20261225 --screenshots-for-non-rejected --max-workers 12
.\.venv\Scripts\python.exe -u scripts\run_phase4_heldout_test.py --allow-test --cohort-seed 20261226 --exclude-seed 20261225 --base-url http://127.0.0.1:18080/v1 --model qwen4-35b-a3b --out outputs\phase5_fresh_test_v05_report.json --fig outputs\figures\fig7_v05_fresh_test_summary.png
```

## 文档与合规边界

- [`docs/PRD.md`](docs/PRD.md) · [`docs/PREREG_V1.md`](docs/PREREG_V1.md) · [`docs/PREREG_V2_TEST.md`](docs/PREREG_V2_TEST.md) · [`docs/PREREG_V3_FRESH_TEST.md`](docs/PREREG_V3_FRESH_TEST.md) · [`THIRD_PARTY.md`](THIRD_PARTY.md)
- **零第三方数据入库**：`data/raw/`、`runs/`、`runs/workbench_local/`、`*.sqlite*` 均被 `.gitignore` 忽略；`web/` 仅含 4 条原创合成演示轨迹。
