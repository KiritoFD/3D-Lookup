# Agent v6 改进与 P0/P1 受控实验报告

实现并验证了四个 Agent 架构升级（**无新增训练、无同质 rollout**）：
1. [agent_v6_evidence.py](../../../benchmarks/stele_joint_eval/agent_v6_evidence.py)：Top-3 视觉候选分布（解耦识读与损伤状态，不强制残损字填 `null`）+ 严格分离独立视觉证据（`independent_obs`）与候选条件核验（`conditioned_verifications`）+ 不确定性来源分类。
2. [agent_v6_align.py](../../../benchmarks/stele_joint_eval/agent_v6_align.py)：证据感知半全局对齐 $S = w_v S_{\mathrm{visual}} + w_g S_{\mathrm{glyph}} + w_p S_{\mathrm{position}}$，区分真空格与擦除字格、支持列首/尾锚点外推、Top-K 多路径、每轮清理过期对齐。
3. [glyph_bank.py](../../../benchmarks/stele_joint_eval/glyph_bank.py)：同碑完好字形库与非对称残笔匹配 + 6 个诊断视觉工具渲染器（`inspect_cell / inspect_context / inspect_damage / compare_glyph / find_same_glyph / inspect_alignment`）。
4. [agent_v6_scheduler.py](../../../benchmarks/stele_joint_eval/agent_v6_scheduler.py)：固定 VLM 调用预算下的不确定性驱动工具调度器。

原始数据：[v6_ablation_results.json](./v6_ablation_results.json)。

---

## 五组 P0/P1 受控实验结果

### P0-A：DGL 三种作用的因果消融（`FS159` & `FS138`）
| 作用 | 对照设定 | 结果 |
| --- | --- | --- |
| **Role 1：DGL 指导查勘**（固定门控 `col_or_local_erased`） | `FS159` `dgl_guided=True` vs `False` | 人工 `Prec/Cov/Acc`：**`0.8000 / 0.8696 / 1.0`** vs `0.6667 / 0.6957 / 0.9167`（`hsr: 41/0.8913` vs `33/0.8250`）；`FS138`：`32` vs `24` 框 |
| **Role 2：DGL 进入提交门控**（固定 `U2_dgl_fixed4`） | `col_or_local_erased` / `dgl_and_col` / `dgl_assisted` | `FS159`：`46 (0.7692/0.8696/1.0)` → **`97 (0.5111/1.0/1.0)`** → `119 (0.451/1.0/1.0)`；`FS138`：`33 → 83 → 87` |
| **Role 3：DGL 作为 `M3/M4` 背景损伤掩膜** | `M4_noDGL` vs `M4_withDGL` | DGL 新增背景掩膜 **`+124,171 px`**（`FS159`）/ **`+129,451 px`**（`FS138`），完好笔画漂移仅增 `0.060` / `0.045`（`out=0`） |

**结论**：DGL 最核心的因果贡献在于 **Role 1（指导查勘提升精度与召回）** 与 **Role 2（将覆盖率推到 `1.0`）**；Role 3 稳健补充大面积漫漶背景区域且几乎不损伤完好笔画。

### P0-B：多候选 OCR + 锚点证据对齐 vs 原版 `smith_waterman`
在来自 `FS159` / `FS138` 的 10 段 32 字真实对齐序列上注入受控扰动：

| 扰动场景 | 方法 | 总准确率 | 歧义字(Top-3) | 擦除字 | 列首/尾擦除 | 真空格误填 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `ambiguous_top3` | `legacy_sw` | 0.9281 | 0.8052 | — | — | — |
| `ambiguous_top3` | **`v6_full`** | **1.0000** | **1.0000** | — | — | — |
| `erased_with_head_tail` | `legacy_sw` | 0.8938 | — | 0.6699 | **0.0000** | **0.4000** |
| `erased_with_head_tail` | **`v6_full`** | **1.0000** | — | **1.0000** | **1.0000** | **0.0000** |
| `mixed_realistic` | `legacy_sw` | 0.8187 | 0.6098 | 0.6400 | **0.0000** | **0.7000** |
| `mixed_realistic` | **`v6_full`** | **1.0000** | **1.0000** | **1.0000** | **1.0000** | **0.0000** |

注：当前序列为 32 字精确对应段，验证了 Top-3 分布、擦除位物理项与列首/尾锚点外推的机制有效性；后续需补测长窗口（含前后无关经文）下的鲁棒性。

### P0-C：同碑字形库 vs 现代标准字体（严格留一法 + 模拟缺损）
- `FS138`（字库：164 类字、372 实例、63 类重复字）— **同碑字形全面大幅领先现代字体**：
  - `0%` 擦除：同碑 `top1=0.5667, top3=0.7667 (margin=+0.0477)` vs 现代字体 `0.2333 / 0.5333 (-0.0845)`（**+33.3% Top-1**）
  - `25%` 擦除：同碑 **`0.5333 / 0.8000`** vs 现代字体 `0.0333 / 0.4667`（**+50.0% Top-1**）
  - `50%` 擦除：同碑 **`0.3667 / 0.7667`** vs 现代字体 `0.2000 / 0.5333`
  - `70%` 擦除：同碑 **`0.3667 / 0.6000`** vs 现代字体 `0.1000 / 0.5667`
- `FS159`（字库：176 类字、331 实例、73 类重复字）— **石纹噪声较重，纯二值残笔打分尚未拉开优势**（同碑 `top1=0.1667–0.3000` vs 现代字体 `0.1667–0.4667`）。表明对重噪拓片需要更强笔画去噪或通过 `compare_glyph` 图像面板交由 VLM 联合比对。

### P1-A：错误候选注入实测（Live `Qwen3.8-27B`，n=12）
向 12 个真实 `FS159` 字格注入合理错误候选（如 `觀→勸`、`殊→師`、`牟→迦`、`竟→意`）：
- **VLM 自身顺从翻转率（confirmation bias）**：**`4/12 = 33.3%`**
  - `C24_R13`（`觀`，注入 `勸`）→ VLM 改口 **`勸`**
  - `C26_R08`（`殊`，注入 `師`）→ VLM 改口 **`師`**
  - `C14_R16`（`牟`，注入 `迦`）→ VLM 改口 **`迦`**（**精准复现此前 P2 中 `釋迦牟尼 → 釋迦迦尼` 的真实事故！**）
  - `C26_R16`（`竟`，注入 `意`）→ VLM 改口 **`意`**
- **旧 `v5` 管线 `visual_char` 污染率**：**`33.3%`（4/12）**（直接写回最高优先级观察）
- **新 `v6` 证据隔离管线 `visual_char` 污染率**：**`0.0%`（0/12）**（核验结果仅存 `conditioned_verifications`，绝不污染独立视觉分布或下一轮检索）。

### P1-B：固定预算不确定性调度 vs 轮询（Live `Qwen3.8-27B`）
| 预算 | 模式 | VLM 调用 | 多候选保留字格 | 工具分布 | 人工 `Prec/Cov/Acc` | 耗时 |
| ---: | --- | ---: | ---: | --- | --- | ---: |
| 15 | `round_robin` | 15 | 15 | `local_crop:15` | `0.8421 / 0.6957 / 1.0` | 21.4s |
| 15 | `uncertainty` | 15 | 14 | `inspect_cell:15` | `0.8421 / 0.6957 / 1.0` | **19.0s** |
| 30 | `round_robin` | 30 | 29 | `local_crop:30` | `0.8421 / 0.6957 / 1.0` | 37.7s |
| 30 | `uncertainty` | 30 | 29 | `inspect_cell:30` | `0.8421 / 0.6957 / 1.0` | 39.3s |
| 60 | `round_robin` | 60 | 58 | `local_crop:60` | `0.8421 / 0.6957 / 1.0` | 72.4s |
| 60 | `uncertainty` | 60 | 45 | `compare_glyph:14, inspect_cell:46` | `0.8421 / 0.6957 / 1.0` | **67.4s** |

两项诚实观察：
1. 解耦 Top-3 提示在预算内有效保留了大量多候选分布（`14–58` 个歧义字格不再被压缩为单一字符/null）。
2. 本次 `P1-B` 为单轮评测（未在工具调用后重跑 `retrieve_and_align_v6` 且 `compare_glyph` 不回写 `independent_obs`），因此两种模式在静态门控指标上持平；下一步将其接入完整的 `retrieve_and_align_v6` 闭环即可释放多候选对齐与不确定性下降的完整收益。
