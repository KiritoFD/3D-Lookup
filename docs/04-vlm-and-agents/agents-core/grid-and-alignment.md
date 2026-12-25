# 网格定位、弹性吸附与序列对齐

## 1. 框是谁生成的？

**不是 DGL，也不是前端！**
- 字格框由纯 CV 模块 `locate_grid()`（`benchmarks/stele_joint_eval/agent_v5_core.py`）生成：对灰度图做亮前景投影并用 `_fit_axis()` 拟合均匀等距晶格。
- **GPU3 DGL** 只负责输出蓝框损伤热图掩膜 `dgl_mask.png`，不产出字框位置。

## 2. 刚性网格的真实失效案例：`FS159` 左边缘偏右 `20–27 px`

真实拓片存在轻微透视、纸面伸缩或边缘列距变宽。在 `FS159`（卷九，`1836×1033`）上，右侧与中段节距稳定在 `58.45 px`，但最左 4 列（`C26–C29`）实字中心整体左偏：

| 列 | 刚性网格 `x` | 实字峰值 `x` | 偏移误差 |
| --- | ---: | ---: | ---: |
| `C29`（落款） | `126.0` | `103.0` | **`-23.0 px`** |
| `C28`（願世尊…） | `184.4` | `157.0` | **`-27.4 px`** |
| `C27`（佛言世尊…） | `242.8` | `216.0` | **`-26.8 px`** |
| `C26`（坐蓮華…） | `301.3` | `281.0` | **`-20.3 px`** |

而 `FS138`（卷六）整页几乎均匀，`C29..C26` 误差仅 **`-5.2 .. +1.7 px`**。因此同样一套刚性网格在 `FS138` 上表现极佳，在 `FS159` 上却让 **`Qwen3.8-27B` 和 `Qwen4-35B-A3B` 同时读混邻列笔画**。

## 3. 1D Viterbi DP 弹性列中心吸附

在 `locate_grid(..., elastic_snap=True)` 中新增 `_elastic_snap_x_centers()`：
1. **高通前景投影**：`xp = (fg * (gx > 18.0)).sum(axis=0)`，剔除纯白纸边（`col_luma >= 185`），并减去局部滑动基线，突出真笔画峰、压制平坦白斑石损。
2. **严格单调 Viterbi DP**：
   - 一元项鼓励列中心落在高笔画峰上，并带弱锚定 `anchor = 0.00025` 防止少字列（如 `FS138 C01`）漂移；
   - 二元项惩罚节距变化 `-lam * ((x_i - x_{i-1}) - pitch_x)^2`（`lam = 0.0005`），并奖励相邻列**中点落在暗字缝谷**（`-0.65 * score[mid]`）。
   - 相邻列间距硬约束在 `[0.75, 1.32] * pitch_x`，**杜绝两列塌缩到同一峰值**（对比朴素局部 argmax 会把 `FS159 C28` 误吸到 `C27`）。
3. **中点切框**：列框左右边界改为相邻吸附中心的中点，保证全页零重叠。

> 默认参数保持 `elastic_snap=False` 以兼容既有单测复现；线上 Demo 显式开启 `elastic_snap=True`。

![FS159 弹性吸附前红线 vs 吸附后青绿线](../assets/fs159/fs159_elastic_check.png)

## 4. Agent 自修网格工具集（`agent_grid_tools.py`）

**核心设计原则：永远不要让 VLM 裸吐 `[x0, y0, x1, y1]` 像素坐标**（易抖动、误差大、耗时翻倍），而是拆成两层：
1. **CPU CV 精修层**：先用 `elastic_snap=True` 吃掉系统性偏移，再用 `audit_grid_columns()` 算每列中心 56% 与两侧边缘笔画能量比 `centering_ratio`（`<0.85` 标警）。
2. **受控离散工具层**：
   - `render_column_shift_choices(img, col_cells, offsets=(-24,-12,0,12,24))`：渲染带 `L2 / L1 / 0 / R1 / R2` 标签的候选框对照条供 VLM 离散选择；
   - `apply_column_shift(col_cells, dx_px, img_w)`：施加有界平移（`|dx| <= 36px`），自增 `geometry_version` 并写入 `grid_adjustments` 溯源记录。

## 5. 从 `legacy_sw` 到锚点半全局对齐（v6 / v7）

旧 Smith–Waterman（`legacy_sw`）对未知字格跳过得 `0` 分、匹配文献得 `-0.2` 分，天然倾向跳过擦除字格（尤其列首/列尾）与误填真空格。

- **v6**（`agent_v6_align.py`）引入三项打分：
  $$S(i,j) = w_v S_{\mathrm{visual}}(i,j) + w_g S_{\mathrm{glyph}}(i,j) + w_p S_{\mathrm{position}}(i,j)$$
- **v7**（`agent_v7_align.py`）进一步移除局部零重置，升级为真正端到端半全局带状 DP 与 3-gram 锚点多路径（`find_topk_distinct_paths`）。
- 1,200 组压力测试中，`ambig_40`（40% Top-1 误读）从 `legacy_sw 0.6279` 升至 **`v7_semiglobal 1.0000`**；`layout_shift` 真空格误填从 **`0.2800` 降至 `0.0000`**。详见 [../exp/ablations-v6-v7.md](../exp/ablations-v6-v7.md)。
