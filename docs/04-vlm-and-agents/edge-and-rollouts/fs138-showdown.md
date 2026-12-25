# `FS138`（卷六叶二）综合对比与实时 Demo 追平

`FS138`（《觀佛三昧海經》卷六叶二）是全项目最核心的端到端视觉基准页：包含正文 27 列、右缘标题 `C01`（`觀佛三昧海經六 二`）与左缘小字施主落款 `C29`（`施主陳國別駕 天慶元年`）。

---

## 1. 2×2 标注对比（原版 `HIR` vs 他人修复 vs `Ours` 右下）

下图为 `FS138` 2×2 标注高清对比图（将 `Ours` 置于右下角），并标注了原版 `HIR thesis` 中出现的错字连线回溯：

![FS138 2×2 标注高清对比](../assets/fs138/compare_2x2_annotated_hd.jpg)

局部放大查看原生 `HIR` 与 `Ours` 的字形与背景保真度差异：

![FS138 2×2 原生 HIR 局部放大](../assets/fs138/compare_2x2_native_hir_zoom.jpg)

三张高清图上下纵排（**原图居中**，便于人眼逐字对照是否改错或漏修）：

![FS138 三联高清纵排（原图居中）](../assets/fs138/final_compare_3way_vertical_hd.jpg)

---

## 2. 离线原版 `true_restore` vs 实时流式 Demo 演进

在把在线 Demo 切回 `FS138` 复盘配方时，我们发现早期 Demo（`#e075012978`）与原版 2×2 存在明显差距，根因**不是 `Qwen4` 能力不行**，而是三处设定偏差：
1. 默认门控误用了保守的 `dgl_smart`（仅提交 `47` 框），而非原版的 `dgl_assisted`（`107` 框）；
2. `C01` 标题列被 SW 误劫持匹配到正文无关片段（`見衆…生癩病癰瘡`）；
3. 启用了 `use_tight_glyph_bbox=True`，导致部分破损字被裁成迷你小框。

修正全部三点并启用 `3090 Qwen4-35B-A3B` 4 并发后，在线 Demo **`#3f6cee6a89`** 与离线原版 `true_restore` 完全追平：

| 版本 | VLM / 并发 | 门控 / 步数 | 总耗时 | 对齐分 / 格数 | 提交框数（含 OOC） | `C01` 标题 | `C29` 落款 | 缺陷 / 备注 |
| --- | --- | --- | ---: | --- | ---: | --- | --- | --- |
| **原版 2×2 `true_restore`** | 离线 `v5` (`27B`) | `dgl_assisted`, `2048×50` | DGL `94.83s` | — | **`107`**（`18` OOC） | 完整（8 字） | 完整（10 字） | `intact_stroke_mae`: `M0 9.097 / M4 1.755 / M4_stele 1.851`, `out=0`；遗留 **5 个迷你框**（`C02_R14 作`, `C03_R10 已`, `C22_R14 心`, `C22_R15 生`, `C26_R17 如`） |
| Demo `#e075012978`（修正前） | `3090 Qwen4` | `dgl_smart`, 无 `C01` 护栏 | `161.46s` | — | `47` | **被 SW 劫持**（`見衆…生癩病癰瘡`） | `施主陳國別駕 天慶元年` | 门控过严，漏修大量残损字 |
| **Demo `#3f6cee6a89`（最终线上）** | **`3090 Qwen4` ×4** | **`dgl_assisted`**, `2048×50` | **`216.43s`** | **`801.2` / `458` 格** | **`105`**（`18` OOC） | **`觀佛三昧海經六 二`** | **`施主陳國別駕 天慶元年`** | **`0` 简体泄漏，`0` 迷你框** |

### `#3f6cee6a89` 分阶段耗时
- `grid_s = 0.47s` · `col_read_s = 34.45s` · `dgl_s = 74.73s`（并行）· `align_s = 4.65s` · `local_verify_s = 23.09s` · `ooc_s = 8.65s` · `full_ar_s = 104.50s`

---

## 3. 原版 `true_restore` vs 实时 Demo 视觉并排对照

![FS138 原版 true_restore vs 实时 Demo 并排对比](../assets/fs138/compare_fs138_original_vs_demo.jpg)

| 离线原版 `true_restore` | 实时 Demo `#3f6cee6a89` |
| :---: | :---: |
| ![true_restore condition](../assets/fs138/true_restore_condition.jpg) | ![demo fs138 fixed condition](../assets/fs138/demo_fs138_fixed_condition.jpg) |
| ![true_restore M4_stele](../assets/fs138/true_restore_M4_stele.jpg) | ![demo fs138 fixed M4_stele](../assets/fs138/demo_fs138_fixed_M4_stele.jpg) |

> 原版 `true_restore` 框数细分：`72 visual_text + 13 dgl_assisted + 3 text_reconstructed + 1 ultra_body_rescue + 8 C01 + 10 C29 = 107`；DGL 掩膜面积 `217,363 px`（85 框）。
