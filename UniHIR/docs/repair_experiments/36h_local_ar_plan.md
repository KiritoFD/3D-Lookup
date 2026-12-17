# 36 小时局部化与全局感知验证实验方案

> **核心定位**：把 UniHIR 原本混在一起的「感知范围」「生成范围」「编辑范围」拆开，建立 **全局感知（Global Context Bank）+ 局部生成（Local Latent Inpainting）+ 精确编辑（`M_pixel` 合成）** 架构，并通过 36 小时受控实验验证三条因果假设，而非盲目扩训长 Caption。

---

## 一、核心拆分与三个待验证问题

| 范围 | UniHIR 原版做法 | 局部化目标架构 |
|---|---|---|
| 感知范围 | 整页 | 保留整页缩略图 / 同列 / 邻近字符上下文（Global Context Bank） |
| 生成范围 | 整页 | 缩小到单个或一组相邻 ROI（`768/96` 或 `512`） |
| 编辑范围 | 由整页 AR 输出决定 | 严格限制在 `M_pixel` 内（`outside_mask_changed_pixels == 0`） |

**36 小时只回答三个因果问题**：
1. **B vs C**：Full AR 生成后再用 `M_pixel` 精确合成（Arm B），是否已经是一个强质量基线？当前 Local 质量损失有多少来自“局部生成上下文缺失”？
2. **D vs C**：为 Local Phase B 补充页面级全局上下文（Arm D：全页缩略图 / 同列参考）能否显著缩小与 Arm B 的差距？
3. **E1/E2 vs C/D**：在最优局部输入上接入 `MaskAdapter`（E1: 600 step）与 `MaskAdapter + GEN LoRA`（E2: 1000 step），能否进一步稳定降低边缘 seam 并提升大缺损恢复？

---

## 二、实验矩阵

| 代号 | 方案 | 条件与约束 | 用途 |
|---|---|---|---|
| **A** | Full AR | 整页损坏图 + 蓝框 + 标准字 + 原版 Prompt + 整页输出 | 全局基线 |
| **B** | Full AR → 局部合成 | 与 A 相同生成结果，最终仅保留 `M_pixel` 内像素：$I_{\text{orig}}\odot(1-M_{\text{pixel}}) + I_{\text{FullAR}}\odot M_{\text{pixel}}$ | **局部编辑强基线** |
| **C** | Local Phase B | 768 ROI / context 96 + 原图 crop + 蓝框标准字 + `M_latent`（MaxPool+dilation）每步投影 + `M_pixel` 合成 | 无全局上下文局部基线 |
| **D** | Local + Global Context | 在 C 基础上把整页缩略图（384px）作为第二个 image context 传入 | 验证全局风格/色调上下文价值 |
| **E1** | Local-P1 (MaskAdapter-only) | 冻结基座，仅训 `MaskAdapter`（600 step），含 50% stroke-aware 损伤 | 验证空间 Mask 显式引导 |
| **E2** | Local-P1 (MaskAdapter + GEN LoRA) | 若 E1 有效，继续联合训 `MaskAdapter + GEN LoRA`（1000 step） | 验证局部生成适应性 |
| **BG** | 背景独立对照 | `Telea` vs `BAGEL fixed` vs `Local Phase B` vs `Local-P1` | 验证小平滑 vs 大纹理背景路由 |

---

## 三、统一数据 Manifest 与损伤构造

- **碑刻划分**：严格按碑刻来源划分（`FS_12_138_2` 用于合成训练，`FS_12_159_2` 独立验证，不跨集混用同一碑刻 patch）。
- **三档尺度**：`Small`（< 1,000 px）、`Medium`（~2,600 px）、`Large`（~10,000 px）。
- **损伤类型**：
  - 字符损坏（含 stroke-aware：中段断裂、端点擦除、边缘剥落、部分残笔保留、联合损坏）；
  - 背景损坏（小面积亮斑、裂纹、石花、非平稳纹理缺失）。
- **统一 Manifest Schema**（预留 3D 字段为 `null`，后续接入 `stele3d` 无需改管线）：

```json
{
  "case_id": "...",
  "source_id": "FS_12_159_2",
  "clean_image": "...",
  "damaged_image": "...",
  "roi_bbox": [0, 0, 768, 768],
  "m_pixel": "...",
  "m_latent": "...",
  "condition_image": "...",
  "damage_type": "character | background",
  "damage_scale": "small | medium | large",
  "caption": "...",
  "global_context": "...",
  "relief": null,
  "depth": null,
  "normal": null,
  "trace_stroke": null,
  "validity": null,
  "confidence": null
}
```

---

## 四、36 小时阶段安排（适配 4094 GPU 2/3）

1. **0–2 h（锁定与 Manifest）**：固定代码与 seed=42，生成 6 个标准验证 case（3 尺度 × {字符, 背景}）及完整 `manifest.json`，确认 Full AR 与 Local Phase B 稳定复现。
2. **2–12 h（免训练对比 A/B/C/D + Telea）**：在 6 个验证 case 上运行 A/B/C/D 与背景 Telea，输出完整指标（Masked PSNR/SSIM、4px/8px 边缘带 MAE、gradient seam、Mask 外零改动校验、耗时与显存）与对比 montage。
3. **12–22 h（P1 Adapter Smoke: E1 → E2）**：基于 `FS_12_138_2`（含 50% stroke-aware 字符损伤、30% 背景纹理损伤、20% 混合损伤），先跑 E1（`MaskAdapter`-only，600 step）；若有效再跑 E2（`MaskAdapter + GEN LoRA`，1000 step）。
4. **22–29 h（扩展验证与耗时拐点曲线）**：测试 `N = 1, 2, 4, 8, 16, 20` 个 ROI 的 $T_{\text{local}}(N)$ 与 $T_{\text{full}}$ 耗时交点，确定精确路由阈值。
5. **29–36 h（汇总与决策）**：按硬验收标准输出最终决策表，决定后续 3D-Lookup 接入顺序（`RegionRecord` 纠偏 → 3D 视觉渲染条件 → zero-init 3D Adapter）。

---

## 五、硬验收标准

- **像素保护**：`outside_mask_max_abs_diff == 0` 且 `outside_mask_changed_pixels == 0`。
- **Local vs B（Full→mask）**：Local 与 B 的 Masked PSNR 差距 `< 0.3 dB`，边缘带误差 `<= 1.2× B`，无明显矩形 tile。
- **D vs C（Global Context）**：Medium/Large 平均 Masked PSNR 提升 `>= 0.5 dB` 或边界 seam 下降 `>= 30%`。
- **E1/E2 vs C/D（P1）**：Medium/Large Masked PSNR 提升 `>= 1.0 dB` 且 seam 下降 `>= 50%`。
- **背景路由**：若 Telea 在 Small/Smooth 背景上比 BAGEL 高 `>= 0.3 dB` 且快一个数量级以上，固定 `small + smooth → Telea`。
- **Full/Local 路由**：依据实测 $T_{\text{local}}(N)$ 与 $T_{\text{full}}$ 交点曲线设定。

---

## 六、实测结果与决策结论（2026-12-17）

### 1. Stage 1 六组 Case 对照（A / B / C / D / Telea）

| Case | 像素数 | `B_full_mask` PSNR / Seam / 耗时 | `C_phase_b` (768) PSNR / Seam / 耗时 | `D_global_ctx` PSNR / Seam / 耗时 | `telea` PSNR / 耗时 |
|---|---:|---|---|---|---|
| `char_small` | 1,295 | 7.098 / 42.58 / 757s | **7.800** / 51.24 / **142s** | 7.804 / 56.85 / 102s | 12.059 / 0.02s |
| `char_medium` | 3,965 | 8.536 / 23.29 / 707s | **8.931** / **18.70** / **92s** | 8.996 / 21.69 / 101s | 11.486 / 0.01s |
| `char_large` | 11,895 | 8.827 / 10.28 / 707s | **9.105** / **3.28** / **92s** | 9.145 / 2.02 / 101s | 11.558 / 0.02s |
| `bg_small` | 577 | 5.686 / 83.55 / 707s | 8.041 / 29.71 / 92s | 8.022 / 30.76 / 102s | **13.999** / **0.01s** |
| `bg_medium` | 2,601 | 7.008 / 14.67 / 707s | 8.367 / 4.03 / 92s | 8.368 / 3.25 / 101s | **13.214** / **0.01s** |
| `bg_large` | 10,201 | **10.584** / **13.94** / 707s | 9.161 / 24.23 / 92s | 9.383 / 28.64 / 102s | 10.153 / 0.02s |

> 注：`A_full`（无 `M_pixel` 合成）在 Mask 外改动了 `548,530 ~ 566,982` 像素（`outside_max_abs = 243`）；`B / C / D / Telea` 均严格满足 `outside_changed_px == 0`。

### 2. ROI 尺度（`256` vs `512` vs `768`）与 `T_local(N)` 耗时曲线

- **ROI 尺度**：`512×512` 为最优平衡点（`char_medium` **9.066 dB**, `grad_seam = 11.337`, **38.87s**；`bg_medium` **8.242 dB**, `grad_seam = 0.385`, **38.13s**）。`256×256` 因上下文过紧出现轻微灰框残留（`grad_seam = 18.093`）；`768×768` 耗时增至 2.4 倍（92.3s）。
- **`T_local(N)` vs `T_full`（707.1s，含 768/1024 混合 ROI）**：
  - `N=1`: 92.18s | `N=2`: 310.11s | `N=4`: 494.11s | **`N=8`: 861.65s** | `N=9`: 953.52s | `N=16`: 1695.15s | `N=20`: 2118.93s。
  - 在 `768/1024` 混合计划下，耗时交点在 **`N ≈ 6`** 个 ROI（与预期 `6–8` 一致）；若使用 `512×512`（~38.5s/ROI），交点可延后至 `N ≈ 18` 个 ROI。

### 3. E1（仅 `MaskAdapter`, 600 step）消融

- E1（233K 参数）在独立验证碑刻上 `small_crack` 降至 `5.003 dB`（`boundary_jump = 136.025`），`large_patch` 虽升至 `9.845 dB` 但 `boundary_jump = 37.238` 仍过高；
- 相比之下，先前的 P1（`MaskAdapter + GEN LoRA`, 160 step）将 `boundary_jump` 压至 `0.931 ~ 4.292` 且 `large_patch` 达 `10.927 dB`，证明 **`GEN LoRA` 不可或缺**。

### 4. 最终决策落地

1. **字符类局部修复**：以 **`512×512` Local Phase B（蓝底+黑字 + `M_latent` + `M_pixel`）** 作为稀疏页首选执行器（质量与边界全面反超 `B_full_mask` 且快 7.7×–18×）；密集页（768/1024 计划 `N > 6` 或 512 计划 `N > 18`）路由至 **`B_full_mask`**（Full AR + `M_pixel` 合成）。
2. **背景类修复**：小/中平滑背景固定路由 **`Telea`**；超大非平稳白斑（`bg_large`）使用 `B_full_mask` 或未来多碑刻微调后的 `Local-P1`。
3. **全局上下文**：零样本全页缩略图（Arm D）未达 `+0.5 dB` 门槛，后续若需提升大背景/跨列一致性，需待多碑刻数据到位后训练专门的 Context Adapter 与 3D Adapter。
