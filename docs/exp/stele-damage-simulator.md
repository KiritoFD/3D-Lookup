# Stele Damage Simulator v1：TTF 标准字 + 真实损伤特征 + 2.5D 高度场数据构造

**日期**：2026-12-21｜**代码**：`benchmarks/stele_joint_eval/degradation_sim/`｜**数据位置（4094）**：`/root/bagel_exp/stele_degradation_sim/stele_sim_v1/`（约 16GB，32,000 样本）

> 目标：构造带 **类型（Type）、位置（Location）、深度（Depth）、程度（Severity）** 四维标签的单字碑刻修复配对数据，同时产出二维拓片与 2.5D 高度场/法线/掠射光监督。HDR28K 与真实拓片**只作为损伤形状/纹理/统计特征提取来源**，清洁字形统一使用标准 TTF 渲染，**不对字形做旋转、倾斜、弹性扭曲或笔画粗细扰动**。

---

## 1. 数据来源与特征提取

### 1.1 真实碑刻拓片（FS159 / FS138）

从两页真实拓片（`FS_12_159_2.jpg`、`FS_12_138_2.jpg`）及冻结台账/网格材料中提取三类真实纹理块：

| 纹理类型 | 提取条件 | 数量（train / val / test） | 用途 |
|---|---|---:|---|
| `B` 黑底石面纹理 | `blank_stone > 0.85`、墨迹/白斑/纸边均 < 0.02 | 93 / 50 / 51 | 干净拓片背景 `B` |
| `W` 白色笔画纹理 | `carved_ink > 0.65`、白斑 < 0.03 | 157 / 114 / 106 | 干净拓片笔画 `W` |
| `chalk` 白斑/损伤纹理 | `chalk_damage > 0.45`、墨迹 < 0.05 | 180 / 94 / 78 | 拓印污染、剥落、颗粒风化纹理 |
| `speckle` 颗粒纹理 | 局部标准差高、墨迹少、白斑低 | 120 / 55 / 44 | 沉积/颗粒退化纹理 |

共 **1,142** 个真实纹理块。按原始碑刻分组：**train 只用 FS159 纹理，val/test 只用 FS138 纹理**，FS138 内部再按空间 patch 分组拆分 val/test，避免同碑同块泄漏。

![真实纹理与 HDR28K 损伤形状特征库](../assets/stele_sim/library_contact.jpg)

### 1.2 HDR28K：只取损伤形状与统计，不直接复制目标字

对 HDR28K 四个 zip 的检查结论：

- `character_missing.zip`（4.6GB）、`ink_erosion.zip`（4.1GB）、`paper_damage.zip`（7.9GB）各含 **7,138 个 512×512 配对 crop**（train 5,712 / test 1,426）；`test_image_only_damage.zip`（1.7GB）为额外测试退化图。
- 每个 crop 有四层严格对齐的图：`original_images`（干净页面）、`degraded_images`（退化页面）、`content_images`（退化掩码内的干净文字层，白底黑字）、`char_mask_images`（退化掩码）。
- 内容是古代汉文写本（纸本墨书），不是黑底白字拓片；直接反色后可得到白字黑底外观，但纸张/墨迹风格与石碑拓片仍有域差。其 `content_images` 在退化掩码内的字形层可单独提取为字形掩码，但本版按“**只作为损伤特征来源**”的要求，不将其目标字直接混入训练。

本版从 HDR28K 提取：

| 特征 | 数量 / 统计 | 用途 |
|---|---|---|
| `character_missing` 损伤形状 | 1,075 个 128×128 软掩码（train 777 / val 68 / test 230） | 字符缺失/剥落/沉积掩码 |
| `ink_erosion` 损伤形状 | 1,067 个（train 761 / val 83 / test 223） | 磨蚀/沉积掩码 |
| `paper_damage` 损伤形状 | 1,040 个（train 740 / val 82 / test 218） | 剥落/白斑/污染掩码 |
| 退化统计 | 40 样本/类：`contrast_ratio` 均值：character_missing 0.31、ink_erosion 0.61、paper_damage 0.32；`diff_in_mask` 0.16 / 0.14 / 0.33 | 校准磨蚀对比度下降、剥落/孔洞强度 |

共 **3,182** 个真实损伤形状掩码；按 HDR28K 官方 train/test 与源 crop 组哈希分组，**train/val/test 之间 HDR 源 stem 重叠为 0**（见 `validation.json`）。HDR28K 的 `content_images` 掩码内文字层也做过单字抽取探索（pilot 539 字，脚本 `hdr_extract.py`），本版未将其作为目标字来源。

### 1.3 标准 TTF 字形（不做任何扭曲）

从冻结台账/修正 GT 得到 **318 个繁体字**字符集，使用 8 个支持繁体/书法的开源字体（均为 OFL 或项目已有字体）：

| Split | 字体 | 覆盖字符数 | 角色 |
|---|---|---:|---|
| train | KaiXinSongA（楷）、TH-Tshyn-P0、MaShanZheng（毛笔楷）、ZCOOLXiaoWei | 318 / 318 / 223 / 223 | 训练风格 |
| val | LongCang、LiuJianMaoCao | 223 / 223 | 验证字体组（未见字体） |
| test | NotoSerifTC、ZhiMangXing | 318 / 223 | 测试字体组（未见字体） |

- 字形渲染只做 **标准正立 TTF 居中缩放**（页级统一 0.80–0.85 倍画布），**无旋转、无倾斜、无弹性形变、无笔画粗细/边缘噪声扰动**。
- 同一合成页共享字体、背景/笔画纹理、色调、粗糙度与高度场参数；`reference.png` 为同页同字体、同拓片质感的**另一个完好标准字**。

---

## 2. 仿真器设计

### 2.1 干净 2D 拓片与 2.5D 高度场

- 干净二维拓片：`I_clean = (1 - G) · B + G · W`，其中 `G` 为 TTF 软字形掩码，`B/W` 为真实碑刻背景/笔画纹理（按页拼接并校准灰度）。
- 干净高度场：`H_clean = B_surface - D`；`D` 由字形距离变换构造沟槽（页级随机 V/U/mix 剖面、沟槽深度 `d0` 与宽度比例），`B_surface` 为多尺度石面粗糙度。高度场以 float32 `.npy` 保存，不压成 8 位 PNG。

### 2.2 七类损伤（多标签）

| 类型 | 几何/2D 机制 | 可自动获得的标签 |
|---|---|---|
| `intact` | 无损伤，`damaged == clean`，高度场相同 | r_a=0, r_g=0, D0 |
| `rubbing_artifact` | 只改 2D：真实白斑纹理叠加（HDR 形状 + 真实 chalk 纹理） | 几何不变，r_d=1.0，D0 |
| `deposit` | 沟槽被沉积填充（抬升表面 + 降低残深），2D 覆盖沉积纹理 | 沉积深度、r_g、D0–D4 |
| `erosion` | 局部表面削低、沟槽变浅：`D_eff = max(D - s, 0)`，`H = surface - D_eff`；2D 对比度下降+轻微模糊 | 表面损失、r_g、残深比 r_d |
| `spalling` | 不规则区域材料移除（HDR 孔洞/缺失形状，大深度 s），2D 白斑或暗色材料损失纹理 | 缺损面积、深度、r_g、r_d |
| `crack` | 分叉随机折线生成狭长裂缝沟槽，2D 暗色裂缝叠加 | 裂缝宽度、深度、r_g |
| `granular_decay` | 多尺度相关随机场凹坑 + 真实颗粒纹理，降低局部沟槽深度 | 坑洞分布、粗糙度差、r_g |

- 深度更新统一采用：`surface ← surface - loss` 且 `D_eff ← max(D_eff - loss, 0)`（沉积为 `surface += dep`、`D_eff ← max(D_eff - dep, 0)`），`H_damaged = surface - D_eff`。
- 组合损伤（composite）随机叠加 2–3 类，保证至少包含一种可覆盖大区域的类型（`crack` 只作为轻/中损伤主类型或组合次类型）。

### 2.3 四维标签

每个样本 `metadata.json` 记录：

```json
{
  "character": "釋",
  "damage_types": ["erosion", "rubbing_artifact"],
  "damage_group": "composite",
  "location": {
    "region": "right|left|top|bottom|center|whole",
    "stroke_core_affected": true,
    "stroke_boundary_affected": true,
    "stroke_junction_affected": false,
    "background_affected": true,
    "cross_character": false
  },
  "severity": {
    "affected_stroke_ratio": 0.42,
    "groove_loss_ratio": 0.35,
    "legibility": "light|medium|heavy"
  },
  "geometry": {
    "available": true,
    "unit": "normalized",
    "reference_depth": 1.0,
    "residual_depth": 0.65,
    "residual_depth_ratio": 0.65,
    "depth_level": "D0|D1|D2|D3|D4",
    "raw_d0": 0.93,
    "surface_loss_mean": 0.21,
    "deposit_mean": 0.0,
    "crack_width_px": 0.0,
    "roughness_delta": 0.14
  },
  "provenance": "synthetic"
}
```

- **位置**：由字形距离变换、边界、骨架交叉点与损伤掩码自动计算 `stroke_core / stroke_boundary / stroke_junction / background` 是否受影响，以及损伤质心相对字形位置（`region`）。
- **深度**：`r_d = residual_depth / reference_depth`（在受损笔画区域计算），D0≥0.9、D1 0.6–0.9、D2 0.3–0.6、D3 0–0.3、D4≈0；`rubbing_artifact` 只改二维，几何保持 D0、`r_d=1.0`。
- **程度**：`affected_stroke_ratio r_a = |A_damage ∩ G| / |G|`；`groove_loss_ratio r_g = 1 - ΣD_eff/ΣD`；`legibility` 由 `r_a/r_g` 分为轻/中/重三档。

### 2.4 样本目录结构

```text
samples/<split>/<sample_id>/
    clean.png                 # 干净白字黑底拓片（真实纹理）
    damaged.png               # 残损拓片
    glyph_mask.png            # 完整标准字软掩码 G
    damage_mask_2d.png        # 2D 损伤掩码
    damage_mask_3d.png        # 几何损伤掩码
    preserve_mask.png         # 未受损区域（损失权重）
    height_clean.npy          # float32 干净高度场
    height_damaged.npy        # float32 损伤高度场
    depth_valid_mask.png      # 深度有效区域（本版全图有效）
    normal.png                # 损伤高度场法线图
    raking_light/az000.png    # 4 方向掠射光
    raking_light/az090.png
    raking_light/az180.png
    raking_light/az270.png
    reference.png             # 同页同字体同质感完好参考字
    metadata.json             # 四维标签 + 损伤算子/来源 + provenance
```

---

## 3. 数据集规模与分布

生成参数：`n_train=25600, n_val=3200, n_test=3200, res_mix=0.75`（75% 128×128，25% 256×256），seed `20261221`，32 进程 118 秒完成，**0 错误**。数据位于 `/root/bagel_exp/stele_degradation_sim/stele_sim_v1/`（16GB）；特征库位于 `/root/bagel_exp/stele_degradation_sim/library/`（19MB）。

| Split | 总数 | 128×128 | 256×256 | intact | single | composite |
|---|---:|---:|---:|---:|---:|---:|
| train | 25,600 | 19,200 | 6,400 | 2,560 (10%) | 15,360 (60%) | 7,680 (30%) |
| val | 3,200 | 2,400 | 800 | 320 (10%) | 1,920 (60%) | 960 (30%) |
| test | 3,200 | 2,400 | 800 | 320 (10%) | 1,920 (60%) | 960 (30%) |
| **合计** | **32,000** | **24,000** | **8,000** | **3,200 (10%)** | **19,200 (60%)** | **9,600 (30%)** |

损伤程度分箱（占全体样本）：none 10%、light 18%、medium 31.5%、severe 18%、extreme 18%（即受损样本内 light/medium/severe/extreme ≈ 25/35/20/10 的配额，因四舍五入略偏）。`affected_stroke_ratio` 实际落箱命中率：light 99.4%、medium 98.1%、severe 96.3%、extreme 100%、none 100%（允许 ±0.03 容差）。

各损伤类型出现次数（train / val / test，允许组合重复计数）：

| 类型 | train | val | test |
|---|---:|---:|---:|
| intact | 2,560 | 320 | 320 |
| rubbing_artifact | 5,820 | 712 | 727 |
| deposit | 5,832 | 721 | 729 |
| erosion | 5,810 | 784 | 708 |
| spalling | 5,725 | 708 | 683 |
| crack | 3,432 | 423 | 463 |
| granular_decay | 5,631 | 678 | 727 |

深度等级（train）：D0 5,541 / D1 2,026 / D2 7,686 / D3 8,570 / D4 1,777；可辨识性（train）：light 8,776 / medium 8,118 / heavy 8,706。

### 3.1 防泄漏与校验

- 字体按组拆分：train `{KaiXinSongA, TH-Tshyn-P0, MaShanZheng, ZCOOLXiaoWei}`，val `{LongCang, LiuJianMaoCao}`，test `{ZhiMangXing, NotoSerifTC}`，三组无交集。
- 合成页按 split 独立生成：train 64 页 / val 16 页 / test 16 页，无页 ID 重叠；每页固定字体、纹理、色调、粗糙度参数。
- 真实纹理：train 仅 FS159，val/test 仅 FS138 且空间 patch 分组拆分；HDR28K 损伤源 stem 在 split 间重叠为 0。
- 抽检 3,000 个样本：缺文件 0、标签/文件问题 0；`clean` 字形-背景极性对比平均 148.3（白字黑底），损伤样本平均像素差 29.1；intact 样本 `damaged == clean` 逐像素一致；`rubbing_artifact` 样本几何掩码与深度等级保持 D0；所有高度场数值有限。

---

## 4. 可视化

### 4.1 七类损伤 + 组合样本（128×128）

列：clean、damaged、glyph_mask、damage_mask_2d、damage_mask_3d、reference、height_damaged、normal、raking az000。

![按损伤类型展示](../assets/stele_sim/samples_by_type.jpg)

### 4.2 128×128 与 256×256 对比

![分辨率对比](../assets/stele_sim/resolution_128_vs_256.jpg)

### 4.3 特征库

![特征库](../assets/stele_sim/library_contact.jpg)

---

## 5. 复现

```bash
# 4094；代码在 /root/Test/benchmarks/stele_joint_eval/degradation_sim/
cd /root/Test
export PYTHONPATH=/root/Test

# 1) 提取特征库（真实拓片纹理 + HDR28K 损伤形状/统计）
python3 -m benchmarks.stele_joint_eval.degradation_sim.extract_library \
  --out-root /root/bagel_exp/stele_degradation_sim/library \
  --hdr-train-per-type 300 --hdr-test-per-type 80

# 2) 构造 32,000 样本（75% 128 + 25% 256；10/60/30；32 workers）
python3 -m benchmarks.stele_joint_eval.degradation_sim.build_dataset \
  --out-root /root/bagel_exp/stele_degradation_sim/stele_sim_v1 \
  --library /root/bagel_exp/stele_degradation_sim/library \
  --n-train 25600 --n-val 3200 --n-test 3200 --res-mix 0.75 --workers 32 --seed 20261221

# 3) 校验并生成 contact sheets
python3 -m benchmarks.stele_joint_eval.degradation_sim.validate_dataset \
  --root /root/bagel_exp/stele_degradation_sim/stele_sim_v1 --max-check 3000
```

摘要数据副本：`docs/exp/stele_sim_stats/stele_sim_v1_{summary,validation,config,library_summary}.json`。

---

## 6. 结论与后续

- 已构造 **32,000** 个配对单字样本（24,000 张 128×128 + 8,000 张 256×256），全部使用标准正立 TTF 字形，不扭曲字形；损伤全部叠加在字形/高度场上，具备类型、位置、深度、程度四维标签以及二维拓片 + 2.5D 高度/法线/掠射光监督。
- HDR28K 在本版中作为损伤形状（3,182 个真实掩码）与退化统计来源；未将其纸本文字直接当作目标字。真实拓片 FS159/FS138 提供黑底/笔画/白斑/颗粒纹理，并按原始碑刻分 split。
- 后续可直接用该数据做 **E0–E4 消融**（2D+目标字 / +损伤类型 / +位置程度 / +3D 深度法线 / +参考字），并进一步：
  1. 用真实三维扫描校准 `d0/dr/s` 与裂纹/剥落深度；
  2. 增加真实碑刻整页的跨字上下文（当前为单字 128/256 画布，`cross_character=false`）；
  3. 评估时按字体组/原始碑刻/HDR 损伤源分组报告，避免泄漏；
  4. 训练模型时将 `rubbing_artifact` 与几何损伤分开采样，验证“同二维外观、不同三维状态”的配对实验。
