# `Stage3-v4` `HSR50` 全量 50 页端到端里程碑（零 `AutoHDR det_model` · 零 `UniHIR` · 重损首破 `77%`）

**日期**：2026-12-26  
**关联代码**：[stage3_v4_e2e.py](../../benchmarks/stele_joint_eval/stage3_v4_e2e.py) · [run_gate3_retry_saved.py](../../benchmarks/stele_joint_eval/run_gate3_retry_saved.py)  
**原始数据**：[stage3_v4_full_d0_vol.json](assets/ggl/stage3_v4_full_d0_vol.json) · [stage3_v4b_retry_fixed.json](assets/ggl/stage3_v4b_retry_fixed.json)

---

## 1. 系统配置与严格口径

- **彻底移除闭源 `AutoHDR det_model` 与 `UniHIR` 全栈**：使用自研 **`CharDetYYD D0_Y_base`**（`7.85M`, `53.3 ms/页`, `HSR50 F1=99.85%`）+ `YD-Net P5` 补强 `RegionUNetV2 V2_D_full` + `C4 4×TTA` + 全库大正藏 `T01–T32` `Top-5` 概率 DP + **零泄漏同碑异体一致性 `vol_strict_ge2`** + `Qwen-Image 256² BF16 NoViT`（`lora_epoch_04`）。
- **严格零泄漏评测**：全部 50 页（`23,257` GT 字 / `4,953` 受损字）均由未改动的官方 `hsr50_score.py`（`AutoHDR reg_model` + `dic_31524.txt` + `_trad_eq`）评分。

## 2. `HSR50` 全量 50 页端到端对比总表

| 系统版本 | 闭源依赖 | **`damaged` (`4,953`)** | 轻 (`854`) | 中 (`3,346`) | **`severe` (`753`)** | 完好 (`18,304`) | **`all` (`23,257`)** |
| --- | --- | --: | --: | --: | --: | --: | --: |
| 原图基线 (`original`) | — | `66.36%` | `84.19%` | `72.62%` | `18.33%` | `93.65%` | `87.84%` |
| `UniHIR` 原生全链（`DGL+HSR+AR`） | `DGL+HSR+AR` | `86.92%` | `84.78%` | `89.90%` | `76.10%` | `93.59%` | `92.17%` |
| `Stage3-v2 Fast`（零 VLM） | `det + reg` | `88.45%` | `90.87%` | `91.51%` | `72.11%` | `94.07%` | `92.87%` |
| `Stage3-v3a`（无重试） | `det + reg` | `88.98%` | `90.75%` | `91.90%` | `73.97%` | `94.10%` | `93.01%` |
| `Stage3-v3b`（+`Gate 3` 重试） | `det + reg` | `89.16%` | `90.75%` | `91.90%` | `75.17%` | `94.10%` | `93.05%` |
| **`Stage3-v4a`（零 `det_model`，单程！）** | **仅 `reg`*** | **`89.62%`** (`+2.70 pp`) | **`91.57%`** | **`91.96%`** | **`77.03%`** (`+0.93 pp`) | **`94.14%`** | **`93.18%`** |
| **`Stage3-v4b`（+ 修复 `Gate 3`, 52/128 升级）** | **仅 `reg`*** | **`89.68%`** (**`+2.76 pp`**) | **`91.57%`** | **`91.96%`** | **`77.42%`** (**`+1.32 pp`**) | **`94.14%`** | **`93.19%`** |

> \* `GPU 2` 正在训练 `Stele3D-OCR 507K`（`13.31M`），即将彻底脱钩最后一个闭源组件 `reg_model`。

## 3. `Gate 3` 坐标 bug 定位、修复与实测验证（已完成）

首轮 `Stage3-v4b Retry` 因 `eval_crops` 误用全页坐标 `(gx1, gy1, gx2, gy2)` 裁剪局部 `side×side` 生成图导致空切片（`0 / 438` 升级）。修复为局部坐标 `[bx1-gx1:bx2-gx1, by1-gy1:by2-gy1]` 后，独立复跑 [run_gate3_retry_saved.py](../../benchmarks/stele_joint_eval/run_gate3_retry_saved.py)（`435.7s`）触发 `128` 个重损未过自检槽并成功升级 **`52 / 128`（`40.6%`）**，最终 **`Stage3-v4b`** 达成 **`damaged = 89.68%`、`severe = 77.42%`（超 `UniHIR AR` `+1.32 pp`、超 `v3b` `+2.25 pp`）、`all = 93.19%`**。
