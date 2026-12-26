# 3D-Lookup 实验记录与研究脉络总览

> **本目录定位**：系统沉淀 3D-Lookup 碑刻智能修复与三维取证管线的完整演进脉络、核心消融数据、失败教训与可复用配图。  
> **最新阶段专项总结**：请先阅读 **[1225.md](1225.md)**（零 `UniHIR` 端到端 SOTA **`89.16% / 93.05%`**、分阶段瓶颈解剖、下一步训练路线与 Agent 边界、双卡零拷贝 Serve 验收）。

---

## 一、研究主线与演进脉络

整个实验从“依赖重型 VLM Agent + `UniHIR` 全栈”出发，经过四阶段正交消融与去伪存真，最终收敛为**“高速物理/视觉小模型 + 全库文献 DP + 极窄封闭式 VLM 裁判 + 轻量化 `Qwen-Image 256² NoViT`”**的零 `UniHIR` 端到端架构：

```mermaid
flowchart TD
    S1["阶段一：基线摸底与 Edge Agent 打磨 (v5 -> v9.4.2)<br/>摸清 DGL 盲区、拆穿 VLM 位置偏置、确立证据隔离与弹性网格<br/>暴露瓶颈：UniHIR 全链 355.5 s/页，自由 VLM 循环慢且易幻觉"]
    S2["阶段二：数据合成与物理几何反演 (DS V3-128K + YD-Net V7.1)<br/>构建 128K 2.5D 高度场减材损伤合成库 + 15.83M 512² 原生 YD-Net<br/>证伪纯单图反演，坐实配对几何监督（ood 误差降 9x）"]
    S3["阶段三：生成器轻量化与 GGL 前端解耦<br/>• 生成端：发现可跳过 27 层视觉塔（Qwen3-VL-NoViT）+ 256² 纯 BF16 提速 4x<br/>• 检测端：RegionUNetV2 + 1x 原生 C4_convnext_t_y_yd（AUC 0.9809）<br/>• 识字端：方向 B 9 臂消融（B8 +11.33 pp）+ 全库大正藏 T01-T32（0.16 s/页）"]
    S4["阶段四：1225 零 UniHIR 闭环超越与双卡 Serve 落地<br/>Stage3-v3（YD 补强 Y + Top-5 DP + 约束 VLM -36% 算力 + 重损闭环重试）<br/>+ Qwen2.1 256² NoViT：HSR50 受损 89.16% / 全页 93.05%（快 UniHIR 4.1x-5.2x）<br/>4094 GPU 1 常驻 + GPU 0 零拷贝交替（2.06 s/页）实机上线"]
    S1 --> S2 --> S3 --> S4
```

### 核心结论配图速览

![HSR50 端到端速度-精度帕累托前沿、分档恢复与双卡 Serve 延迟结构](assets/ggl/e2e_stage3_v3_overview_2026-12-25.png)

![真实拓片 FS_13_157_1 实时双卡恢复全页与重中损三联对比](assets/ggl/e2e_visual_compare_fs13_157_1_2026-12-25.png)

| 前端无语料 9 臂识字取证消融（`B0 → B8`） | `CBETA` 文献检索与 `RegionUNetV2` 跨碑几何增益 |
| :---: | :---: |
| ![方向 B 识字消融](assets/ggl/dirB_forensic_reading_2026-12-25.png) | ![CBETA 与 RegionUNetV2](assets/ggl/cbeta_and_region_v2_2026-12-25.png) |

---

## 二、核心数字总表（截至 2026-12-26）

| 维度 | 当前最优方案 | 核心实测指标 | 对比基线 |
| --- | --- | --- | --- |
| **端到端全开源旗舰（零 `AutoHDR` / 零 `UniHIR` / 零 VLM）** | **`Stage3-v5b` (`D0` + `O1_3D_Raking4` + `Qwen 256²` + `O0 G3`)** | `HSR50` 受损 **`90.49%`** / 重损 **`79.95%`** / 全页 **`93.40%`** / 完好 **`94.18%`**\* | 超 `UniHIR`（`86.92% / S=76.10% / 92.17%`）**`+3.57 / +3.85 / +1.23 pp`** |
| **端到端上一代（零 `det_model`、零 `UniHIR`）** | `Stage3-v4b` + `Qwen 256² BF16 NoViT` + `Gate 3` | `HSR50` 受损 `89.68%` / 重损 `77.42%` / 全页 `93.19%` / 完好 `94.14%` | 超 `UniHIR` `+2.76 / +1.32 / +1.02 pp` |
| **端到端高速档（`192² BF16`）** | **`Stage3-v4` + `Qwen 192² BF16 r=32`** | `gen=42.39 s/页`；受损 **`88.63%`** / 全页 **`92.93%`** / 完好 **`94.09%`** | 较 `256²`（`64.26 s`）**`-34.1%` 耗时**，仍超 `UniHIR` **`+1.71 pp`**（快 `~8×`） |
| **自研字格检测（零 `AutoHDR det_model`）** | **`CharDetYYD D0_Y_base`**（`53.3 ms/页`） | `HSR50` **`F1=99.85%`**（`med50=99.76%`, `sev50=97.61%`, `FN=32`） | 较 `AutoHDR det_model`（`1,809 ms`, `sev50=47.94%`）**快 `33.9×`**、重损 **`+49.7 pp`** |
| **自研多光 3D-OCR（零 `AutoHDR reg_model`）** | **`Stele3D-OCR 507K O1_3D_Raking4`**（`13.32M`） | 零卷重叠 **`test21`**：`all=97.77%` / **`S=72.06%`**；`HSR50 AURC_dmg -18.2%` | 较 `AutoHDR reg_model`（`1.44 GB`, `test21 S=20.22%`）**小 `108×`**、重损 **`+51.84 pp`** |
| **物理渲染器与解耦（`Track 1.2d`）** | **`P3_Bridge_LocalTau_ModBlur` (`512²`, 冻结 `13` 参数)** | **`real_corr(Y,D)=0.6705`** (全项目最低!)、**`eta_edge=0.000`**、`r_obs=0.05823`、`0.0066/0.55°` | 较 `P0` `r_obs -22.8%`；`L0` 强锐化 `SNR=33.49`；证伪 MLP/CNN |
| **损伤合成（`DS-V4.2 H1` 混合）** | **`60% FBM_V42 + 25% JaggedOval + 15% Smooth`** | 零裂纹训练下未见斜裂纹 **`85.96%`**, **`UNSEEN_F=57.42%`**, **`voidAUC=0.9882`** | 较单一家族 `G2` 裂纹 **`+28.88 pp`**、较 `G0` 未见字体 **`+22.44 pp`** |
| **物理反演（`YD-Net V7.1` 完结）** | **`P5 final_refine`（`50.87h` 净更新）** | `v3=0.0532/1.54°`, `ood=0.0487/1.42°`, `ink=0.0062`, **`real490 obs=0.0292`** | `P6` 双种子复现：`B2=0.0550` vs `A2=0.4719`（**`8.6×`**） |
| **文献对齐（全库零挑经）** | **全库大正藏 `T01–T32` `Top-5` 概率 DP** | `1,674` 部经 / `39.35M` 字；`real490` 对齐 **`97.35%`**（`0.145 s/页`）；`HSR50` **`100%`** | 较旧 BM25 提速 `35×` |
| **损伤识别（`Y + YD`）** | **`C4_convnext_t_y_yd` + `V2_D_full` (`YD P5`)** | `HSR50` **`AUC 0.9811 / PR 0.9475 / F1 86.55%`**，有框重损召回 **`99.86%`** | `test21` 因果 `xyd=0` 证实 `YD` 跨碑正增益 `+0.34–0.92 pp` |
| **约束性 VLM 与闭环自检** | **Gate 1 跳过 + Gate 2 交换不变仲裁 + Gate 3 重试** | VLM 耗时从 `11.4 → 7.3 s/页 (-36%)`；Gate 3 重损升级 `52/128`（`S: 77.03→77.42%`） | 无语料场景 `B8` 仍保持 **`+11.33 pp`** |
| **文本编码器压缩（`0.8B-TE v3`）** | **`Qwen3.5-0.8B` 无损全参数保存（`1.59 GB`）** | `HSR50 cos=0.99001`、编码 `2.9×`，**零微调 drop-in `90.19% → 84.56% (-5.63 pp)`** | ❌ **诚实负结果**：模板余弦掩盖单字 token 偏差，重损 `-27.6 pp`；保留 `NoViT` 交替 |

---

## 三、专题实验报告导航（按研究模块组织）

### 1. 阶段总览与里程碑
| 报告 | 覆盖内容 | 关键结论 |
| --- | --- | --- |
| **[1225.md](1225.md)** | **1225 专项总结：端到端成果、分阶段瓶颈、下一阶段训练路线与 Agent 边界** | 完整拆解 `89.16% / 93.05%` SOTA、5 阶段瓶颈、P0/P1/P2 训练清单与 4 项约束 VLM 微调点 |
| **[milestone-2026-12-25-e2e-qwen256.md](milestone-2026-12-25-e2e-qwen256.md)** | 2026-12-25 精简版里程碑快报与双卡 Serve 验收 | 一页速览 `V2 → V3a → V3b` 演进数据与 [stele_serve_ctl.sh](../../scripts/stele_serve_ctl.sh) 运维命令 |
| **[PROGRESS_SUMMARY_2026-12-24.md](PROGRESS_SUMMARY_2026-12-24.md)** | 2026-12-24 跨会话全项目总汇 + [16 页 PPTX / Beamer](../ppt/1224/) | 统合 `YD×DS`、`Qwen2.1`、`GGL` 与早期 `Agent v5–v9.4.2` 全链路资产 |

### 2. 前端定位、几何检测与识字取证（GGL & 方向 B）
| 报告 | 覆盖内容 | 关键结论 |
| --- | --- | --- |
| **[stage3-v5-zero-autohdr.md](stage3-v5-zero-autohdr.md)** | **`Stage3-v5a/v5b` 100% 全开源 SOTA（零 `AutoHDR det/reg`、零 `UniHIR`、零 VLM）** | 受损 **`90.49%`** / 重损 **`79.95%`** / 全页 **`93.40%`**（含跨卷审计说明） |
| **[stage3-v4-hsr50-results.md](stage3-v4-hsr50-results.md)** | `Stage3-v4a / v4b` 全量 `HSR50` 新 SOTA（零 `det_model`、零 `UniHIR`） | 受损 **`89.68%`** / 重损 **`77.42%`** / 全页 **`93.19%`** |
| **[chardet-y-yd-decouple.md](chardet-y-yd-decouple.md)** | `CharDetYYD` `2×2` 脱钩消融（取代 `AutoHDR det_model`） | `D0_Y_base` **`F1=99.85%`**、`sev50=97.61%`、快 **`33.9×`** |
| **[stele3d-ocr-507k-results.md](stele3d-ocr-507k-results.md)** | `Stele3D-OCR 507K` 三臂（取代 `AutoHDR reg_model`）+ 官方 `val2/test21` 基线 | 零卷重叠 `test21 S`: `20.22% →` **`72.06%`**；`HSR50 AURC_dmg -18.2%` |
| **[stele3d-ocr-3d-ablation.md](stele3d-ocr-3d-ablation.md)** | `CrossFont Stele3D-OCR` 跨字体×多打光 2×2 消融 | 多字体+4方位掠射光 **`+9.98 pp`**（重损 `2.44×`） |
| **[dirB-forensic-reading.md](dirB-forensic-reading.md)** | 方向 B 9+1 臂识字消融 + 全库大正藏 `T01–T32` + `HSR50` 全链对拍 | `B8` 无语料 `+11.33 pp`（边缘 `+16.2 pp`）；全库大正藏 `real490 97.35%`；端到端首超 `UniHIR` |
| **[cbeta-retrieval-and-region-v2.md](cbeta-retrieval-and-region-v2.md)** | `CBETA v2` 检索跃升 + `RegionUNetV2` 步数对齐消融与 `xyd=0` 因果验证 | `ENS_AD` 达 `AUC 0.9471 / test21 PR 0.8150`；`V2_B_3600` 零 VLM 难区超 `R0`；坐实 `YD` 跨碑增益 |
| **[orth3d-agent-tools.md](orth3d-agent-tools.md)** | `n=986` 审计 + `28` 臂 / `n=400` 真 `logprob` 3D 工具正交消融（`5,600` 次调用） | 发现 `corr(Y,D)=0.928` 与繁字 FP 陷阱；热图有毒（`-7.7 pp`）；真 `logprob` 提速 `2×` |
| **[character-grounding.md](character-grounding.md)** / **[boxing-and-dgl.md](boxing-and-dgl.md)** | 字格/紧框/损伤框三义拆分与 `AutoHDR det_model` + 弹性网格融合 | 墨迹紧框误差 `~2 px`；`AutoHDR` 重白斑成片漏检需网格与几何热图补齐；`RapidOCR` 竖排失效 |

### 3. 三维物理反演（`YD-Net`）与损伤合成（`DS`）
| 报告 | 覆盖内容 | 关键结论 |
| --- | --- | --- |
| **[te08b-distill-results.md](te08b-distill-results.md)** | `Qwen3.5-0.8B` TE 蒸馏（`v2` 修参 + `v3` 零微调 drop-in 负结果） | `cos=0.990` 但重损 `-27.6 pp`；保留 `NoViT + PinnedSwapper` |
| **[track12d-parametric-renderer.md](track12d-parametric-renderer.md)** | `Track 1.2d` 确定性参数化物理渲染器（`R0–R3`、`R1++`、`512²` 四臂） | **`P3 corrYD=0.6705, eta_edge=0.000, 0.0066/0.55°`**；证伪 MLP/CNN |
| **[r1s-v4-physics-cal.md](r1s-v4-physics-cal.md)** | `R1s-V4` + `DS-V4.2` 连续 FBM 校准 + `H1` 混合因果证明 | `H1` 未见斜裂纹 **`+28.88 pp`**、`UNSEEN_F=57.42%`、`voidAUC=0.9882` |
| **[stele-v71-yd-ds.md](stele-v71-yd-ds.md)** | `YD-Net (15.83M)` × `DS V7.1`（`512²` 原生）完结报告 + `P6` 双种子复现 | `50.87h` 净更新；`real490 obs=0.0292`；`B2 vs A2` `ood` 差 **`8.6×`** |
| **[stele-damage-simulator.md](stele-damage-simulator.md)** | Stele Damage Simulator `v1–v3`（TTF + 2.5D 高度场 `H1 = min(H0, B - S)`） | 32K→128K（`27,440` 字）；只减材不扭曲字形；湿纸闭运算自然复现白斑内黑色残岛 |
| **[stele-v61-kai-v3-training.md](stele-v61-kai-v3-training.md)** / **[stele-v61-cpu.md](stele-v61-cpu.md)** | V6.1 联合训练归档与 `R1s` 物理渲染器数值/反传验证 | `R1s` GPU nuisance 提速 `115×`（`2.19 ms`）；FP32 软闭运算最大误差 `9.85×10⁻⁸` |

### 4. 修复生成器轻量化与配对评测
| 报告 | 覆盖内容 | 关键结论 |
| --- | --- | --- |
| **[qwen192-hsr50-results.md](qwen192-hsr50-results.md)** | `Qwen-Image 192² BF16 r=32` 全量 50 页 `HSR50` 对拍 | `gen=42.39 s/页 (-34.1%)`，受损 **`88.63%`**（超 `UniHIR` `+1.71 pp`） |
| **[qwen21-compression.md](qwen21-compression.md)** | `Qwen-Image-2.1-Turbo` 跳过视觉塔（`NoViT`）+ 纯 BF16 + `256² → 192²` 串行训练 | `V4_skip_vit_zero` 零训 `8/8`、反事实 `4/4`；`gc=0 + compile` 提速 `1.81×`（`6.23 imgs/s`） |
| **[hsr50-bf16.md](hsr50-bf16.md)** | `UniHIR DGL+HSR` 与 `Qwen-Image 512² BF16` 50 页配对基线评测 | 同框 `Qwen 512²` 受损 OCR `88.41%` 超 `UniHIR AR 86.92%`（`+1.49 pp`） |
| **[internvlu-lora-and-std-unet.md](internvlu-lora-and-std-unet.md)** | `InternVL-U (4.3B)` LoRA 与无文本编码器 `STD-UNet v1/v2` 探索 | `InternVL-U` `519.9 s/页` 过慢归档；`STD-UNet v2_pure` 增强 `17×` STD 敏感度但重损仍弱于大模型 |
| **[fphdr-test490.md](fphdr-test490.md)** / **[dgl-joint-repair.md](dgl-joint-repair.md)** | `real490` 490 页真实图批处理运维记录与 `glyph/edit` 裁片视野标定 | 审计 `4` 页 DGL 空掩码（`192` 受损字）；锁定 `INT8→BF16` 精度分界与重损 `1.35×` 行距视野 |

### 5. 早期 VLM Agent 架构探索与经验教训（归档参考）
| 报告 | 覆盖内容 | 关键结论 |
| --- | --- | --- |
| **[frontend-vlm-benchmark.md](frontend-vlm-benchmark.md)** / **[bagel-hsr-tools.md](bagel-hsr-tools.md)** | 前段 VLM 粒度 `G1–G5` 评测与 `BAGEL` 接入工具离线对比 | `G3` 整列 plain 胜 `G2`；检索不可替代；`BAGEL` 文本 HSR（`0.708`）胜于生成图回灌（`0.625`） |
| **[edge-agent-v94-chalk.md](edge-agent-v94-chalk.md)** / **[edge-agent-v9.md](edge-agent-v9.md)** / **[edge-agent-v8.md](edge-agent-v8.md)** | Edge Agent `v8 → v9.4.2` 白斑、跨列桥接与 `steles_test_60` 泛化 | 白斑泄漏 `18/7 → 0/0`；`steles_test_60` 全量 `0` 重叠；网格误差 `-63%` |
| **[agent-tools-tuning.md](agent-tools-tuning.md)** / **[ablations-v6-v7.md](ablations-v6-v7.md)** / **[edge-ooc-rollouts.md](edge-ooc-rollouts.md)** | 位置偏置拆穿、交换不变 `L/R` 验证、`v7` 证据隔离与 OOC 策略 | 拆穿 `A–E` 位置偏置（确立交换不变 `AB/BA` 裁判范式）；证据隔离污染率 `0.0000`；确立“OCR 优先、推断兜底” |
| **[fs138-showdown.md](fs138-showdown.md)** / **[fs159-grid-and-c29.md](fs159-grid-and-c29.md)** | `FS138` 实时 Demo 对照与 `FS159` 弹性 DP / `C29` 落款复盘 | 定位刚性网格 `20–27 px` 漂移根因，恢复 `C29 施主陳國別駕` 6/6 |
