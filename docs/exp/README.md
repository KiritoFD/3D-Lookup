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

## 二、核心数字总表（截至 2026-12-25）

| 维度 | 当前最优方案 | 核心实测指标 | 对比基线 |
| --- | --- | --- | --- |
| **端到端全链（零 `UniHIR`）** | **`Stage3-v3b` + `Qwen 256² BF16 NoViT`** | `HSR50` 受损 **`89.16%`** / 全页 **`93.05%`** / 完好 **`94.10%`**（`~86.3 s/页`） | 超 `UniHIR` 原生（`86.92% / 92.17% @ 355.5 s`）**`+2.24 pp`、快 `4.1×`** |
| **零 VLM 高速档** | **`Stage3-v2 Fast` + `Qwen 256² NoViT`** | 受损 **`88.45%`** / 全页 **`92.87%`**（`~68.0 s/页`，0 VLM） | 超 `UniHIR` 原生 **`+1.53 pp`、快 `5.2×`**，超 `Qwen 512²`（`88.41%`） |
| **生成端同框控变** | **`Qwen 256² BF16 NoViT` (`ep04`)** | 同 `4,109` HSR 框受损 **`88.77%`**（`56.4 s/页`，峰值 `15.83 GB`） | 比 `Qwen 512²`（`88.41% @ 224.4s`）**`+0.36 pp`、快 `4.0×`**；比 `AR` 快 `2.0×` |
| **损伤识别（`Y + YD`）** | **`C4_convnext_t_y_yd` + `V2_D_full` (`YD P5`)** | `HSR50` **`AUC 0.9811 / PR 0.9475 / F1 86.55%`**，有框重损召回 **`99.86%`** | `test21` 因果 `xyd=0` 证实 `YD` 跨碑正增益 `+0.34–0.92 pp` |
| **文献对齐（全库零挑经）** | **全库大正藏 `T01–T32` `Top-5` 概率 DP** | `1,674` 部经 / `39.35M` 字；`real490` 对齐 **`97.35%`**（`0.145 s/页`）；`HSR50` **`100%`** | 较旧 BM25 提速 `35×`，覆盖格修后 OCR 达 **`91.83%`** |
| **约束性 VLM 与闭环自检** | **Gate 1 跳过 + Gate 2 交换不变仲裁 + Gate 3 重试** | VLM 耗时从 `11.4 → 7.3 s/页 (-36%)` 反增 `+0.29 pp`；Gate 3 重损 **`+1.20 pp`** | 无语料场景 `B8` 仍保持 **`+11.33 pp`**（未对齐边缘 **`+16.2 pp`**） |
| **物理反演与合成数据** | **`YD-Net V7.1` (`15.83M`) + `DS V3-128K`** | `P5 final_refine @125.2K` 稳态 `r_obs=0.011`；`B vs A` 坐实配对监督（`ood 9×`） | `R1s` GPU 渲染提速 `115×`；湿纸闭运算自然复现残岛（`11.4 vs 12.1`） |
| **实机双卡 Serve** | **`GPU 1` 常驻 + `GPU 0` 零拷贝交替** | `4094` `127.0.0.1:18256` 实测 **`56.8–61.2 s/页`**，四次交替仅 **`2.06 s`** | 零 OOM、零显存泄漏、`GPU 2/3` 长训零干扰 |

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
| **[dirB-forensic-reading.md](dirB-forensic-reading.md)** | 方向 B 9+1 臂识字消融 + 全库大正藏 `T01–T32` + `HSR50` 全链对拍 | `B8` 无语料 `+11.33 pp`（边缘 `+16.2 pp`）；全库大正藏 `real490 97.35%`；端到端首超 `UniHIR` |
| **[cbeta-retrieval-and-region-v2.md](cbeta-retrieval-and-region-v2.md)** | `CBETA v2` 检索跃升 + `RegionUNetV2` 步数对齐消融与 `xyd=0` 因果验证 | `ENS_AD` 达 `AUC 0.9471 / test21 PR 0.8150`；`V2_B_3600` 零 VLM 难区超 `R0`；坐实 `YD` 跨碑增益 |
| **[orth3d-agent-tools.md](orth3d-agent-tools.md)** | `n=986` 审计 + `28` 臂 / `n=400` 真 `logprob` 3D 工具正交消融（`5,600` 次调用） | 发现 `corr(Y,D)=0.928` 与繁字 FP 陷阱；热图有毒（`-7.7 pp`）；真 `logprob` 提速 `2×` |
| **[character-grounding.md](character-grounding.md)** / **[boxing-and-dgl.md](boxing-and-dgl.md)** | 字格/紧框/损伤框三义拆分与 `AutoHDR det_model` + 弹性网格融合 | 墨迹紧框误差 `~2 px`；`AutoHDR` 重白斑成片漏检需网格与几何热图补齐；`RapidOCR` 竖排失效 |

### 3. 三维物理反演（`YD-Net`）与损伤合成（`DS`）
| 报告 | 覆盖内容 | 关键结论 |
| --- | --- | --- |
| **[stele-v71-yd-ds.md](stele-v71-yd-ds.md)** | `YD-Net (15.83M)` × `DS V7.1`（`512²` 原生 + `real_full_fphdr`）64h 串行训练 | `P1-B vs A` 坐实配对几何必要性（`ood` 差 `9×`，`pure_ink_spot` 差 `51×`）；`P5` 达 `ood 0.0487 / 1.46°` |
| **[stele-damage-simulator.md](stele-damage-simulator.md)** | Stele Damage Simulator `v1–v3`（TTF + 2.5D 高度场 `H1 = min(H0, B - S)`） | 32K→128K（`27,440` 字）；只减材不扭曲字形；湿纸闭运算自然复现白斑内黑色残岛 |
| **[stele-v61-kai-v3-training.md](stele-v61-kai-v3-training.md)** / **[stele-v61-cpu.md](stele-v61-cpu.md)** | V6.1 联合训练归档与 `R1s` 物理渲染器数值/反传验证 | `R1s` GPU nuisance 提速 `115×`（`2.19 ms`）；FP32 软闭运算最大误差 `9.85×10⁻⁸` |

### 4. 修复生成器轻量化与配对评测
| 报告 | 覆盖内容 | 关键结论 |
| --- | --- | --- |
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
