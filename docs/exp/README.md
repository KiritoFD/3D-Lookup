# 实验与探索报告总览

本目录记录了 3D-Lookup 碑刻智能修复与三维取证管线从 **`v5 → v6 → v7 → Edge v9.4.2 → Stele V3-128K → YD-Net × DS V7.1 → Qwen2.1 轻量化 → GGL 几何定位`** 的全部实验报告、消融数据与失败诊断。历史配图位于 `../assets/`，新增专题配图位于 `assets/`，精修演示资产位于 `../ppt/1224/assets/`，均可离线完整浏览。

---

## 实验导航表（按专题与时间倒序）

| 报告 | 核心对象 | 规模 / 配置 | 关键结论 |
| --- | --- | --- | --- |
| **[orth3d-agent-tools.md](orth3d-agent-tools.md)** | **GGL Agent 3D 工具正交消融（`n=986` 审计 + `28` 臂 / `n=400` 真 `logprob` 复现）** | **`3090 fphdr-q27` 4 并发；`manifest_200` + 零重叠 `manifest_200_rep`；`5,600` 次零错调用** | **发现 `corr(Y,D)=0.928` 与繁字 FP 陷阱；热图有毒（`-7.7pp` `p<0.001`）；真 `logprob` 消除双峰坍缩提速 2×；`det+R0+R5` 达 `AUC=0.7840 (+6.8pp)` 严格显著** |
| **[PROGRESS_SUMMARY_2026-12-24.md](PROGRESS_SUMMARY_2026-12-24.md)** | **项目总汇（2026-12-24）+ 16 页精修 PPTX / LaTeX** | **[`docs/ppt/1224/`](../ppt/1224/)（16 页 PPTX + Beamer `.tex` + 60 份配图资产）** | **统合 4 大研究主线与全部跨会话已验证结果、运行中任务与失败诊断；含 `YD×DS`、`Qwen2.1`、`real490/HSR50`、`GGL` 与 `VLM/Edge v9.4.2/BAGEL` 全链路数据** |
| **[qwen21-compression.md](qwen21-compression.md)** | **Qwen-Image-2.1-Turbo 轻量化（跳过视觉塔 + 纯 `BF16` + `256²→192²` 4ep 训练）** | **`Qwen3-VL-NoViT` (`15.14 GB`) / `Qwen3.5-0.8B` (`1.77 GB`)；`gc=0 + block.compile` (`bs=2×16=32`)；`128K` V3** | **`V4_skip_vit_zero` 零训 `8/8`、反事实 `4/4`；纯 `BF16` 快于 `INT8 W8A16`（`+1–6%`）；`gc=0 + compile` 提速 `1.81×`（`3.45→6.23 imgs/s`，`4.56 h/ep`）；释放 `134 GB` 后串行训练 `256²→192²`** |
| **[internvlu-lora-and-std-unet.md](internvlu-lora-and-std-unet.md)** | **128K Stele V3、`InternVL-U (4.3B)` LoRA 与无 TE `STD-UNet` v1/v2 支线** | **128K（`27,440` 字，`12` 位置模式，`61 GB`）；`InternVL-U` `r=64` `@13K`；`S1 v1 22K` / `v2_pure 16K`** | **`InternVL-U` `15/16` 对但 `519.9 s/页`（归档为 `B0`）；`S1 v1` `0.47 s/页` 但忽略 STD；`v2_pure`（`46.97M`, `CrossAttn2d`）增强 `17×` STD 利用，确立双模型路由与教师蒸馏路线** |
| **[stele-v71-yd-ds.md](stele-v71-yd-ds.md)** | **YD-Net × DS V7.1（`512×512` 原生整片 `YD` + 独立 `256` 单字 `DS` 校准）** | **`YD-Net 15.83M`（`608/512`, `scales=[3,9,17]`, `s12/r6`）+ `ImageCritic 1.27M`；`real_full_fphdr` `<=3×`；`64h` 串行** | **`B vs A` 坐实配对几何必要性（`ood` 差 `9×`，`pure_ink_spot` 差 `51×`）；`P2` 因 `Critic AUC=1.0` 安全回退 `DS0`；`P5@8,428` 达 **`v3=0.0546/1.58°`、`ood=0.0493/1.48°`、`real_obs=0.0146`** |
| **[fphdr-test490.md](fphdr-test490.md)** | **FPHDR `real490` 真实图批处理运行记录与交接协议** | **`490` 页真实图；`serial_gpu0` 调度 + 第 `178` 页起切换原生 `BF16` Transformer** | **完整记录 `tmux` 运维、断点续跑、`INT8→BF16` 精度分界与 `4` 页 DGL 空掩码（`192` 受损字）审计** |
| **[stele-v61-kai-v3-training.md](stele-v61-kai-v3-training.md)** | **Stele V6.1 联合训练归档（SimKai SW=1 + 全量 FPHDR）** | **`Inverse 31.12M` + `Damage 0.55M` + 冻结 `R1s`；`real_full_fphdr` `1,174` 页** | **沉淀 `R1s` GPU nuisance `115×` 提速与全量零泄漏 `real_full_fphdr`（`46.1×` 旧库）；旧双优化器归档供回溯，基线 `E_mae=0.0803 / 2.01°`** |
| **[stele-v61-cpu.md](stele-v61-cpu.md)** | **Stele V6.1 CPU 物理参考、多核压测与 `A0` 完好域诊断** | **双路 EPYC `32` 进程 `235.23` 场景/s；FP32 软闭运算最大误差 `9.85×10⁻⁸`** | **验证 `R1s` 数值与反传精度；记录 `A0` 基线（`IID 0.3644`）及完好域判别器 `AUC=0.974` 的域差诊断** |
| **[STELE_V6_1_4090_EXPERIMENT_PLAN.md](STELE_V6_1_4090_EXPERIMENT_PLAN.md)** | **V6.1 4090 单卡实验计划与门控设计** | **`P0–P3` 预算、离线评估指标与停止门控** | **为后续 V7.1 串行门控架构提供设计蓝本** |
| **[stele-damage-simulator.md](stele-damage-simulator.md)** | **Stele Damage Simulator v1–v3（TTF 标准字 + 真实损伤特征 + 2.5D 高度场）** | **32K→128K；`1,142` 真实纹理块 + `3,182` HDR28K 损伤形状；`H1 = min(H0, B - S)`** | **只减材不扭曲字形；湿纸闭运算自然涌现白斑内黑色残岛（残岛 `11.4` vs 真实 `12.1`）；校验 `0` 错误 `0` 泄漏** |
| **[dgl-joint-repair.md](dgl-joint-repair.md)** | **DGL 单字定位、单字纵轴校框与图像损伤分档** | **`FS159` 117 槽重算、单字 Y 轴双序复核与视野字号诊断** | **明确 `grid_glyph_bbox` / `glyph_bbox` / `edit_bbox` 分工；重度裁片视野收敛至 `1.35×` 行距（`72px`）解决字号偏大** |
| **[character-grounding.md](character-grounding.md)** | **Character Grounding 阶段（框识别重构与 AutoHDR 接入）** | **新 schema + AutoHDR `det_model`（`~1.5s/页`）+ 中心融合参数搜索** | **中心融合误差 `0.033–0.034` 字间距、覆盖 `≥0.99`；AutoHDR 在重白斑区成片漏检（视觉子集 `R=0.655`），与晶格融合 `A6` 补回至 `1.00`** |
| **[boxing-and-dgl.md](boxing-and-dgl.md)** | **打框（框识别）专题：格框 / 紧框 / 损伤框三义对比** | **晶格格框 / 墨迹紧框 / DGL 损伤框 / RapidOCR 同口径实测** | **墨迹紧框中心误差 `~2px`（`R=0.991–0.996`）为当前最优；DGL 为损伤定位器（`R=0.723/0.907`）；RapidOCR 竖排失效（`0.11–0.26`）** |
| **[frontend-vlm-benchmark.md](frontend-vlm-benchmark.md)** | **前段 VLM 公平评测、读取粒度 `G1–G5` 与贡献归因** | **同网格四变体×双页 + Q27 整链消融 + 去搜索工具消融 + HSR 原生 + ROI 编辑试点** | **完整 Agent ACC **`0.9911 / 1.0000`**；`G3` 整列 plain 胜 `G2` 半列 `+4.5/+3.1 pp`；去搜索后弹性网格 `+8/+4` 字且空白拒识 `11/11` vs 刚性 `3/11`** |
| **[bagel-hsr-tools.md](bagel-hsr-tools.md)** | **HSR 版 BAGEL 接入 Agent 工具离线对比** | **Arm A 整页 / B 整列 / C 单格 5 臂 / D 交换裁判 / E2 文本 vs 生成图循环** | **`caption_only` 命中 `6/59` vs 原生 `41/59`；交换裁判 `0/3`（Qwen27 `8/8`）；HSR 文本循环 `0.625→0.708` 胜于生成图回灌（`0.625`）与证据注入（`0.458`）** |
| **[edge-agent-v94-chalk.md](edge-agent-v94-chalk.md)** | **Edge Agent v9.4 / v9.4.1 / v9.4.2 白斑与边缘攻坚** | **全页白斑/掩码审计 + `v9.4a→d` 实机 + `steles_test_60` 全量 60 张复验** | **未提交高白斑泄漏 **`18/7 → 0/0`**；跨列桥接恢复 `C27+C28`（`434→447/459`）；`steles_test_60` 全量 `0` 重叠、最大行高比 `1.011`；`28/28` 单测全过** |
| **[edge-agent-v9.md](edge-agent-v9.md)** | **Edge Agent v9/v9.3 目视驱动结构攻坚** | **6 个真实缺陷 + `v9.0→v9.3` 解耦实机 + 30/50 步对照** | **修复 `FS159 C16_R16 釋`、`C27` 尾段、`C28` 假「佛告」及 `FS138 C01 二`；双页全重叠 `0`、`0` 简体** |
| **[agent-tools-tuning.md](agent-tools-tuning.md)** | **局部放大与自调框工具看图调优** | **双端 Round-1/2 + 交换不变 `L/R` 验证** | **拆穿 `A–E` 位置偏置；`L/R` 交换验证 `qwen27` 达 **`8/8 = 100%`**；`zoom 3×` 达 `5/6` 精确且 `2/2` 原生拒斑** |
| **[edge-agent-v8.md](edge-agent-v8.md)** | **Edge Agent v8 通用边缘升级** | **`14` 单测 + `8` 扰动×`2` 臂实机 + `100` 边缘条带 + `Full AR`** | **`FS159` 网格误差 `22.92→8.45 px (-63%)`，角色分类 `16/16=100%`** |
| [fs138-showdown.md](fs138-showdown.md) | `FS138`（卷六叶二）实时 Demo 对照 | 2×2 标注对比、三联高清纵排 | 实时 Demo `216.43s`、`105` 框，追平离线 2×2 原版 |
| [fs159-grid-and-c29.md](fs159-grid-and-c29.md) | `FS159`（卷九叶二）网格偏移与 `C29` 落款 | 5 轮演进对照 | 弹性 DP 纠偏 `20–27 px` 漂移，`_gutter_tick_strip` 恢复 `C29 施主陳國別駕` 6/6 |
| [ablations-v6-v7.md](ablations-v6-v7.md) | Agent `v6` / `v7` 大规模消融 | `1,200` 对齐 + `800` 字形 + `120` 注入 + `564` 重放 | 证据隔离污染率 `0.0000`；`ambig_40` 达 `1.0000`；`DGL s=20/30` `IoU 0.977–0.991` |
| [edge-ooc-rollouts.md](edge-ooc-rollouts.md) | 边缘 OOC 策略迭代 | `S1–S5` + `W2` 实测 | 确立 **“OCR 优先、推断兜底”** 铁律与 `C01/C29` 确定性分流 |
| **[PROGRESS_SUMMARY_2026-12-24.md](PROGRESS_SUMMARY_2026-12-24.md)** | **项目总汇（2026-12-24）+ 12 页 PPTX / LaTeX** | **[`docs/ppt/1224/`](../ppt/1224/)（PPTX + Beamer `.tex` + PDF + `assets/`）** | **统合全部跨会话进展、运行中任务与失败诊断；含极简版 `YD/DS` 架构图（`YD`=灰度+深度、`DS`=Destruction Simulator）** |
| **[qwen21-compression.md](qwen21-compression.md)** | **Qwen-Image-2.1-Turbo 轻量化（跳过视觉塔 + 纯 `BF16` + `256²→192²` 4ep 训练）** | **`Qwen3-VL-NoViT` (`15.14 GB`) / `Qwen3.5-0.8B` (`1.77 GB`)；`gc=0 + block.compile` (`bs=2×16=32`, 持久化缓存)；`128K` V3** | **`V4_skip_vit_zero` 零训 `8/8`、反事实 `4/4`；纯 `BF16` 优于 `INT8 W8A16`（`+1–6%`）；`gc=0 + compile` 提速 `1.81×`（`3.45→6.23 imgs/s`，`4.56 h/ep`）；已清理废弃缓存释放 `134 GB` 并串行启动 `256²→192²`** |
| **[internvlu-lora-and-std-unet.md](internvlu-lora-and-std-unet.md)** | **128K Stele V3 数据集、`InternVL-U (4.3B)` LoRA 与无 TE `STD-UNet` 支线** | **128K（`27,440` 字，`12` 位置模式，`61 GB`）；`InternVL-U` `r=64` `@13K`；`S1 v1 22K` / `v2_pure 16K`** | **`InternVL-U` `15/16` 对但 `519.9 s/页` 慢于 Qwen2.1（归档）；`S1 v1` `0.47 s` 但忽略 STD；`v2_pure` 增强 `17×` STD 利用仍弱于大模型重损生成** |
| **[fphdr-test490.md](fphdr-test490.md)** | **FPHDR `test490` 真实图批处理运行记录** | **`490` 页真实图；`serial_gpu0` 调度 + 第 178 页起切换原生 `BF16` Transformer** | **完整记录 `tmux` 运维、进度检查、断点续跑与 `INT8→BF16` 精度分界** |
| **[stele-v71-yd-ds.md](stele-v71-yd-ds.md)** | **YD-Net × DS V7.1（`512×512` 原生整片 `YD` + 独立 `256` 单字 `DS` 校准）** | **`YD-Net 15.83M`（`608/512`, `scales=[3,9,17]`, `s12/r6`, `36` worker）+ `ImageCritic 1.27M`；`real_full_fphdr` `<=3×`（`42/51/7`），`90%` 损伤合成；`64h` 串行 / `48h` 净更新** | **`B vs A` 坐实配对几何必要性（`ood`: `0.0516` vs `0.4663`，`pure_ink_spot`: `0.0076` vs `0.3873`）；`P2` 因 `Critic AUC=1.0` 饱和安全回退 `DS0`；`B-cont@28,076` 单调达 `v3=0.0557/1.61°`、`ood=0.0501/1.52°`、`real_obs=0.0162`** |
| **[stele-damage-simulator.md](stele-damage-simulator.md)** | **Stele Damage Simulator v1（TTF 标准字 + 真实损伤特征 + 2.5D 高度场）** | **32,000 样本（25.6k/3.2k/3.2k；75% 128 + 25% 256；10/60/30 单/复合/完好）+ 1,142 真实纹理块 + 3,182 HDR28K 损伤形状 + 四维标签（类型/位置/深度/程度）** | **字形只用标准正立 TTF，不做扭曲；损伤叠加在二维与 2.5D 高度场上（`H=B-D`）；产出 clean/damaged/masks/height/normal/4 向掠射光/参考字；校验 0 错误 0 泄漏；HDR28K 只作损伤特征来源** |
| **[character-grounding.md](character-grounding.md)** | **Character Grounding 阶段（框识别重构）** | **任务重定义（P0 绑定/中心）+ AutoHDR 检测器尝试 + 中心融合参数搜索** | **新 schema 已落地（anchor/glyph/context/damage/conf）；融合默认参数即达最优邻域（中心误差 0.033 字间距、覆盖 0.99、尺寸比 1.21 vs 格框 1.32–1.47）；AutoHDR 权重仅百度网盘受阻、YOLO 包下载停滞——阻塞项与解除条件见报告 §2/§4** |
| **[boxing-and-dgl.md](boxing-and-dgl.md)** | **打框（框识别）专题：DGL vs 晶格/紧框 vs 专用检测器** | **格框/紧框/损伤框三义拆分 + DGL/RapidOCR/墨迹紧框同口径实测** | **DGL 是损伤定位器（损伤召回 0.72/0.91、中心误差 6.5px）；我们的晶格+墨迹紧框中心误差 ~2px 为当前最优打框；RapidOCR 竖排合并不可用；YOLO 微调缺数据且包下载受阻——困难在晶格先验成立域、紧框歧义与评估同源陷阱** |
| **[frontend-vlm-benchmark.md](frontend-vlm-benchmark.md)** | **前段 VLM 公平评测与贡献归因** | **同网格四变体×双页（ACC全图/Blank空白）+ Q27 整链消融 + 去搜索逐工具消融 + HSR 原生双场景 + 打框专用模型与 ROI 试点** | **完整 Agent ACC `0.991/1.000`；去搜索后逐工具：局部复核 Δ0、列框自调 0 触发、弹性网格 +8/+4 字且空白拒识 11/11 vs 刚性 3/11（搜索不可替代）；打框：墨迹紧框中心误差 ~2px 为当前可用专用框，RapidOCR 逐列召回仅 0.42–0.49 不可用** |
| **[bagel-hsr-tools.md](bagel-hsr-tools.md)** | **HSR 版 BAGEL + Agent 工具离线对比** | **A 整页草稿 / B 整列 / C 单格 5 臂 / D 交换裁判 / E2 文本 vs 生成图循环（±证据）** | **纯 `caption_only` 草稿命中 `6/59` vs 原生管线 `41/59`；单格候选真实双选仅 `2/7`、上下文臂 `0/12`、交换裁判格式全灭（Qwen27 为 `8/8`）；HSR 文本循环 `0.625→0.708` 平台、生成图回灌回落 `0.625`、证据注入有害 `0.458`——结论：BAGEL 只宜留在原生管线，工具裁判继续用通用 VLM + 确定性门控** |
| **[edge-agent-v94-chalk.md](edge-agent-v94-chalk.md)** | **Edge Agent v9.4 白斑与边缘攻坚** | **全页白斑/掩码审计 + `v9.4a→d` 实机 + `steles_test_60` 泛化** | **未提交高白斑泄漏 `18/7 → 0/0`；`FS159` `C15` 行高 `67→60px`、跨列尾段桥接恢复 `C27+C28`（`434→447/459`）、`C29 施主陳國別駕` 6/6；`FS138` `C01` `觀佛三昧海經六 二`、`458/459`；双页全重叠 `0`、简体 `0`** |
| **[edge-agent-v9.md](edge-agent-v9.md)** | **Edge Agent v9/v9.3 目视驱动结构攻坚** | **6 个真实缺陷 + `v9.0→v9.3` 解耦实机 + 30/50 步对照** | **`FS159` `C16_R16 釋` 重锚、`C27` 完整恢复 `說於往昔本生因緣唯`、`C28` 清除假「佛告」；`FS138` `C01` 补回孤立叶号 `二`（`觀佛三昧海經六 二`）；双页含 OOC 全页重叠 `0`、`0` 简体/`0` 误改** |
| **[agent-tools-tuning.md](agent-tools-tuning.md)** | **局部放大与自调框工具看图调优** | **双端 Round-1/2 + 轨迹诊断 + 交换不变 `L/R` 验证** | **拆穿 `A–E` 位置偏置（`qwen4` 全选 `E`、`qwen27` 全选 `C`）；`L/R` 交换验证 `qwen27` 达 **`8/8 = 100%`**；`zoom 3×` 降对比度达 `5/6` 精确且 `2/2` 原生拒斑** |
| **[edge-agent-v8.md](edge-agent-v8.md)** | **Edge Agent v8 通用边缘升级** | **14** 单测 + **8** 扰动×**2** 臂实机 `Qwen4` + **100** 边缘正文条带 + 双拓片 `Full AR 2048×50` | **`FS159` 网格误差 `22.92→8.45 px (-63%)`，`C29` 误差 `9.08→7.19 px / IoU 0.6763`；角色分类 `16/16=100%`；`FS138` **`162.52s`** 对齐 `812.6`、标题+双段落款满分** |
| [fs138-showdown.md](fs138-showdown.md) | `FS138`（卷六叶二） | 2×2 标注对比、三联高清纵排、原版 `true_restore` vs 实时 Demo `#3f6cee6a89` | 实时 Demo **`216.43s`、`105` 框**，完全追平离线 2×2 原版（`107` 框）；`C01` 防劫持生效、`0` 迷你框、`0` 简体泄漏 |
| [fs159-grid-and-c29.md](fs159-grid-and-c29.md) | `FS159`（卷九叶二） | 5 轮演进对照（`#77d961dd29` → `#82f3784abe` → `#3fd8bed3af` → `#2ee0e3f615` → `#80b2bcc57d`） | 定位刚性网格偏右 **`20–27 px`** 根因；弹性 DP + `_gutter_tick_strip` 后 **`214.93s`、`130` 框**，`C27` `17/17` 一次盲读全对，`C29 施主陳國別駕` 正压原字中心 |
| [ablations-v6-v7.md](ablations-v6-v7.md) | Agent `v6` / `v7` 大规模消融 | `v6` 5 组 P0/P1；`v7` **1,200** 对齐 + **800** 字形 + **14** 损伤页 + **120** 注入 + **39** rollout + **564** 重放 + **9** `Full AR` | 证实 DGL Role 1/2/3 因果价值与暗底缺笔盲区；`v7` 对齐 `ambig_40` 达 **`1.0000`**；证据隔离使 `visual_char` 污染率归零（`0.0%`）；`G2/G3/G4` 明确分工 |
| [edge-ooc-rollouts.md](edge-ooc-rollouts.md) | 边缘 OOC 策略迭代 | `S1–S5` + `W2` 实测（`title` vs `colophon`） | 明确 **“OCR 优先、推断兜底”** 铁律；严防上下文投毒（如 `釋迦迦尼`、`施主陳國明`）；`C01` 与 `C29` 必须确定性分流 |

---

## 一页纸核心数字速查（2026-12-24 统合版）

| 里程碑 | 关键指标 |
| --- | --- |
| **Stele V3-128K + `real_full_fphdr` + `R1s`** | `128,000` 合成（`27,440` 字，`86.3×`）· `1,174` 真实页（`590,316` 框，`real490` 零重叠）· GPU nuisance **`115×`** 提速（`2.19 ms`） |
| **`YD-Net (15.83M) × DS V7.1`（`512²` 原生）** | `P1-B` vs `P1-A`：`ood` 误差 **`9×`**（`0.0516` vs `0.4663`），`pure_ink_spot` **`51×`**（`0.0076` vs `0.3873`）；`P5@8,428` 达 **`v3 0.0546/1.58°` · `ood 0.0493/1.48°`** |
| **`Qwen-Image-2.1-Turbo` 轻量化与 `BF16` 训练** | `V4_skip_vit_zero` 零训跳过 27 层视觉塔（`8/8`、CF `4/4`）；`compile + gc=0` 提速 **`1.81×`**（`6.23 imgs/s`）；`256²@step 2400` `val_fm_mse 0.1127→0.0657` |
| **并行生成基线（`InternVL-U` / `STD-UNet`）** | `InternVL-U 13K` `15/16` 对 / `519.9 s/页`；`S1 22K` `0.47 s/页`（盲去噪）；`v2_pure 16K` `0.67 s/页`（STD 敏感度 **`+17×`**、`SEV ok-zero +4.09 dB`） |
| **`FPHDR real490`（490 页）& `HSR50`** | `real490`：`P=94.73% · R=63.07% · F1=75.72% · Acc=59.74%`（漏检 `97.47%` 在轻中损筛选）；`HSR50` 前 3 页 HSR `F1=86.32%`，首页 `Qwen BF16 30/35 (85.3s)` 追平原版 AR（`114.9s`） |
| **GGL：`TinyRegionUNet` + Agent v7 + 3D 转台** | `TinyRegionUNet 0.71M`（`<15 ms/页`, `0/112` 空掩码）集成 **`AUC=0.9356 / PR=0.8784`**；`T1` 锚点 `test FP_r 0.56→0.00`；`T6` 疑难 `+21.3 pp`；`R3 v2` 陶土 3D **`96.7%` FP 拒识** |
| **前段 VLM 评测 & Edge Agent v9.4.2** | 完整 Agent `0.9911 / 1.0000`；`G3` 整列 plain `0.9174 / 0.9432`（`~20s`）；`v9.4.2` 白斑泄漏 **`18/7 → 0/0`**、`steles_test_60` **`0` 重叠**；BAGEL 文本 HSR（`0.708`）胜于生成图回灌（`0.625`） |
| **`3090` 双常驻与 `v7` 证据隔离** | `Qwen3.8-27B` 4-way 总解码 **`93.08 t/s`**；`Qwen4-35B` 4 并发提速 `4–5.5×`；`v7` 120 组错误注入污染率 **`0.0000`** |
