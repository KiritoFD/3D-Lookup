# 3D-Lookup · 碑刻智能修复与三维取证文档中心

本目录已按 **`/ppt`、`/exp`、`/agents`、`/vlm`、`/deploy`、`/assets`** 建立树状文档结构，并保证**完全自举**（核心实验配图均已汇总至 `docs/assets/`、`docs/exp/assets/` 与 `docs/ppt/1224/assets/`，全部采用相对路径引用，无外部本地路径依赖）。

> **2026-12-24 统合总汇与 16 页精修演示**：
> - 全项目文字总汇：[exp/PROGRESS_SUMMARY_2026-12-24.md](exp/PROGRESS_SUMMARY_2026-12-24.md)
> - 16 页精修扩充 PPT / Beamer 源码：[ppt/1224/README.md](ppt/1224/README.md) · [`stele_damage_data_construction.pptx`](ppt/1224/stele_damage_data_construction.pptx) · [`stele_progress_1224.tex`](ppt/1224/stele_progress_1224.tex)
> - 新版交互展示前端：仓库根目录运行 `npm run dev`（端口 `3000`），涵盖 **总览 · 16 页精修演示 · 6 大实验数据工作台 · 文档中心 · 3D 碑刻台**

---

## 目录树

```text
docs/
├── README.md                              # 本文档：总览门户与导航
├── ppt/                                   # 演示文稿与自包含配图资产
│   └── 1224/
│       ├── README.md                      #   16 页精修演示目录说明与重生成命令
│       ├── stele_damage_data_construction.pptx  # 16 页 PowerPoint（精修扩充版）
│       ├── stele_progress_1224.tex        #   对应 16 页 LaTeX Beamer 源码
│       └── assets/                        #   60 份自包含高清配图资产
├── exp/                                   # 全部实验报告、消融与运行日志
│   ├── README.md                          #   实验总表与一页纸核心指标速查
│   ├── PROGRESS_SUMMARY_2026-12-24.md     #   2026-12-24 全项目进展总汇
│   ├── stele-damage-simulator.md          #   Stele Damage Simulator v1–v3 物理仿真（32K→128K）
│   ├── stele-v61-cpu.md                   #   V6.1 CPU 物理参考与多核压测记录
│   ├── stele-v61-kai-v3-training.md       #   V6.1 SimKai SW=1 + 全量 FPHDR 联合训练归档
│   ├── STELE_V6_1_4090_EXPERIMENT_PLAN.md #   V6.1 4090 实验设计与门控方案
│   ├── stele-v71-yd-ds.md                 #   YD-Net (15.83M) × DS V7.1（512² 整片深度反演）
│   ├── qwen21-compression.md              #   Qwen-Image-2.1-Turbo 轻量化（跳过视觉塔 + 纯 BF16 + 256²→192²）
│   ├── internvlu-lora-and-std-unet.md     #   128K Stele V3 + InternVL-U (4.3B) + STD-UNet v1/v2
│   ├── fphdr-test490.md                   #   FPHDR real490 批处理调度与 INT8→BF16 精度分界
│   ├── frontend-vlm-benchmark.md          #   前段 VLM 公平评测、读取粒度 G1–G5 与整链消融
│   ├── boxing-and-dgl.md                  #   打框三义（格框/紧框/损伤框）与 DGL/RapidOCR/墨迹紧框
│   ├── character-grounding.md             #   Character Grounding 任务重定义、AutoHDR 与中心融合
│   ├── dgl-joint-repair.md                #   DGL 单字定位、纵轴校框与图像损伤分档
│   ├── edge-agent-v94-chalk.md            #   Edge Agent v9.4/v9.4.2 白斑抗干扰网格、零泄漏掩码与跨列桥接
│   ├── bagel-hsr-tools.md                 #   HSR 版 BAGEL 接入工具离线对比（纯文本 vs 生成图回灌）
│   ├── edge-agent-v9.md                   #   Edge Agent v9/v9.3 目视驱动结构攻坚与终版三联验收
│   ├── agent-tools-tuning.md              #   局部放大与自调框工具看图调优与 L/R 交换裁判
│   ├── edge-agent-v8.md                   #   Edge Agent v8 通用边缘升级与全量实机报告
│   ├── edge-ooc-rollouts.md               #   边缘 OOC S1–S6 策略迭代与去毒结论
│   ├── ablations-v6-v7.md                 #   Agent v6/v7 大规模消融（DGL/SW/字形库/A2–A7）
│   ├── fs138-showdown.md                  #   FS138（卷六）2×2 标注对比与实时 Demo 验收
│   ├── fs159-grid-and-c29.md              #   FS159（卷九）网格偏移诊断、弹性吸附与 C29 落款
│   └── assets/                            #   新增专题配图（YD-DS 架构图、Qwen21、InternVL-U、STD-UNet、GGL）
├── agents/                                # Agent 架构、网格定位、对齐与证据隔离
│   ├── README.md                          #   v5 → v6 → v7 → v9.4 演进路线与核心结论
│   ├── grid-and-alignment.md              #   弹性 DP 网格吸附、Agent 调框工具、半全局锚点对齐
│   ├── evidence-and-ooc.md                #   DGL 三作用门控、四通道证据隔离、边缘 OOC 与 OCR 优先
│   └── glyph-bank-and-scheduler.md        #   同碑字形库 G0–G4 与不确定性驱动调度器
├── vlm/                                   # VLM 选型、实测对比与 Prompt 设计
│   ├── README.md                          #   3090 Qwen4-35B-A3B vs 4094 Qwen3.8-27B 实测对比
│   └── prompts-and-pitfalls.md            #   Plain / 半列 / Gutter-tick Prompt、JSON 容错、顺从翻转
├── deploy/                                # 双机部署、运维与排障手册
│   ├── README.md                          #   4094 + 3090 拓扑、端口映射、GPU 红线
│   ├── qwen4-3090.md                      #   3090 FreeToken Qwen4-35B-A3B 调优（12GiB MoE + 4 并发）
│   └── demo-server-4094.md                #   4094 Demo 服务启动、SSE 协议、前端 CSS 与常见故障
├── assets/                                # 历史与边缘 Agent 自举图片资产（fs138 / fs159 / demo / exp / stele_sim）
│
# 既有专题与历史档案（保留原路径兼容旧链接）
├── agent/                                 # 早期 Active Mesh Evidence Agent 档案
├── env/                                   # 3090 环境搭建历史记录
├── qwen/                                  # Qwen 早期选型与部署日志
├── research/                              # 书法去噪研究与 CSV/图表
└── experiments/                           # 早期三维浮雕与元谧墓志 JSON 实验记录
```

---

## 核心结论速查（截至 2026-12-24 23:05 CST）

| 专题方向 | 关键实测结论 | 入口 |
| --- | --- | --- |
| **仿真数据与可微渲染** | **Stele V3-128K**（`27,440` 字，扩充 `86.3×`，`12` 种损伤模式，`max_leak == 0.0`）+ **`real_full_fphdr`**（`1,174` 页、`590,316` 框，`real490` 零泄漏）+ **`R1s`** GPU nuisance 提速 **`115×`**（`252 → 2.19 ms`） | [exp/PROGRESS_SUMMARY_2026-12-24.md](exp/PROGRESS_SUMMARY_2026-12-24.md) · [exp/stele-damage-simulator.md](exp/stele-damage-simulator.md) |
| **YD-Net × DS V7.1** | `512²` 原生整片深度反演（`15.83M`）：`P1-B` 较纯真实 `P1-A` 降低 `ood` 误差 **`9×`**（`0.0516` vs `0.4663`）、`pure_ink_spot` 幻觉 **`51×`**（`0.0076` vs `0.3873`）；`P5@8,428` 达 **`v3 0.0546/1.58°`、`ood 0.0493/1.48°`**；`P2` 判别器 `AUC=1.0` 触发安全回退 `DS0` | [exp/stele-v71-yd-ds.md](exp/stele-v71-yd-ds.md) |
| **Qwen-Image-2.1 轻量化** | **`V4_skip_vit_zero`** 零训跳过 27 层视觉塔（真实 `8/8`、反事实 `4/4`、`PSNR -0.26 dB`），解锁 `Qwen3.5-0.8B`（`1.77 GB`）；满 batch 下纯 **`BF16` 快于 `INT8` `1–6%`**；`compile + gc=0` 训练提速 **`1.81×`**（`6.23 imgs/s`）；`256²→192²` 串行训练中 | [exp/qwen21-compression.md](exp/qwen21-compression.md) |
| **并行生成对照支线** | **`InternVL-U (4.3B)`** `@13K` 真实 `15/16` 对但 `519.9 s/页`（归档为 `B0`）；**`STD-UNet S1 (36.54M)`** `0.47 s/页` 但纯盲去噪忽略 STD；**`StdAlignUNet v2 (46.97M)`** 借 `CrossAttn2d` 将真实 STD 敏感度提升 **`17×`**，确立双模型路由与蒸馏方向 | [exp/internvlu-lora-and-std-unet.md](exp/internvlu-lora-and-std-unet.md) |
| **端到端大考与常驻底座** | **`real490`** 490 页全交付（`P=94.73% / R=63.07% / F1=75.72%`，漏检 `97.47%` 集中在轻中损筛选 + `4` 页 DGL 空掩码）；**`HSR50`** 前 3 页原生 HSR `F1=86.32%`，首页 `Qwen BF16 30/35 (85.3s)` 追平 `UniHIR AR 30/35 (114.9s)`；`3090` `Qwen3.8-27B` 4 并发达 **`93.08 t/s`** | [exp/fphdr-test490.md](exp/fphdr-test490.md) · [exp/PROGRESS_SUMMARY_2026-12-24.md](exp/PROGRESS_SUMMARY_2026-12-24.md) |
| **GGL 几何定位与 3D 转台** | **`TinyRegionUNet (0.71M)`** `<15 ms/页`、`0/112` 空掩码，三臂集成 **`AUC=0.9356 / PR=0.8784`**；Agent v7 同页完好锚点将 `test FP_r` 从 **`0.56 → 0.00`**，`T6 G4+raking` 疑难子集 **`+21.3 pp F1`**；**3D 陶土转台 `R3 v2`** 达 **`96.7%` FP 拒识率**（`P=0.875`） | [exp/PROGRESS_SUMMARY_2026-12-24.md](exp/PROGRESS_SUMMARY_2026-12-24.md) · [ppt/1224/README.md](ppt/1224/README.md) |
| **前段 VLM、打框与 Edge v9.4.2** | 同网格公平评测完整 Agent 达 **`0.9911 / 1.0000`**；整列 `G3 plain` 胜半列 `G2` `+4.5/+3.1 pp`；**Edge v9.4.2** 未提交高白斑泄漏 **`18/7 → 0/0`**、跨列桥接 `434 → 447/459`、`steles_test_60` 全量 **`0` 重叠**；**BAGEL** 工具实验证实文本循环（`0.708`）胜于生成图回灌（`0.625`） | [exp/frontend-vlm-benchmark.md](exp/frontend-vlm-benchmark.md) · [exp/edge-agent-v94-chalk.md](exp/edge-agent-v94-chalk.md) · [exp/bagel-hsr-tools.md](exp/bagel-hsr-tools.md) |

---

## 推荐阅读路线

- **汇报与全局速览（10 分钟）**：[ppt/1224/README.md](ppt/1224/README.md) → [exp/PROGRESS_SUMMARY_2026-12-24.md](exp/PROGRESS_SUMMARY_2026-12-24.md) → [exp/README.md](exp/README.md)
- **物理仿真、深度反演与生成模型训练**：[exp/stele-damage-simulator.md](exp/stele-damage-simulator.md) → [exp/stele-v71-yd-ds.md](exp/stele-v71-yd-ds.md) → [exp/qwen21-compression.md](exp/qwen21-compression.md) → [exp/internvlu-lora-and-std-unet.md](exp/internvlu-lora-and-std-unet.md)
- **前段定位、Agent 架构与消融证据**：[agents/README.md](agents/README.md) → [exp/frontend-vlm-benchmark.md](exp/frontend-vlm-benchmark.md) → [exp/edge-agent-v94-chalk.md](exp/edge-agent-v94-chalk.md) → [exp/bagel-hsr-tools.md](exp/bagel-hsr-tools.md)
- **双机部署、VLM 调优与排障**：[deploy/README.md](deploy/README.md) → [deploy/qwen4-3090.md](deploy/qwen4-3090.md) → [vlm/README.md](vlm/README.md) → [deploy/demo-server-4094.md](deploy/demo-server-4094.md)

## 相关仓库入口

- 16 页精修演示重生成脚本：`scripts/build_ppt_1224.mjs`（输出至 `docs/ppt/1224/stele_damage_data_construction.pptx`）
- 实时流式修复 Demo：[../demo/restore_demo/README.md](../demo/restore_demo/README.md)
- Agent / 对齐 / 评测核心代码：`benchmarks/stele_joint_eval/`
- 单元测试：`python -m pytest tests/test_stele_joint_eval.py`
- 早期 `v6` / `v7` 原始验证报告：[../UniHIR/docs/validation/agent_v6_ablations/REPORT_V6.md](../UniHIR/docs/validation/agent_v6_ablations/REPORT_V6.md) · [../UniHIR/docs/validation/agent_v7_24h/REPORT_V7.md](../UniHIR/docs/validation/agent_v7_24h/REPORT_V7.md)
