# 3D-Lookup · 碑刻智能修复文档中心

本目录已按 **`/agents`、`/vlm`、`/deploy`、`/exp`、`/assets`** 建立树状文档结构，并保证**完全自举**（所有核心实验配图均已拷贝至 `docs/assets/`，使用相对路径引用，无外部本地路径依赖）。

> **在线流式 Demo（当前部署）**：`http://10.176.54.16:40302`（`4094` GPU3 常驻 UniHIR + `3090` `Qwen4-35B-A3B` 4 并发 + 实时叠字前端）

---

## 目录树

```text
docs/
├── README.md                          # 本文档：总览门户与导航
├── agents/                            # Agent 架构、网格定位、对齐与证据隔离
│   ├── README.md                      #   v5 → v6 → v7 → Demo 演进路线与核心结论
│   ├── grid-and-alignment.md          #   弹性 DP 网格吸附、Agent 调框工具、半全局锚点对齐
│   ├── evidence-and-ooc.md            #   DGL 三作用门控、四通道证据隔离、边缘 OOC 与 OCR 优先
│   └── glyph-bank-and-scheduler.md    #   同碑字形库 G0–G4 与不确定性驱动调度器
├── vlm/                               # VLM 选型、实测对比与 Prompt 设计
│   ├── README.md                      #   3090 Qwen4-35B-A3B vs 4094 Qwen3.8-27B 实测对比
│   └── prompts-and-pitfalls.md        #   Plain / 半列 / Gutter-tick Prompt、JSON 容错、顺从翻转
├── deploy/                            # 双机部署、运维与排障手册
│   ├── README.md                      #   4094 + 3090 拓扑、端口映射、GPU 红线
│   ├── qwen4-3090.md                  #   3090 FreeToken Qwen4-35B-A3B 调优（12GiB MoE + 4 并发）
│   └── demo-server-4094.md            #   4094 Demo 服务启动、SSE 协议、前端 CSS 与常见故障
├── exp/                               # 实验报告与自举图集
│   ├── README.md                      #   实验总表与里程碑结论速查
│   ├── fs138-showdown.md              #   FS138（卷六）2×2 标注对比、原版 ours vs 实时 Demo
│   ├── fs159-grid-and-c29.md          #   FS159（卷九）网格偏移诊断、弹性吸附、C29 行号锚定
│   ├── ablations-v6-v7.md             #   v6 P0/P1 与 v7 大规模消融（DGL/SW/字形库/A2–A7）
│   ├── edge-ooc-rollouts.md           #   边缘 OOC S1–S6 策略迭代与去毒结论
│   ├── edge-agent-v8.md               #   Edge Agent v8 通用边缘升级与全量实机报告
│   ├── agent-tools-tuning.md          #   局部放大与自调框工具看图、读轨迹调优报告
│   ├── edge-agent-v9.md               #   Edge Agent v9/v9.3 目视驱动结构攻坚与终版三联验收
│   ├── edge-agent-v94-chalk.md        #   Edge Agent v9.4 白斑抗干扰网格、零泄漏掩码与跨列尾段桥接
│   ├── bagel-hsr-tools.md             #   HSR 版 BAGEL 接入工具离线对比实验（生成图 vs 纯文本循环）
│   ├── frontend-vlm-benchmark.md      #   前段 VLM 公平评测（GT/四指标/四变体）与设计贡献归因
│   ├── boxing-and-dgl.md              #   打框专题：原版 DGL 与我们的晶格/紧框对比、专用检测器与困难
│   ├── stele-damage-simulator.md      #   Stele Damage Simulator v1：TTF 标准字 + 真实损伤特征 + 2.5D 高度场（32k 样本）
│   └── character-grounding.md         #   Character Grounding 阶段：任务重定义、AutoHDR 尝试、中心定位路线与评测体系
├── assets/                            # 自举图片资产（全部为压缩优化后的相对路径资源）
│   ├── fs138/                         #   卷六对比图、condition、M4_stele
│   ├── fs159/                         #   卷九网格诊断、弹性纠偏、27B vs Qwen4、最终成品
│   ├── demo/                          #   Demo 排障反例图与合成图双计数示例
│   └── exp/                           #   v7 臂对比图
│
# 既有专题与历史档案（保留原路径兼容旧链接）
├── agent/                             # 早期 Active Mesh Evidence Agent 档案
├── env/                               # 3090 环境搭建历史记录
├── qwen/                              # Qwen 早期选型与部署日志
├── research/                          # 书法去噪研究与 CSV/图表
└── experiments/                       # 早期三维浮雕与元谧墓志 JSON 实验记录
```

---

## 核心结论速查

| 主题 | 关键实测结论 | 入口 |
| --- | --- | --- |
| **实时 Demo 性能** | `FS138`（卷六）**`216.4s`**（`105` 框，追平离线 2×2 原版）；`FS159`（卷九）**`214.9s`**（`130` 框，`0` 简体泄漏，`0` 迷你框） | [exp/fs138-showdown.md](exp/fs138-showdown.md) · [exp/fs159-grid-and-c29.md](exp/fs159-grid-and-c29.md) |
| **3090 并发优化** | FreeToken 从 `6GiB` MoE + `host` 视觉 + `bs=1` 升至 **`12GiB` MoE + `gpu` 视觉 + `d2d` + `bs=4`**：逐列 **`141.3s → 33.7–39.8s`（~4×）**，局部复核 **`42.5s → 7.7–8.5s`（~5.5×）** | [deploy/qwen4-3090.md](deploy/qwen4-3090.md) |
| **网格偏移根因** | `FS159` 左侧 `C26–C29` 刚性网格偏右 **`20–27 px`**，导致 `27B` 与 `Qwen4` 同时崩盘；加入 **1D Viterbi DP 弹性吸附** 后 `C27` 一次盲读 **`17/17`** 全对（`2.88s`） | [agents/grid-and-alignment.md](agents/grid-and-alignment.md) |
| **边缘落款原则** | **OCR 优先，推断兜底**。用无压字左栏行号刻度 `_gutter_tick_strip()` 返回真实 `start_row..end_row`，`FS159 C29` **`施主陳國別駕`** 6/6 正压原字中心（`[85, 370..683]`） | [agents/evidence-and-ooc.md](agents/evidence-and-ooc.md) |
| **VLM 选型** | 修对网格与配方后，`3090 Qwen4-35B-A3B` 在 `FS138` 打平 `Qwen3.8-27B`，在 `FS159` 上整体更快且 `C01/C29` 完整；无需在 `4094` GPU2 常驻 `27B` | [vlm/README.md](vlm/README.md) |
| **前端裁切 Bug** | 旧 CSS `.canvas-box { max-height: 100%; overflow: hidden; }` 在宽屏裁掉底边 `44px`，压扁 SVG 导致 `R17` 偏高 1 行；改为 `fitCanvas()` 等比锁定后像素级重合 | [deploy/demo-server-4094.md](deploy/demo-server-4094.md) |
| **GPU 资源红线** | `4094` **GPU3** 常驻 UniHIR（初始 `~16.4 GiB`，24 轮缓存稳态 `~22.6 GiB`），**GPU2** 常驻 `Qwen3.8-27B`（`~18.6 GiB`，空间复核裁判 + `title` 重识），GPU0/1 为外部任务严禁触碰；`3090` 保留 `DiT-serving-S4` 与 `~2.3 GiB` 安全余量 | [deploy/README.md](deploy/README.md) |

---

## 推荐阅读路线

- **想直接把系统跑起来 / 排障**：[deploy/README.md](deploy/README.md) → [deploy/qwen4-3090.md](deploy/qwen4-3090.md) → [deploy/demo-server-4094.md](deploy/demo-server-4094.md)
- **想看实验效果图与完整对比**：[exp/README.md](exp/README.md) → [exp/fs138-showdown.md](exp/fs138-showdown.md) → [exp/fs159-grid-and-c29.md](exp/fs159-grid-and-c29.md)
- **想继续升级 Agent / 做研究论文**：[agents/README.md](agents/README.md) → [agents/grid-and-alignment.md](agents/grid-and-alignment.md) → [exp/ablations-v6-v7.md](exp/ablations-v6-v7.md)
- **想调 VLM / 改 Prompt / 排查幻觉**：[vlm/README.md](vlm/README.md) → [vlm/prompts-and-pitfalls.md](vlm/prompts-and-pitfalls.md)

## 相关仓库入口

- 实时流式修复 Demo：[../demo/restore_demo/README.md](../demo/restore_demo/README.md)
- Agent / 对齐 / 评测核心代码：`benchmarks/stele_joint_eval/`
- 单元测试：`python -m pytest tests/test_stele_joint_eval.py`
- 早期 `v6` / `v7` 完整原始报告：[../UniHIR/docs/validation/agent_v6_ablations/REPORT_V6.md](../UniHIR/docs/validation/agent_v6_ablations/REPORT_V6.md) · [../UniHIR/docs/validation/agent_v7_24h/REPORT_V7.md](../UniHIR/docs/validation/agent_v7_24h/REPORT_V7.md)
