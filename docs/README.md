# 3D-Lookup 文档总库（严格分层树状结构）

> **整理纪律**：本目录树已于 **2026-12-24** 完成深度重构与整合。全库严格执行 **「单目录 ≤ 10 文件、≤ 10 子目录」** 的分层规范（含 Markdown 文档、实验 JSON、数据 CSV 与图像素材），并由单元测试自动校验，避免文档散落或目录失控。

---

## 一、推荐首读路线（3 份核心整合报告 + 16 页精修 PPT）

1. **[实验结果与数据全景台账](./01-overview/EXPERIMENT_AND_DATA_LEDGER.md)** — 全量 12+ 数据集切分与防泄漏边界、六大主线定量总表、已证伪负面结果清单。
2. **[物理模拟问题深度思考与演进方案](./02-physics-and-data/PHYSICS_SIMULATION_ANALYSIS.md)** — 剖析 6 大核心物理模拟瓶颈（盲去噪捷径、`P1-A` 不可辨识、`P2` 饱和、`eta` 边界、`W3Dge`/Nyquist 计量红线、2D/3D 观测同构）与 Physics V4 路线。
3. **[当前阶段深度总结与下一步研究计划](./01-overview/RESEARCH_SUMMARY_AND_NEXT_PLAN.md)** — 6 大已坐实结论、4 大悬而未决科学问题、P0/P1/P2 可证伪验收门禁与 4094/3090 算力排程。
4. **[1224 精修扩充版 16 页 PPT](./ppt/1224/README.md)** — `stele_damage_data_construction.pptx` + `stele_progress_1224.tex` + 按章分层的 60 张高清配图。

---

## 二、全库树状目录总览

```text
docs/                                   # 总导航 (1 文件, 7 顶级分支)
├── README.md                           # 本文件
├── 01-overview/                        # 总览、深度台账、研究计划与系统架构 (4 文件)
│   ├── PROGRESS_SUMMARY_2026-12-24.md  # 12-24 全项目原始运行汇总
│   ├── EXPERIMENT_AND_DATA_LEDGER.md   # ★ 实验结果与数据全景深度台账
│   ├── RESEARCH_SUMMARY_AND_NEXT_PLAN.md # ★ 当前总结与 P0/P1/P2 下一步研究计划
│   └── SYSTEM.md                       # 端到端系统架构总览
├── 02-physics-and-data/                # 物理仿真、3D 计量前验与实扫基准 (2 文件, 3 子层)
│   ├── README.md                       # 分支导航
│   ├── PHYSICS_SIMULATION_ANALYSIS.md  # ★ 物理模拟问题深度思考与 V4 演进方案
│   ├── simulator/                      # Fracture-Floor V3 模拟器、V6.1 预研与统计 JSON (4 文件 + stats/)
│   ├── relief-metrology/               # W3Dge / Relief 标定 / 采样与残差归因 (8 文件)
│   └── benchmarks-3d/                  # Stele3D v1 / CPU 验证 / 元谧盲测评测 (5 文件)
├── 03-models-and-restoration/          # 核心深度学习与修复模型主线 (1 文件, 2 子层)
│   ├── README.md                       # 分支导航
│   ├── core-tracks/                    # YD-Net×DS V7.1 / Qwen2.1 / InternVL-U & STD-UNet / DGL (5 文件)
│   └── historical-denoise/             # 早期拓片去噪调研与 R2/R3 记录 (3 文件 + metrics/ + visuals/)
├── 04-vlm-and-agents/                  # 前端 VLM、Edge Agent、工具链与取证架构 (1 文件, 5 子层)
│   ├── README.md                       # 分支导航
│   ├── architecture/                   # Active View / Evidence Agent / Director / Provenance (8 文件)
│   ├── agents-core/                    # Active Mesh / Self-Improvement / Glyph Bank / Grid (6 文件)
│   ├── frontend-vlm/                   # VLM 评测 / real490 验收 / Grounding / 提示词坑点 (6 文件)
│   ├── edge-and-rollouts/              # Edge v8 → v9.4.2 / FS138 / FS159 / v6-v7 消融 (7 文件)
│   └── tools-and-bagel/                # BAGEL E1–E3 / 工具调优 / 旧 exp 映射说明 (3 文件)
├── 05-infra-and-deploy/                # 4094 / 3090 部署、服务与环境运维 (1 文件, 3 子层)
│   ├── README.md                       # 分支导航
│   ├── deploy/                         # 4094 Demo 与 3090 Qwen4 部署指南 (3 文件)
│   ├── qwen-serving/                   # Qwen 服务状态与 Strata 3090 记录 (3 文件)
│   └── env-and-uniglyph/               # 环境规范与 SenseNova / UniGlyph 基础设施 (3 文件)
├── 06-artifacts/                       # 机器可读 JSON 实验锁定件与按主题分层的图表库 (1 文件, 2 子层)
│   ├── README.md                       # 分支导航
│   ├── experiment-json/                # yuanmi/ (10 JSON) + relief-physics/ (8 JSON)
│   └── figures/                        # sim-and-demo/ · generation/ · stele-cases/ · agent-and-eval/
└── ppt/
    └── 1224/                           # 16 页精修 PPTX / Beamer TeX / 9 章分层素材 (3 文件 + assets/)
```

---

## 三、维护规范

- 新增文档必须归入对应语义分支；任一目录文件数即将超过 **10** 时，应按主题或轮次拆分子目录。
- 所有实验数据结论均需回链至原始实验文档或 `06-artifacts/experiment-json/` 中的机器产物，禁止手填未经核实的数字。
- 展示前端（`DocsHubSection`）通过 `/api/docs/list` 自动扫描全树并提供「精选专题」与「交互树状目录」双视图实时阅读。
