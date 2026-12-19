# Agent 架构总览

本目录说明碑刻修复 Agent 从 `v5` → `v6` → `v7` 到线上流式 Demo 的完整演进与关键模块设计。

## 演进脉络

```text
v5 (物理网格 + 不可变观测 + SW DP + DGL 门控)
 └─▶ v6 (Top-3 视觉候选分布 + 独立/条件证据严格隔离 + 锚点对齐 + 同碑字形库 + 预算调度)
      └─▶ v7 (五维正交状态 + 真正端到端半全局带状 DP + G0–G4 软笔画/共识模板 + A2–A7 消融)
           └─▶ Demo (弹性 DP 网格 + OCR 优先边缘行号锚定 + 并行 DGL/VLM 实时叠字流式管线)
```

## 本目录文档

- [grid-and-alignment.md](grid-and-alignment.md)：`locate_grid` 刚性网格失效诊断、1D Viterbi DP 弹性列吸附、`agent_grid_tools.py` 自修网格工具集、半全局锚点对齐。
- [evidence-and-ooc.md](evidence-and-ooc.md)：DGL 三种作用（指导查勘 / 提交门控 / 背景损伤掩膜）、`independent_obs` 与 `conditioned_verifications` 隔离、边缘 OOC（`title` vs `colophon`）去毒与 **OCR 优先 + 真实行号锚定**。
- [glyph-bank-and-scheduler.md](glyph-bank-and-scheduler.md)：同碑完好字形库（`G0–G4`）、非对称残笔匹配与固定预算不确定性驱动调度器。

## 核心代码映射

| 模块 | 职责 |
| --- | --- |
| `benchmarks/stele_joint_eval/agent_v5_core.py` | `locate_grid(..., elastic_snap=...)`、`_elastic_snap_x_centers`、SW 对齐、边界外推、`finalize_ledger` |
| `benchmarks/stele_joint_eval/agent_grid_tools.py` | CPU 网格偏心度审计 `audit_grid_columns`、离散偏移候选标尺 `render_column_shift_choices`、受控有界平移 `apply_column_shift` |
| `benchmarks/stele_joint_eval/agent_v6_evidence.py` | Top-3 候选分布、识读与损伤解耦、`independent_obs` / `conditioned_verifications` 分离 |
| `benchmarks/stele_joint_eval/agent_v6_align.py` | 证据感知半全局对齐、Top-K 路径、过期对齐清理 |
| `benchmarks/stele_joint_eval/agent_v7_state.py` | 五维正交状态与原生 `decide_v7_ledger` 四通道裁决 |
| `benchmarks/stele_joint_eval/agent_v7_align.py` | 无局部零重置的端到端半全局带状 DP + 3-gram 锚点多路径 |
| `benchmarks/stele_joint_eval/glyph_bank.py` | 同碑字形库、`G0–G4` 残笔诊断与 6 个视觉工具渲染器 |
| `benchmarks/stele_joint_eval/agent_v6_scheduler.py` | 固定 VLM 预算下的不确定性驱动工具调度 |
| `benchmarks/stele_joint_eval/edge_ooc_reasoner.py` | `infer_doc_juan_context`（回溯卷标 `卷第六`/`卷第九`）与角色分流 |
| `demo/restore_demo/server.py` | 线上 SSE 流式编排器：并行 `DGL ‖ VLM`、弹性网格、边缘保护、`_gutter_tick_strip`、`M4_stele` |
