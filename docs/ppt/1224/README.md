# 2026-12-24 碑刻数据构建与全项目进展精修演示包（16 页）

本目录沉淀截至 **2026-12-24 23:05 CST** 的精修扩充版 16 页汇报材料：

- `stele_damage_data_construction.pptx` — 16:9 宽屏精修演示文稿（由 `scripts/build_ppt_1224.mjs` 基于真实实验图与数据自动生成，已覆盖 16 页全链路进展）。
- `stele_progress_1224.tex` — 与 PPTX 严格对齐的 16 页 XeLaTeX Beamer 源码（已配置 `\graphicspath` 自动索引 9 个分层素材子目录）。
- `assets/` — 60 张高清实验配图已按章节严格分层（每目录 ≤ 10 文件）：
  - `01-evolution/`（6）· `02-chain/`（7）· `03-realism/`（6）· `04-depth-sweep/`（8）· `05-yd-ds/`（2）
  - `06-generation/`（10）· `07-ggl/`（10）· `08-eval-and-edge/`（8）· `09-bagel-and-hsr/`（3）

## 关联深度整合文档
- [实验结果与数据全景台账](../../01-overview/EXPERIMENT_AND_DATA_LEDGER.md)
- [物理模拟问题深度思考与演进方案](../../02-physics-and-data/PHYSICS_SIMULATION_ANALYSIS.md)
- [当前阶段深度总结与下一步研究计划](../../01-overview/RESEARCH_SUMMARY_AND_NEXT_PLAN.md)

## 重新生成命令
```bash
node scripts/build_ppt_1224.mjs
```
