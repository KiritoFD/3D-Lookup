# 3D-Lookup 进展汇总演示文稿（2026-12-24）

本目录集中存放 2026-12-24 统合的 **12 页**完整演示文稿（PowerPoint + LaTeX Beamer 源码 + 编译后 PDF + 全部独立配图资产），目录自包含，可离线编辑与重编译。

## 文件清单

| 文件 | 说明 |
| --- | --- |
| `stele_damage_data_construction.pptx` | 12 页 PowerPoint 演示文稿（原第 1–3 页仿真器 + 新增第 4–12 页全项目进展） |
| `stele_progress_1224.tex` | 对应 12 页 LaTeX Beamer 源码（`xelatex` 编译） |
| `stele_progress_1224.pdf` | 由 `.tex` 编译生成的 12 页矢量 PDF |
| `assets/` | 全部离线配图（含极简版 `yd_ds_v71_architecture.png`、原始 1–3 页图块、汇总图表、GGL 可视化） |

## 关键术语

- **`YD`**：**Y（拓片灰度图）+ D（相对残损深度场）**——`YD-Net`（15.83M）负责从灰度 `Y` 反演相对残损深度 `D`。
- **`DS`**：**Destruction Simulator（破损模拟器）**——独立更新 `ImageCritic`（1.27M）与真实破损参数分布 `Cg`，中间与 `YD` 共享冻结的可微物理渲染器 `R1s`。

## 重新编译 PDF

```bash
cd docs/ppt/1224
xelatex -interaction=nonstopmode stele_progress_1224.tex
xelatex -interaction=nonstopmode stele_progress_1224.tex
```

> 配套文字总汇报告：[../../exp/PROGRESS_SUMMARY_2026-12-24.md](../../exp/PROGRESS_SUMMARY_2026-12-24.md)
