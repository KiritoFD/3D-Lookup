# 3D-Lookup 进展汇总演示文稿（2026-12-24 · 16 页精修扩充版）

本目录集中存放 2026-12-24 精修并扩充后的 **16 页**完整演示文稿（PowerPoint `.pptx` + LaTeX Beamer `.tex` 源码 + 全部 **60 份**独立配图资产），目录完全自包含，可离线编辑、脚本重生成、LaTeX 重编译，并与新版交互式展示前端 1:1 同步。

## 文件清单

| 文件 / 目录 | 说明 |
| --- | --- |
| `stele_damage_data_construction.pptx` | **16 页**精修扩充 PowerPoint 演示文稿（由 `scripts/build_ppt_1224.mjs` 规范生成，16:9 宽屏，高清嵌入全部实测图） |
| `stele_progress_1224.tex` | 对应 **16 页** LaTeX Beamer 源码（`xelatex` 编译，修正旧版「平滑牛奶斑」等文字细节并新增 4 页深度专题） |
| `assets/` | **60 份**自包含离线配图（原 12 页 44 份资产 + 新增 16 份 `v9.4` 白斑掩码、`BAGEL` E2、`HSR` 错字、`AutoHDR` 审计、`Qwen2.1` Prompt/反事实、`STD-UNet v2` 实拍图） |

## 16 页精修扩充结构总览

| 页码 | 徽章 / 章节 | 标题 | 精修与扩充要点 |
| ---: | --- | --- | --- |
| **01** | `EXECUTIVE OVERVIEW` | **3D-Lookup 全链路进展总览（2026-12-24）** | **新增**：建立封面与四大技术支柱全景、实时任务看板与全局量化 KPI |
| **02** | `DATA EVOLUTION` | 碑刻破损数据构建历程：从失败迭代到 Fracture-Floor | 精修文字（「平滑奶牛斑」统一），保留 6 轮视觉演进与三项物理转向 |
| **03** | `3D SYNTHESIS` | 2.5D 高度场 → 湿纸拓印物理合成链路 | 保留 `H0 → S → H1 → gap → q → damaged` 六格实拍与一维截面 |
| **04** | `REALISM & 3D ROLE` | 与真碑刻有多像？3D 起了什么作用 | 精修对照表（含 `dist ↓` 指标）与 3D 深度递增扫描图 |
| **05** | `SIMULATOR & RENDERER` | 128K Stele V3、real_full_fphdr 与可微渲染器 R1s | 完整呈现 86.3× 字库扩充、零泄漏真实图库与 115× GPU 提速 |
| **06** | `YD-DS ARCHITECTURE` | YD-Net × DS V7.1 训练架构图 | 极简双分支共享 `R1s` 渲染器高清架构图 |
| **07** | `YD & DS TRAINING` | YD-Net (15.83M) × DS V7.1：512² 整片训练结果 | 完整同步 `P1-A/B`、`P2` 回退、`P3/P4/P5` 收敛指标与实时状态 |
| **08** | `QWEN-IMAGE TRAIN` | Qwen-Image-2.1-Turbo 轻量化与纯 BF16 训练流水线 | 精修增补 `P1c` Prompt 压缩（`-16%/-26%/-42%`）与 `Qwen3.5-0.8B`（`1.77 GB`）结论 |
| **09** | `GENERATION BASELINES` | 并行生成支线：InternVL-U (4.3B) 与 STD-UNet v1/v2 | 精修增补 `StdAlignUNet v2_pure 16K`（`46.97M`, `CrossAttn2d`, `17×` STD 敏感度）与双模型路由 |
| **10** | `END-TO-END EVAL` | real490 全量验收、HSR50 配对实验与 3090 底座 | 精修补充 `INT8 (1–177) → BF16 (178–490)` 分界与 `HSR50` 速度精度双优结论 |
| **11** | `GGL · REGION NET` | GGL：YD 整页特征与 TinyRegionUNet | 保留 0.71M 整页检测器（`<15 ms/页`、`0/112` 空掩码、集成 `AUC 0.9356`）与竖/横排整页图 |
| **12** | `GGL · VLM AGENTS` | Agent v7 多工具复核消融（6-cell 条带 · n=240） | 保留同页完好字锚点（`FP_r 0.56→0.00`）、`T6 G4+raking`（`+21.3 pp`）与 4 向平滑掠射光 |
| **13** | `VLM & GROUNDING` | **前段 VLM 公平评测、读取粒度与打框三义** | **新增**：`Q4P/Q27H/BAGELP/BAGELN/HSR`、`G1–G5` 粒度、`Q27` 整链消融与 `AutoHDR+晶格` 融合 |
| **14** | `EDGE AGENT v9.4.2` | **白斑抗干扰网格、零泄漏掩码与跨列尾段桥接** | **新增**：`v9.4a→v9.4.2` 白斑泄漏 `18/7→0/0`、跨列桥接 `434→447/459` 与全量 60 页复验 |
| **15** | `BAGEL TOOLS AUDIT` | **BAGEL-as-Agent 工具实测：纯文本循环 vs 生成图回灌** | **新增**：Arm A–E2 离线消融，实锤 `0.708` 纯文本循环胜于 `0.625` 生成图自幻觉 |
| **16** | `3D TURNTABLE & ROADMAP` | **博物馆级 3D 转台工具复核与全局路线图** | 精修收口：整合 3D 陶土转台 `96.7%` FP 拒识率、四卡现状与三阶段交付路线图 |

## 关键术语

- **`YD`**：**Y（拓片灰度图）+ D（相对残损深度场）**——`YD-Net`（15.83M）负责从灰度 `Y` 反演相对残损深度 `D`。
- **`DS`**：**Destruction Simulator（破损模拟器）**——独立更新 `ImageCritic`（1.27M）与真实破损参数分布 `Cg`，中间与 `YD` 共享冻结的可微物理渲染器 `R1s`。
- **`GGL`**：**Geometry-Guided Localization（几何引导损伤定位）**——以 `YD` 几何特征 + `TinyRegionUNet`（0.71M）替代纯视觉 DGL，并按需升级至 4 向掠射光与 3D 陶土转台复核。

## 重新生成 PPTX 与编译 PDF

```bash
# 1. 从规范化数据源重新生成 16 页精修 PPTX
node scripts/build_ppt_1224.mjs

# 2. 编译 16 页 LaTeX Beamer PDF（需本机安装 xelatex + 中文字体）
cd docs/ppt/1224
xelatex -interaction=nonstopmode stele_progress_1224.tex
xelatex -interaction=nonstopmode stele_progress_1224.tex
```

> 配套文字总汇报告：[../../exp/PROGRESS_SUMMARY_2026-12-24.md](../../exp/PROGRESS_SUMMARY_2026-12-24.md)
