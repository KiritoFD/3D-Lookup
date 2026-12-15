# 书法单字恢复 Round 3 — RTX 4090 8h 结果

日期：2026-12-15。运行目录：`/root/Workspace/3D-Lookup/research_runs/calligraphy_restore_round3_4090_8h/`（4090）。

## 结论

决策：**推进结构感知局部恢复研发**（以新退化配单 + ROI 门控为下一主线）；**修复候选生成** 后再重试 B2。不发布任何清洗增量包，不修改 clean7/raw-binary/Flux/pred50k，不启动 DiT 续训。

核心发现：同一 A3 起点下，新退化配方（B1）全面优于原配方续训（B0），尤其恒等保护与断笔补墨；但**接触型污染 remove precision 在所有臂停留在 .42–.45，未达 +15pp 目标**；几何候选集（P-Engine 简化版）oracle 上限低于自由编辑，B2 评分器退化为恒等选择，本轮失败。

## P0 因果诊断

* 旧退化面板在 4090 精确复现 Round2：contact remove precision .408、fade add precision .723 → 权重/几何合同无漂移。
* Oracle ROI（真实缺陷扩张 3px 内允许编辑）：IoU .9692 → .9927。定位外误改是自由编辑的主要损伤源；ROI 门控是下一主线，优先级高于扩模型。
* 候选 oracle（IoU 口径）：identity .9881 → oracle .9918，增益 >0.01 的事件仅 9.7%；contact/cf_midstroke/phys_gap 增益 ≈0。注意缺口类差异像素占比小，IoU 口径会稀释事件级修复率。
* 阈值扫描（dev）：阈值 .5→.95 时 IoU .930→.978、错误像素 744→196/图，事件成功率仍低（严格定义）；保持 .9 与 Round2 对照。
* Raw 依赖：raw 置零使 bin_gap IoU .9955→.9119、bin_fade .9907→.9056、poll_contact .9701→.9059；STD 打乱几乎无影响。物理事件按构造 raw/binary 同步退化，无干净 Raw 泄漏；binary-only 事件保留 Raw 证据是合法情形。

## 新退化面板上的冻结测试（test512 图像，Round3 新退化，last.pt）

成功事件定义：目标差异修复 ≥80% 且错误翻转 ≤ max(5, 5% 差异像素)。

| 臂 | identity IoU | contact rp | cf_bg rp | bin_fade succ | bin_gap succ | phys_gap ap | phys_gap succ |
|---|---:|---:|---:|---:|---:|---:|---:|
| A3 基线（2K 起点） | .9411 | .441 | .793 | .219 | .031 | .054 | 0 |
| B0 原配方 2K | .9646 | .436 | .875 | .375 | .172 | .096 | 0 |
| B1 新配方 2K | .9958 | .390 | .939 | .562 | .531 | .644 | .031 |
| B0 原配方 5K | .9739 | .446 | — | .453 | .391 | .141 | 0 |
| B1 新配方 5K | .9985 | .422 | — | .625 | .688 | .728 | .203 |

* B1 断笔分档（5K）：s 段成功 .551、m .370、l .394；add precision .72–.77。首档目标 80% 未达。
* contact remove recall ≈.91 但 precision ≈.42：模型“敢删”但误删合法结构；需 ROI 约束的保守修剪（P2）而非更强自由编辑。

## B2 候选评分器（冻结 B1）

576 个测试事件全部选择 identity：selected IoU .9885 = identity；free-form .9936 > candidate-oracle .9925。候选集上限低于自由编辑，评分器无从学起。按计划停止扩候选头，先重做候选生成（尤其 contact trim 与 gap bridge 的事件级覆盖验证）。

## M3 / VLM 边界

Round2 的 hysteresis IoU .9589（clean7 配对参考）保持参照；本轮未用 VLM 生产像素标签（Round2 校准 foreign precision .125 已证伪其资格）。所有数字均为合成配对退化准确率，不宣称真实扫描修复精度。

## Shadow

B1-5K 在 512 张 test 图像上导出 shadow 候选（远端 `shadow_B1_5k/`）：remove 12,693 px、add 33,148 px，505/512 图有修改（CPU 候选门内）。`human_reviewed=false`，仅作证据审计入口；真实精度不可由此推断。

## 复现

代码：[`tools/calligraphy_denoise/v3`](../tools/calligraphy_denoise/v3)（依赖 v2 合同/模型）。入口 `run_8h.sh`；P0 审计 `audit.py`；续训 `train3.py`；评分器 `ranker.py`。4090 环境：`/opt/conda/envs/cu121/bin/python`（torch 2.5.1+cu121，实测 7.9 step/s @ batch16）。

已知偏差：4090 本地仅有 200 张原始扫描且无 Round2 renderer 模块，物理污染主 bank 基于 exact 对齐缓存数组的 raw+binary 同步退化实现，未做“灰度合成后重跑原 renderer”的子集；该子集留待候选生成重做时补齐。
