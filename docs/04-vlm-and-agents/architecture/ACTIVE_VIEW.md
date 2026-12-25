# 遮挡下的主动选视角：能否找回实际刻痕

## 工具

对有歧义的部位先做 `open_review`，再 `suggest_views(region_id)`。代理提出问题；宿主对固定候选相机做低清预览。对每个预览射线命中的点，投影回**已实际送达**的几何观测。只在旧观测有更近交点、且未在任何参考观测中相近深度命中时，计入“解除遮挡”。候选分数为复原采样比例 + 0.12 × 未被旧深度测试的比例 − 0.00010 × 转角绝对值之和。容差为旧视图像素间距的 1.65 倍。量经过区域和相机分辨率归一化；不是统计置信度或字形可读性。不按三角面个数奖励，避免密网格天然吸引相机。没有遮挡的平面负对照仍选正视。

预览只返回排序与成本，不算图像送达，更不能登记文字；代理必须再次 `inspect` 得到实际证据。平均选择成本和 VLM 视觉预算分开列：一次 `suggest_views` 包含 7 个 112 长边候选渲染 + 1 个共享的 64 长边锚点探针。高面数原始网格每预览仍遍历三角面，下面的 CPU 时间只适用于该测试尺寸。排序不估计可穿过实体，也不制造第二层。

登记时整体 `view_id` 仍须正射、覆盖该区。若字实际从侧视读出，用该字自己的 `glyph_view_id` 和在该视图中所画的 bbox。回投到同一网格，保留面 ID 和重心坐标，可核对是字所在表面还是前景遮挡片。损伤仍按现有证据要求，不由“可见几何变化”自动判病因。

新增 `height_layered` 显示：远层仍显示实际最近命中，近层明示橙色，不投透遮挡、不填洞。有遮挡片的同一张正射观测中，已测远层的灰度 `p95−p05` 从 1 到 204（8-bit）。这只是显示动态范围恢复，不是深度精度或识读增益。

## 实验 1：现场扮演模型，正视与绕视等尺寸

正面发现前景片挡住两个字位。以同一个复核 ROI 读取同尺寸、同模式两张图：

| 条件 | 「收」刻痕面片可见 | 「讓」刻痕面片可见 |
|---|---:|---:|
| 768 长边正视放大 | 0/1,618 | 0/2,321 |
| 768 长边，排序首位 yaw +40° | 1,618/1,618 | 2,320/2,321 |

复核之后才打开私有真值；整幅 16/16，两个目标的最终字框均绑定斜视，不借正面给可见性加分。20 个动作、四条独立损伤记录，这一组实操不能代表真实碑刻或 27B。冻结动作在 `configs/roleplay_occlusion.jsonl`，不是重新盲测时的提示。

## 实验 2：8 份合成遮挡，数值选视角

每份都先从同一正面深度图定位较凸的前景片。所有方法随后只送一张、同一个 ROI、相同像素尺寸；在确定策略选角以后才打开私有刻痕面 ID。指标是每字的刻痕面片命中率，先按字再按场景平均。

| 一张追加视图 | 平均刻痕面片命中率 |
|---|---:|
| 固定正射放大 | 0.00% |
| 随机均匀从六个非正面角中抽一角（精确期望） | 78.36% |
| 固定 yaw +40° | 87.50% |
| 固定 pitch +40° | 61.27% |
| 几何选角 | **99.83%** |
| 事后最优角（看真值，非可用策略） | 100% |

8/8 份两个目标都达 90%；排除现场验证种子后，剩余 7 份几何选角 99.80%、固定 yaw +40° 为 85.71%。候选预览加锚点的 CPU 中位数约 0.48 秒。8 份含一份用于现场验证的同生成器种子，非独立真实文物；使用明显的薄片遮挡，不能外推到磨损导致的失真、背部完全不存或任意物理遮挡。另计内部光栅化开销，不能写成比固定策略零额外成本。

## 实验 3：反事实对，不把图变亮当作看见

同种子、同遮挡片、同相机和同 ROI，一份在片后留原刻痕，另一份只去掉片后的原刻痕。在 291×768 的固定正射裁片里，**RGB 逐像素一致，223,488 个深度采样位置也一致**；同尺寸绕视得到 **9,421 个深度位置不同**（绝对差阈值 1e−8，双方同为空的视为一致）。斜视 RGB 的整体对比也受自适应灰度映射影响，所以不把 RGB 差异面积解释为刻痕面积。此实验只证明在这组指定相机中，正面看不出两种状态，额外视角确实分离证据，不声称 VLM 会正确使用这些证据。

参考 [Agent3D-Zero](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/2877_ECCV_2024_paper.php)、[任务导向 Bayesian NBV](https://arxiv.org/abs/2605.05095) 和 [视觉工具因果审计](https://arxiv.org/abs/2608.06270)。与 [赤壁摩崖释读](https://www.nature.com/articles/s40494-026-02990-x_reference.pdf) 及 [精细网格拓片](https://www.nature.com/articles/s40494-025-01610-4.pdf) 的区别在于自动取证和可量化面级记录，不是首次 3D 读碑。更广资料见 [研究附录](MULTIMODAL_EVIDENCE_RESEARCH.md)。

```bash
python scripts/benchmark_active_view.py --out runs/view_bench
python scripts/bench_occlusion_counterfactual.py --out runs/occlusion_counterfactual
stele3d synthetic --seed 141919 --rows 4 --cols 4 --grid 512 --depth .62 --cover-fragment \
  --out data/synthetic/occlusion --gt-out data/eval_private/occlusion
stele3d run --mock --actions configs/roleplay_occlusion.jsonl --mesh data/synthetic/occlusion/input.ply \
  --unit mm --tiles 1 --out runs/occlusion
stele3d evaluate --run runs/occlusion --gt data/eval_private/occlusion/gt.json \
  --damage-gt data/eval_private/occlusion/damage_mask.npz
```
