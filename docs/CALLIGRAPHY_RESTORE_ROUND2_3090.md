# 3090 联合笔迹恢复初筛结果

日期：2026-12-15。运行目录：`/root/Workspace/3D-Lookup/research_runs/calligraphy_restore_round2_16h/`。

## 结论

本轮结论为 `fail`：不发布自动清洗增量包，不启动 DiT A/B。Raw＋Binary＋STD 的 A2、A3 在合成配对退化上明显优于纯二值基线，但真实 VLM 弱标签门禁失败，因此这些结果不能外推为真实扫描修复准确率。

## 数据合同

* master：124,486 行；按同一 renderer 复现的 exact 对齐样本 6,896 张。
* train/dev/test：6,000/384/512；8 个非草书槽的 dev/test 各 48/64 张。
* source-work overlap：0；eval200 排除 200 行。
* 原始扫描、现有 raw-binary、clean7、STD 使用同一裁切坐标；未改写 DiT 数据母版。

## VLM 校准

64 个合成控制事件，平均 3.267 秒/次；foreign precision 12.5%，合法区域误删率 6.25%，未达到 95%/2% 门禁。因此真实 P/K mask 数为 0，A1–A3 实际为无真实伪标签的结构输入消融。

## 2K 等步结果

指标来自冻结 test 的 `last.pt`（每臂均为 step 2000）；identity damage 越低越好。

| 臂 | 参数 | identity IoU | fade IoU / add precision | stone remove precision | transplant remove precision | contact remove precision | identity damage |
|---|---:|---:|---:|---:|---:|---:|---:|
| A0 Binary 小型 | 1.10M | .9246 | .9655 / .4353 | .7709 | .7639 | .3883 | .0120 |
| A1 Binary＋STD | 7.79M | .9268 | .9666 / .5018 | .7678 | .7704 | .3591 | .0115 |
| A2 Raw＋Binary＋STD | 7.79M | .9298 | .9916 / .6923 | .7977 | .8274 | .4186 | .0111 |
| A3 A2＋全局 Attention | 9.89M | .9413 | .9920 / .7226 | .7920 | .8341 | .4080 | .0092 |

A2/A3 说明原始灰度证据有效；A3 进一步改善全字保持、淡墨和 detached foreign，接触型污点仍不稳定。

## M3 CPU 灰度基线

512 张冻结测试、同一 exact crop：hysteresis IoU .9589、ink damage .000077；Otsu IoU .9564、damage .00653；Sauvola IoU .9156、damage .04139。它们是 clean7 配对参考对照，不是真实真迹 GT。

## Shadow 输出

A2/A3 各导出 512 张 shadow 候选，未覆盖输入。A2 实际 remove/add 像素为 2,725/35,066，A3 为 3,836/28,184；均标记 `human_reviewed=false`。这些候选只作为原图证据和后续审计入口，不进入正式训练。

## 可复现入口

实现位于 [`tools/calligraphy_denoise/v2`](../tools/calligraphy_denoise/v2)，远端完整指标、checkpoint、逐图 mask 和 `summary.json` 位于上述 run 目录。核心合同见 [`contracts.py`](../tools/calligraphy_denoise/v2/contracts.py)，训练见 [`train.py`](../tools/calligraphy_denoise/v2/train.py)，Raw 几何配准见 [`geometry.py`](../tools/calligraphy_denoise/v2/geometry.py)。
