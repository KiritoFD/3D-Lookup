# 人工扮演 Qwen：按工具返回盲读，再对真值

不是规则脚本挑字或生成结果。调查者在 `--interactive` 逐回合只看返回的 PNG、账本与截面，亲手决定下一条 JSON 工具调用。每块碑结束并导出报告之后，才打开独立的文字/损伤真值。三块均是合成碑，每方 16 字；没有运行实际 27B，也没有真实石碑识读或统计显著性结论。

## 实操发现与修改

1. **正面曲率能盖住字，不应该先盲目放大。** 同一次成像对照中，整面稳健平面后的普通拓片有大块饱和阴影；新 `relief_local` 用局部上包络去掉慢变背景，从同样三角面显出笔画。不能凭自适应图量深度，仍保留浮点高程与截面。第一块曲面碑上右列第二字先看成「奈」候选，在局部放大后观察到木部的贯穿直竖，正确登记「柰」。同列完整字也用来核对顶部残缺的「罪」，保留 partial。每个字可引用相关放大视图；不接受另一面或未送达图。
2. **损伤不能挂在字上凑定位。** 开发跑看得到孔和字间裂线，旧协议却只有字内损伤字段。加入 `register_damage`，在已看见的正视证据上圈独立多边形，记同位置局部视图与剖面，导出采样 face ID 和重心坐标。无命中不造面片。`validity` 的粉色是这张视图中被测区包围的无命中，外部空背景是暗色；没实际发出掩码、缺口不被围住或圈内无支持，均不允许登记为 `missing_surface`。这不证明实物穿孔；边缘缺口应先记未分类异常或复查。
3. **细裂纹主要错在宽，不是中心。** `trace_groove` 需要模型画大致路径，只在邻域逐截面寻找连续谷底并估计宽度，返回覆盖图和有效截面比例。无连续谷底或有大量缺测时拒绝。覆盖图是建议，不是观测；仍需模型提交 `register_damage`，不会自动把刻槽分类成裂缝。
4. **没有必要每步重看整面。** 同一套冻结的 13 个动作、同一块碑、同一组原始观测重放两种投递方式。旧投递 60 图 / 19,556,288 像素，按步骤投递 18 图 / 3,266,144 像素（少 **83.3%**）；文字、独立损伤和覆盖输出不变。计的是重复传输的图和输入像素，不是模型实测 token 或延时，也不等于 VLM 在更少图时准确率不变。剖面返回数值，登记后只更新账本，旧图需要 `recall`。

## 实测结果

| 面板 | 实读正确 / 总数 | 独立损伤记录 | 前表面损伤 IoU（任意类别） | 主要剩余问题 |
|---|---:|---:|---:|---|
| 平面开发：17181 | 16 / 16 | 原协议没有独立记录 | 不计算 | 字间缺损无处登记 |
| 曲面 A：902417，刻深参数 .65 mm | 16 / 16 | 5 | .596 | 手圈裂纹过宽（.402 IoU），磨蚀 .318 |
| 曲面 B：638281，刻深参数 .45 mm | 16 / 16 | 4 | .569 | 漏掉弱磨蚀，未强行补猜 |

曲面 B **同一条裂纹**：真值打开前冻结手圈与截面多边形，只替换该预测的形状。手圈 → 截面工具：裂纹 IoU **.398 → .666**，精确率 **.410 → .687**，召回 **.934 → .956**。B 其它已报类型：凹台/剥落 .934、疑似充填 .919、封闭缺面 .837。漏掉的磨蚀介入区有 1,807 个网格像素，但达 0.05 mm 几何变化的只有 40 个；A 为 166/1,767。几何变化诊断仅在合成真值打开后做，不能提示调查者；不能用人工设定的不可见边界去考察真实文物“损伤因果”。保留完整区域指标，不以可观测像素口径冲高召回。两方曲面使用同类合成器、同样的裂纹生成机制，不能外推到复杂裂纹或真实石碑。

## 复现曲面 B 与投递消融

保持相同依赖和默认 Noto Serif CJK 字体。同 seed 的 GT 是评测端数据，不交给 Agent。下方 JSONL 是事后保存的人工真实轨迹，重复运行是工程重放，不等于重新盲读。

```bash
stele3d synthetic --seed 638281 --rows 4 --cols 4 --grid 512 --depth .45 \
  --challenge-curved --out data/synthetic/curved_b --gt-out data/eval_private/curved_b
for delivery in focused legacy; do
  stele3d run --mock --actions configs/roleplay_curved_b.jsonl --delivery "$delivery" \
    --mesh data/synthetic/curved_b/input.ply --unit mm --tiles 1 --out "runs/curved_b_$delivery"
  stele3d evaluate --run "runs/curved_b_$delivery" \
    --gt data/eval_private/curved_b/gt.json --damage-gt data/eval_private/curved_b/damage_mask.npz
done
```

曲面 A 可用种子 902417、深度 .65 和 `configs/roleplay_curved_a.jsonl` 重放；B 查裂纹的冻结手圈是 `configs/roleplay_curved_b_manual_crack.json`。GT 字框是排版格，预测框紧贴笔画，不能跟墨迹 mask IoU 混用。真实碑刻仍需独立标注、无纹理与高精度对照。

同个裂纹的手圈／截面工具核对：

```bash
python scripts/score_roleplay_crack.py --run runs/curved_b_focused --gt-dir data/eval_private/curved_b
```
