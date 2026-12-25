# 候选字的几何复核：提议和测量分离

在旧版 Python 流程中，模型给 `verify_hypothesis` 自报
`supported_partial_residue` 和 1.0 召回率，即使送达的视图完全不覆盖
目标字，也会写入 `verified_hypotheses`。这不是几何复核。

新动作接受字位、视图和候选字；检索来源 ID 必须在本次返回记录中。
兼容的旧字段只留在 `model_claim` 方便回放，不能影响诊断。没有人工或
评测程序提供的精确绑定模板，结果始终是 `unverified`。
新版导出将旧 ledger 字段降格为 `legacy_unverified_hypotheses`，
不改写原始事件；旧版已导出的 JSON 不会被追改。

## 受控评测接口

`Survey(..., hypothesis_templates=rows)` 是宿主 Python 接口，非模型工具参数。
每行通过 `glyph_id`、`view_evidence_id`（或旧 `view_id`）、
`candidate_text` 定位，并提供
`mesh_sha256`、`view_raw_sha256`、`glyph_faces_sha256`、
`camera_sha256`（用 `camera_digest(view)`）、
`crop_xyxy`（用 `crop_pixels`）、布尔模板 `mask`、深度阈值
`threshold_mm` 和模板来源说明 `reference`。模板必须来自独立资料或
受控合成真值，不得从待评分深度图反推。创建 Survey 时保存模板收据于运行
合同，恢复时不能更换。同一网格、字位的各候选及视图必须共享
`threshold_mm`；敏感性分析另开运行。CLI 默认不提供模板；不新增自动轮询、检索调用或
bounded director 阶段。待有可审计的真实模板后，再开放自动排程。

复核先要求送达正面 `relief_local`，且相机完整覆盖字位。完整 crop 的
栅格样本均须有源网格首交点；原生面样本与字位收据至少 90% 重合。
当前原型拒绝裁剪内任何空射线或出版方标记补面，不把补面当作平整石面。
在该 crop 上重新做几何去趋势，采用明确的 mm 阈值和正凹深，不套用
未标定单位默认值。只准 ±1 像素平移，不做缩放搜索。
未知的源处理历史并不等于真实原始采样；90% 是保守身份检查，不是识字阈值。

`host_scored_diagnostic` 表示宿主评分确实执行了，即使相似度很高也只是
模板与当前源网格的一致性诊断，不证明观测字、真实笔画深度、磨蚀状态或
缺失笔画。评分内 `intact_stone_conflict` 是数值模型对该完整裁剪的量，
**不**代表独立判明的完好石面。未接入真实损伤掩模前，不据此否定历史
释文、更新原字、自动补刻或修改修复包。结果一律 `repair_authorized=false`。
本改动只覆盖 Python 流程；不声称 Web 演示执行了同一验证。

## CPU 回归

`python -m unittest discover -s tests -p 'test_hypothesis_evidence.py' -v`

同一分析槽的水平 V 槽模板得到几何支持，旋转笔画模板被拒；把同一动作的
自报召回率从 0 改成 1、并把否定翻成肯定，宿主结果完全不变。
无重叠视图、未送达凹深图、原网格无命中、标记补面、未配置模板及绑定不符
等情况均不产生几何结论。证据字节变化触发校验错误。原 mesh 和
`observed_text` 保持不变。这是合成回放，不是实碑识字评测。


## 未解释残痕不等于笔画矛盾

保留旧 `verdict` 枚举以兼容历史记录。新收据按实际评分分支给出
`verdict_reasons` 和 `support_counts`：全槽已解释及未解释残痕点数，
候选可见点数、靠近阈上凹深的点数、以及落入数值平坦区的点数。无可评分
对齐时这些对齐点数为 null，不把占位数值当作反证。相同字槽及候选必须用
同阈值，不能让主体候选或某个缩放使用更有利的阈值。Python 旧规划助手
不再把一个拒绝枚举当作撤销文献来源的权限；显式平坦区冲突也只建议复核。
见[反例与复现](RELIEF_RESIDUE_ATTRIBUTION.md)。
