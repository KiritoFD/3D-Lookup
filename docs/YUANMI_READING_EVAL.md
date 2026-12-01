# 元谧墓志：定位成功不等于读对

对象为北魏元谧墓志（524 CE，[明尼阿波利斯艺术博物馆 46.23.2a](https://github.com/artsmia/collection/blob/main/objects/0/739.json)）。先前 Flash 对照只知道有多少字符被登记以及是否与原三角面绑定，不能回答读对多少。本次将一个已跑的左下角近景与 [石杰的同碑校录](https://www.reed.edu/new-frontiers/Reader%20I%20-%20Transcription%20and%20Images.pdf#page=36) 的 36 页对齐。明确使用同一馆藏号；古碑文字的校录作为评测标签，不进入模型提示或主动拍摄过程。

## 一块实碑的诊断结果

参考字位为四列各三格，使用原始近景上的可见行列中线独立划格，上下未拍全的行不计入分母。按字框中心先分槽，同槽冲突取离槽中心最近的框；不会挑恰好认对的候选。重复和落在槽外的框不补记为正确，非空误报都会降低字符精确率。字形用 NFC 精确比对，不自动用俗体、相似字和文本补全抵分。参考与源 Mesh、原始射线摘要绑定，证据回执与原面重心样本先审计。标注是已跑样本上的事后诊断，不是前瞻盲测或通用碑文基准。

| 条件 | 定位 | 确切字 | 误读 | 已定位但留空 | 未定位 |
|---|---:|---:|---:|---:|---:|
| 纯几何 | 0/12 | 0/12 | 0 | 0 | 12 |
| 贴图辅助 | 12/12 | 7/12 | 4 | 1 | 0 |
| 对那个留空字做原始贴图近拍 | 12/12 | 7/12 | 4 | 1 | 0 |
| 对同一近拍只做贴图对比拉伸 | 12/12 | 7/12 | 4 | 1 | 0 |

贴图辅助的回答精确率是 7/11（63.6%），全槽确切字符覆盖是 7/12（58.3%），成对阅读顺序为 66/66。最明显的失败不是找到哪里有字，而是形近字错读和局部缺省。定位这里是**字框中心落入正确字位**，不是笔画边界 IoU，也不是下游可修改原 Mesh 的授权。

## 可选择的窄任务复看

`--director bounded --with-texture --texture-slot-zoom raw` 或 `contrast`。只针对已定位、首读为 null 且原位已有足够面片命中的字；最多受 `--slot-limit` 与全局预算控制，不改已经给了字符的字位。确有独立前景层挡字时优先现有斜视，视角看不到时不拿挡板纹理来猜字。给 Flash 一张真实源 Mesh 重渲的局部色图和一张局部几何图，不给邻字或释文。补读保留原字位 ID 和原定位框，新的读取仍需绑定实际局部原面。再次不确定就继续留空。色图可选仅做百分位对比拉伸，并保留原色图与哈希；不是凭空生成笔画。两种重拍都不是独立几何见证。

默认关闭这个复看开关。原色和等像素的拉伸复看都未解决留空；后者识别到横向亮带但未能区分笔画与反光，单视点事后调试不能证明值得给所有碑文多付一次模型调用。对非空错读的下一步应是对照复核，独立记录同一个槽位上的候选冲突，而不是再用整段语义猜测古字。

- [参考槽位](experiments/yuanmi_slot_reference_v1.json)、[原始两臂定位和识读评分](experiments/yuanmi_slot_scores_v1.json)、[原色补拍动作和评分](experiments/yuanmi_slot_zoom_v1.json)、[对比拉伸补拍动作和评分](experiments/yuanmi_slot_contrast_v1.json)。
- 两张附加图各 256² 像素。纯离线复现，不调用模型：

      PYTHONPATH=. python scripts/replay_yuanmi_reader.py --mesh yuanmi.glb \
        --record docs/experiments/yuanmi_flash_actions.json \
        --reference docs/experiments/yuanmi_slot_reference_v1.json --out scored.json

      PYTHONPATH=. python scripts/replay_yuanmi_slot_zoom.py --mesh yuanmi.glb \
        --first-record docs/experiments/yuanmi_flash_actions.json \
        --reference docs/experiments/yuanmi_slot_reference_v1.json \
        --variant raw --replay docs/experiments/yuanmi_slot_zoom_v1.json --out reread.json

下一轮避开已试字区，另见[预先封存的复核实验](YUANMI_PROSPECTIVE.md)。
