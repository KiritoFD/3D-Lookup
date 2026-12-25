# 从取证 Agent 到局部 3D 修复

**Agent 不发「把这一框补成某个字」的指令，而是输出绑定源网格、可以拒绝的局部修复任务。** Flash 负责识读、复核与解释；宿主决定证据是否存在、坐标是否可信、是否可试做。下游只输出独立增量补片，不能覆盖原 Mesh。

| 阶段 | 输出 | 硬约束 |
|---|---|---|
| 宿主取证 | 原生 Mesh → 正面/凹凸/有效性/必要斜视 | 保存真实首击、相机、单位、面 ID、重心系数；打光不同不等于独立测量 |
| Flash 分析 | 逐字位置、读出/留空、损伤候选 | 文字和几何逐项区分；未经验证的阅读方向不作恢复条件 |
| 宿主编译 | 局部几何、状态掩膜、原网格接缝 | 检查送达回执、面片绑定与网格身份；既有面/点默认不可改 |
| 下游模型 | 邻域与接缝 → 独立补片 | 仅输出锁定接缝 ID、新顶点、新三角面；不能返还全网格 |
| 宿主检查 | 检查接缝、绕序、连通和范围 | 不自动合并，也不授权实际文物修复 |

缺面过两道不同的门：有稳定实测边缘、无相冲突的已测表面，才能出局部高度预览；在源网格中找到唯一匹配的真实开放边界，才能给原生三角补片提供接缝。无命中不是材料真的缺失。已有裂纹和刻槽仍是实测历史表面，不自动填平。候选字也不会被刻进网格。新增的[原生反证](EVIDENCE_AGENT.md)专门处理像素首击看不到、原网格却还有三角面的情况：定位到面片后撤销补片资格，并回拍该位置。

## 交接包 v1

- bounded director 的正反面去重见[独立表面判定](OPPOSITE_SURFACE.md)。`surface_identity_summary` 给出非独立调查区域；镜像不是新的几何证据。
- handoff.json、每任务 NPZ 与局部 PNG 可以独立传输；需要合并时仍须外部提供原始 Mesh。包记录源文件/依赖哈希、导入后的顶点与索引数组哈希、坐标变换和单位。调用者应固定可信清单哈希；自带哈希不是外部签名。
- depth、face_id、barycentric_12：原始首击证据裁切。相机像素中心为 (x+.5,y+.5)，深度沿相机法向；NaN 不是零。单位未知仍是 model_unit。
- state：0 未观测；1 实测保留；2 实测可疑仍保留；3 有界的射线无命中。preserve 锁住全部已测，proposal 是状态 3 的受限子集，不是源 Mesh 可写掩膜。anchor 仅为实测邻域环。
- 每个任务带原网格局部顶点/三角面、索引映射。存在唯一匹配接缝时另有严格有序 seam_vertex_ids 与原坐标，不准重编号后未经映射直接拼。
- visual_conditioning 包含已交付的凹凸/有效性等局部 PNG、源图和裁切哈希。相交字位、附近参考字、观察字、未读、异本候选独立。附近字只供书体参考，阅读顺序只标假说。
- 所有字义条目（全局、损伤邻域、近邻参考）各自携带 `reading_provenance` 和 `native_location_provenance`。从实际获准登记该字的动作读取同轮图像模式与哈希，区分该轮有纹理、有几何显示或未知；后来才调用的图像不回填成最初证据。模式说明模型**收到什么**，不声称模型实际依赖了哪张图。已复读或曾有不同字符另行标记，不把同一个 Mesh 的复读当独立复核。原始三角面及重心哈希只授权定位，不构成字符正确性或可生成笔画深度的证据。旧包没有细目时一律为未知。字段 `observability` 为兼容保留，不可单独解释为已测到字形。
- `source_gap_verification`：进入补片之前，有界扫描原生三角面，不把栅格空白当空白几何。原生反例附 face ID、重心权重、canonical 坐标、局部回拍原始数据和至少一个停机理由。回拍明确标记未交付 Flash。搜索超预算或没有可测试的内核即保持诊断。旧包要重导出才有这项核验。
- `reacquisition_requests` 是给 Agent 的反馈：有亚像素原生反例则保留并检查指定面；有缺测/遮挡冲突则复测有效性和斜视；缺原生环则查询 Mesh 邻接或新扫描；实测裂纹则拿截面和邻纹。不自动回调模型或发给外部系统。
- `declared_reading_order.alternative_orders` 保留各面不重复的横/竖读序候选，仅包含 glyph IDs 与方向，不串接成恢复文本，不按模型自报置信度排序。

有真实生成器后，首选接缝条件下局部增量补片或局部切平面高度残差，不做全网格生成。有必要恢复缺失笔画时输出互斥候选（包括不补），明确实测、异本和语义猜测所占角色。本版没训练或接入刻字生成器。

## 运行与验收

    python -m stele3d handoff --mesh input.ply --unit mm --run runs/flash --out packet
    python -m stele3d repair-preview --packet packet --job d_0001 --out depth-preview.npz
    python scripts/preview_native_rim.py --packet packet --job d_0001 --out mesh-preview.npz
    python -m stele3d repair-check --packet packet --job d_0001 --candidate mesh-preview.npz

CPU 参考消费者分两种：对已测邻域间的未知高度做调和插值，或对严格原边界环三角化。都不生成字纹、不改原 Mesh。原生提案格式仅允许 4 个绑定字段（源、包、任务数据哈希与 ID）、有序接缝、new_vertices_canonical、faces；三角面索引对应「原接缝坐标，然后是追加坐标」。按确定性规则检查接缝、绕序、连通、投影范围（2 像素容差）与深度走廊。它不证明任意 3D 自交、材质、历史正确性或合并安全。生产前再做 BVH 自交/碰撞检查、对未修改顶点/拓扑/UV 做精确保留审计，并加入真实扫描人工验证。

对带私有合成真值的实验，用 scripts/evaluate_handoff.py 同时对比最近边缘、中值、最佳拟合平面，分开报保留区耗损、接缝、越界、未知弃答、缺面精度与笔画精度。不能把平滑面高度误差当作历史笔画恢复率。

## 近期工作与实际取舍

- [Kiln, 2026-11-27](https://arxiv.org/html/2611.37349v1)：3D 锚定局部生成值得作为解码器选型；上游伪影会传递，复杂流形性不是先验保证。把外部精确保留检查放在生成器之外。
- [MeshFIM, NeurIPS 2026](https://arxiv.org/html/2605.08744v1)：原边界顶点、局部上下文、边界匹配和溢出检查最贴合补片协议；低模单连通实验不等于高密度碑刻能恢复。
- [EditFlow3D, 2026](https://arxiv.org/abs/2608.03179) 与 [Instant3dit, CVPR 2025](https://openaccess.thecvf.com/content/CVPR2025/papers/Barda_Instant3dit_Multiview_Inpainting_for_Fast_Editing_of_3D_Objects_CVPR_2025_paper.pdf)：借多视角一致的 3D 编辑域；流轨迹冻结或图像不变不等于原拓扑和 UV 保持。后者的拓扑保留依靠额外的局部处理。
- [Restore3D, 2026](https://arxiv.org/abs/2607.00522)：已知深度和生成区分开有帮助；通用物体表面质量不是碑文字槽精度。
- [Imagine then Verify, 2026](https://arxiv.org/abs/2609.23504) 与 [ActiveVLA, CVPR 2026](https://openaccess.thecvf.com/content/CVPR2026/papers/Liu_ActiveVLA_Injecting_Active_Perception_into_Vision-Language-Action_Models_for_Precise_3D_CVPR_2026_paper.pdf)：采集优先级由消除阻塞假说的收益决定，而不是总覆盖率；目标替换为接缝冲突、字位歧义，不能借用其机器人结果。
- [赤壁崖刻, npj Heritage Science 2026](https://www.nature.com/articles/s40494-026-02990-x) 与 [Aeneas, Nature 2025](https://www.nature.com/articles/s41586-025-09292-5)：痕迹与可靠释读是两回事；文本补全和异本检索只进入备选通道，不能代替深度、独立采集或来源辨识。

## 实测验收

27 项 CPU 测试通过，包含合成有孔平面的正确接缝、零覆盖实测、伪造损伤标签/源哈希、无完成回执、候选替换顶点、接缝重编号、越深、数据篡改等负例。

Flash-only 的新合成 Mesh（seed 231667，4×4，grid 480，曲面，有独立缺面和裂纹；模型未见 GT）：17 动作，16/16 对齐读字，5/6 区域决议、背面未决，18/18 面片绑定，2/5 损伤在 IoU .50 命中，0 误报。下游获得两个任务：缺面 883 射线样本、75 个锁定原接缝点、73 个新增三角面，局部补片投影覆盖 99.55%；裂纹仅做诊断，无可预览替换样本。两个 CPU 消费者均未修改原网格。若把缺面最紧包围矩形直接当写区，该案例会把 219 个已测像素也纳入。

| 合成病例，缺面高度 MAE (mm) | 调和 | 邻边最近 | 邻边中值 | 局部平面 |
|---|---:|---:|---:|---:|
| 231667 新盲样 | 0.0130 | 0.0371 | 0.0618 | 0.0160 |
| 181452 既有 Flash 轨迹重放，仅重新导出 | 0.0529 | 0.0729 | 0.1145 | 0.0618 |

误差用私有 clean-z 栅格在同坐标插值，仅评价高度通道，不是原历史笔画恢复率。两例都不足以选择生成器；下一步要加入带真值笔画的擦除/缺面组合、背面真字反例、独立视角反证和真实扫描。先比较保护约束轻量高度模型与原生局部修复模型，不从全 Mesh 重生成开始。

### 同一射线网格，不同的文字取证

[元谧墓志的实包回放](experiments/yuanmi_handoff_provenance.json)复用两条已记录的 Flash 响应。纯几何组登记 0 个字位；贴图组在完全相同的原始射线摘要下登记 12 个字位（11 个字符、1 个留空）。后者的包内条目全部保留 `texture_available_in_claim_turn`，不会因为有原三角面命中就变成「刻槽已验证」。[独立释文评分](YUANMI_READING_EVAL.md)有 4 个非空误读。资料同时支持两件不同的事：几何能定位，而文字识读仍可能错。

    PYTHONPATH=. python scripts/replay_yuanmi_reader.py --mesh yuanmi.glb \
      --record docs/experiments/yuanmi_flash_actions.json \
      --handoff-audit --out yuanmi-handoff-audit.json

此回放不调用模型。该样本没有损伤任务，不能用来验证修复准确率或授权任何修改。

笔画曲面的接入另见[亚毫米证据标定](RELIEF_CALIBRATION.md)：原始网格未采到的沟槽不能靠放大补回，本节的几何门不授权刻写笔画。

[同证据双真值](RELIEF_AMBIGUITY.md)使用同一个交接包验证两个相反的刻槽连通假设；工程验收通过和历史曲面确定是两件事。

[输入网格来源标记](SOURCE_PROVENANCE.md)：区分源文件内的生成面与观察到的石面，隔离补面命中并保护原网格。
