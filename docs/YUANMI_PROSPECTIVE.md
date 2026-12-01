# 元谧墓志：预先封存的复核实验（还没有模型分数）

此前的小样是事后诊断：12 个框的位置都对上了，11 个读出了字符，但只有 7 个对。复核的重点是**截住已给出但读错的字符**，而非再放大那一个无法判定的字位。新实验先封存位置与参考，再看模型输出。

## 样本与预先封存

- 同一件 [元谧墓志 46.23.2a](https://github.com/artsmia/collection/blob/main/objects/0/739.json)，三个新的正面近景，先导区域与新的三个区域互不重叠；它们只是同一碑的区域留出，不是另一块碑，也不保证能代表严重风化或缺损。
- 每区 3×3 完整字位，合计 **27 字位**。对照石杰[同碑校录第 36 页](https://www.reed.edu/new-frontiers/Reader%20I%20-%20Transcription%20and%20Images.pdf#page=36)及原始纹理列序手工定位，未用模型输出做标注。参考只存入分析端，公开仅留其哈希。禁止给读者参考文本、馆藏名称或人工字框。因同碑释文公开，无法排除模型预训练见过同碑。
- 三个原生 ROI 都以相同 512×512 的射线网格重渲，分别搭配纹理、几何凹凸和有效性。每区三张、总 786,432 像素。本次九张均已渲染和 SHA 校验，每区 262,144 个实测首击；有实测表面不代表实测字槽可靠。
- [输入锁](experiments/yuanmi_holdout_inputs_v1.json)只有相机/像素/哈希；[参考锁](experiments/yuanmi_holdout_lock_v1.json)只有参考文件哈希、来源与 QC 结果，不包含文字标签。只给模型 `reader/` 下单区图像与中性编号，不给 `input_manifest.json`、源文件名、相机坐标或参考。新模型请求数仍为 0。

## 后续 Flash 验证

1. **冻结首读**。三个区域各一次 Flash，使用固定三图、同一提示和上限。原始回复、确切收图与登记后的 bbox 一起保存。由 bbox 定位和原生证据约束先独立检查。仍不读标签。
2. **配对复核非空读数**。同一已登记候选字位给两种复核：独立看图，不显示首读；或同样图像加首读。复核区域由**首读的框**决定，不用参考框喂给模型。动作只允许保留、撤回为未知、或给一个替代字；不改字位、不补初读留空。二维变换不作为新增 3D 证据。各臂挑同一批候选、同调用和同像素预算。两臂都不提供邻字文本或碑的身份。
3. **因果控制与反向错误**。在独立的诊断臂比较原始图与仅遮蔽判别偏旁的图，并配对正确或合理错误的提示字，以检验跟图还是跟提示。这是借鉴 [HisDoc-OCR](https://aclanthology.org/2026.findings-acl.301/) 的视觉与先验分离思想，不把其训练结果套成 Flash 预期收益。遮蔽和候选设计须先冻结、留审计记录，并与主盲测分开统计，不反向选择报告样本。
4. **同覆盖比较**。同时报告误读纠正、误读撤回、正确字符被改错、正确字符被撤回、实际非空数、确切召回及精确率。保留数不同则另比较各区同等数目的均匀保留基线，不拿大量弃答掩盖错误。独立复核不自动成为物理修复真值，交接包仍区分原面定位和文字取证。

## 复现与输出

    OPENBLAS_NUM_THREADS=1 PYTHONPATH=. python scripts/prepare_yuanmi_holdout.py \
      --mesh yuanmi.glb --out yuanmi-holdout

    OPENBLAS_NUM_THREADS=1 PYTHONPATH=. python scripts/prepare_yuanmi_verifier.py \
      --mesh yuanmi.glb --manifest yuanmi-holdout/input_manifest.json \
      --draft draft.json --out verifier-pairs --limit-per-case 3

    PYTHONPATH=. python scripts/score_yuanmi_review.py \
      --reference <private-label-file> --draft draft.json --review review.json \
      --verifier verifier-pairs --out compared.json

复核渲染器对每区使用时间和字符正确性以外的固定规则：按封存的输入哈希和字位 ID 排序，至多挑三个非空字。某字位没有足够原面命中，两臂都跳过，不补抽。两臂共用逐字完全相同的两张 256² 图（原色、凹凸，非方形则留灰边，不拉伸）；独立臂不读另一臂 JSON。只匹配图像/调用预算，不假装额外的提示文本不占语言 token。

评分还会重新计算私有参考文件的 SHA-256，与仓库中的参考锁逐字节比较。事先封存的射线摘要和全部案例必须匹配，字位仅限渲染审计中预先抽中、原面命中达标、两臂图像哈希一致的项目。未抽中或原面不足的字原样计入，两组同覆盖随机基线也只在合格复核子集里抽取，其他字不动。草稿是带 `input_manifest_sha256` 的对象；`cases` 每项包含 `id`、`mesh_sha256`、`raw_sha256`、`view_id`、`glyphs`（已审计的原结构）。每份复核明确绑定 `draft_sha256`、`verifier_audit_sha256` 和 `arm`（`blind` 或 `draft_shown`）。`receipts` 列出每个合格复核调用的样本 `id` 和按提交顺序的 `image_sha256` 列表；缺回执就不计分，保留原输出做检查，不挑一组已返回的项目报告。复核结果的 `cases` 中每项包含 `id` 和 `decisions`，后者用实际 glyph ID 映射到 `{"action":"keep"}`、`{"action":"withhold"}` 或 `{"action":"replace","text":"…"}`。未复核项原样保留。首读结果尚未收集，因此没有准确率或复核有效性结论。
