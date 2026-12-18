# UniHIR 局部编辑 + 碑帖识别 Agent 闭环：进展与专家咨询说明

日期：2026-12-18  
仓库：`G:\GitHub\3D-Lookup`  
用途：给专家快速了解现状、实验结果、已定位的问题，以及希望专家结合近期 Agent / 多模态 / 检索技术给出的方案。

---

## 0. 一页结论（TL;DR）

1. **下游 UniHIR 局部编辑链路已经在 4090 上跑通**：纯 PyTorch SDPA（不装 `flash_attn`）、专家驻留、512/768/1024 ROI、严格 mask 外零像素改动、50-step 流程均有实测记录。问题不在“AR 接口不能跑”，而在上游给不出足够多、足够准的 `submit` 槽位，以及局部生成在真实密集页上仍有质量/接缝问题。
2. **上游 VLM Agent 的核心目标**：对整页拓片先做全图/分片试读，建立“文字序列 + 物理字框”的阅读顺序；再通过 `<检索文献 ↔ 局部确认/纠错>` 的 loop 修正 OCR 错误；最后输出带坐标的三态账本：`submit`（可绘制字符）、`hold`（定位到但未解决）、`blank`（确认无字/完全擦除）。只有 `submit` 允许把字符送入 AR。
3. **loop 已经能跑起来，但正确提交仍为 0**：最新 agent4 `g10` 在真实样例 `FS_12_159_2.jpg` 上得到 134 个槽位，49 个检索答案、349 次序列纠错，最终 `submit=20 / hold=107 / blank=7`，但 **20 个 submit 全部错误（0/20，harm=20）**；上一轮 `g8` 也是 0/21，agent3 `g5` 是 0/18。
4. **当前主矛盾已经不是“语料没有收录原文”**：观佛三昧海经文本已加入语料，检索能返回 49 个答案；问题是**检索答案落到了错误的物理字框/错误的序列位置**，且 loop 没有回到图像做正向复核。
5. **已确认/高度怀疑的三个问题**：
   - **序列位置与物理字框脱钩**：OCR 返回的 `(box, char)` 列表存在框滞后/错位、重复/漏格、跨 tile 合并等问题；`align_retrieve` 却假设 `sequence[idx]` 与语料位置一一对应，导致“文本序列看起来通顺，答案却画到邻格/空格”。
   - **loop 不是真正的视觉闭环**：检索只改写序列里的字符，没有把修正后的字符重新裁剪/渲染给 VLM 做正向确认；`submit` 只要求“裁剪判断没有矛盾”，而 `observed=None`（看不到笔画）也被当成“不矛盾”。g10 的 20 个 submit 里 **19 个 `observed=None`**，唯一有观测字的 1 个也因框错位而答错。
   - **g10 新增的框置换实现有 bug**：只置换了 `bbox`，没有把 `judge`（status/observed/conf）随框一起移动；置换后 `judge` 仍描述旧框，且 `claimed` 只记录源位置、不记录目标位置，可能重复占用同一框；局部 ±3 的贪心交换也修不了全局缺格/多格/整列错位。
6. **希望专家重点给方案的方向**：多模态文档 Agent 的**状态表示与工具接口**、**OCR 框与阅读序列的全局对齐**、**检索假设驱动的主动视觉验证/闭环纠错**、**不确定性/弃答与提交门控**、**近期 Agent 训练/推理技术**（tool-use RL、verifier/critic、self-reflection、test-time scaling 等），以及**可落地的评测与消融设计**。

> 机器区分：下游 UniHIR 局部 AR 在 **4090**（`/root/Workspace/UniHIR`，PyTorch 2.5.1+cu124，无 `flash_attn`）；上游 VLM Agent 实验在 **4094**（`/root/Test`，`llama-server` + `Qwen3.8-27B-UD-Q4_K_S.gguf`，端口 8002，4 个并发 slot）。两者当前通过 ledger / `text_merge` 衔接。

---

## 1. 任务定义与验收口径

### 1.1 输入与输出

- 输入样例：`FS_12_159_2.jpg`，1836×1033，真实碑帖拓片（竖排、自右向左、每列自上而下）。
- 冻结参考：`UniHIR/docs/validation/real_vlm_fs159/frozen_hsr_FS159.json`，由 UniHIR 原生 HSR 示例输出解析得到，129 个损毁/待修复框及字符。**注意：这是冻结 HSR 代理参考，不是人工真值**，指标有噪声，但足以暴露明显错位。
- Agent 输出 ledger（每槽位）：
  - `bbox`、`seq_idx`
  - `damage_type`：`erased` / `partial`
  - `observed_character`：裁剪判断看到的可见字
  - `judge_recovered`、`judge_status`、`judge_conf`
  - `retrieval_answer`、`retrieval_kind`（`exact` / `align`）、`retrieval_round`
  - `disposition`：`submit` / `hold` / `blank`
  - `recovered_character`：仅 `submit` 槽位非空，才允许送入 AR
- 下游 AR 只接受 `submit` 的 `recovered_character`，生成 `text_merge`：
  `<|box_start|>x1,y1,x2,y2,char<|box_end|>`。

### 1.2 评测指标（`run_real_vlm_agent4.py:565-602`）

- `recall_localized`：129 个参考框中，被 agent 槽位以 IoU≥0.25 覆盖的比例。
- `precision_localized`：agent 槽位中，能匹配到参考框的比例。
- `submitted_correct`：`submit` 槽位中，框 IoU≥0.25 且字符简化后等于参考字符的数量。
- `submitted_harm`：`submit` 总数 − `submitted_correct`（错字或框不在参考框上都算 harm）。
- `submitted_char_precision`：`submitted_correct / submitted_n`。
- `recall_submitted_correct`：`submitted_correct / len(ref)`。
- `harmless_overreport`：非 `submit` 槽位且 IoU<0.25 的数量（`hold/blank` 不送入 AR，过报损毁本身无害）。

**关键约束**：`hold` / `blank` 不得携带可绘制字符进入 AR；`submit` 必须同时保证“物理框正确 + 字符正确”。当前下游有像素保护（mask 外零改动），但上游一旦错提交，AR 会把错字画进完好字格。

---

## 2. 下游 UniHIR 局部编辑：已完成与结论

### 2.1 4090 实测（无 FlashAttention）

环境：单卡 RTX 4090 24GB，PyTorch 2.5.1+cu124；`flash_attn` 未安装；使用 `UNIHIR_SDPA_BACKENDS=efficient,math`、`UNIHIR_SDPA_QUERY_CHUNK=128`、`--residency expert`、`--num_timesteps 50`、`seed=42`。权重冻结，不重跑 DGL/HSR。

| 输入 | Flow tokens | AR 时间 | Peak allocated | Peak reserved | 输出 |
|---|---:|---:|---:|---:|---|
| 512×512 ROI | 1,024 | 93.724 s | 17.816 GiB | 18.236 GiB | `roi_512.png` |
| 768×768 ROI | 2,304 | 94.104 s | 18.042 GiB | 19.309 GiB | `roi_768.png` |
| 2048×1152 整页 | 9,216 | 709.559 s | 19.922 GiB | 22.684 GiB | `roi_full.png` |

官方缓存标注页：128 个框 → 11 个 ROI（1 个 1024² + 10 个 512²），总 14,336 Flow tokens。50-step 整页 local 已完成，mask 外改动像素为 0（composite 与保存 PNG 都校验）。详细记录见：

- `UniHIR/docs/validation/local_ar_p1_4090/report.md`
- `UniHIR/docs/validation/4090.md`
- `UniHIR/docs/local_ar_protocol.md`

### 2.2 路由与质量结论

- 密集页（128 框）的 local token 估算反而高于 full，因此 `auto` 默认路由到 full；local 作为稀疏页/强制诊断模式。
- 36h 实验与 Track C 结果（`UniHIR/docs/repair_experiments/36h_local_ar_plan.md`、`benchmarks/stele_joint_eval/results/JOINT_EVAL_REPORT.md`）：
  - 6 张核心碑刻、50 步、GT 上限 `C4`：`full` 的 `outside_mae=2.698`、`stroke_pres_mae=9.898`、`dmg_psnr=10.28`、耗时 4671.2s；`local_phase_b` 为 `0.074`、`0.090`、`12.20`、374.2s。局部编辑在“mask 外保护”和速度上优势明显。
  - 但 VLM 账本臂 `C1/C2/C3` 实际只有 3/1/2 个 accepted，瓶颈在上游提交覆盖率，不在 AR 接口。
- **局部生成仍有质量负结果**：`UniHIR/docs/repair_experiments/iterative_local_hsr.md` 记录 6 轮 local redraw（每轮 105 框、15 ROI、19,712 tokens、约 880–1013s/轮），使用未标记原图裁剪作为条件时，输出仍出现矩形/瓦片状局部伪影；去掉蓝框/标准字视觉提示并不能解决。结论：下一轮要改的是 edit-mask / 生成条件设计，而不是只改 prompt。另：`external_understanding.py` 的 `run_external_ar(..., local_phase_b)` 当前设 `mask_hint=True`，因为冻结 BAGEL 在蓝框+标准字条件下训练；未标记 crop 在 S2/S3 上出现过局部亮像素比例为 0 的空白格。

### 2.3 下游接口审计发现（需要修）

`UniHIR/external_understanding.py:51-58` 的 `ledger_to_external_records()` 当前逻辑：

- 有 `recovered_character` → `accepted`
- 否则 `damage_type != intact` 且 `observed_character` 非空 → 也直接 `accepted`，`target = observed`

它**没有检查 `disposition == "submit"`**。这意味着 agent 账本里 `disposition="hold"` 但带有部分可见字的槽位，仍会被 adapter 接受并写入 `text_merge`，绕过三态门控。需要在下游入口强制 `submit-only`（或显式定义 partial-observed 的独立策略并重评），否则上游“只提交 submit”的约束在端到端链路上是漏的。

---

## 3. 上游 VLM Agent 当前实现

### 3.1 推理环境与成本

- 机器：4094；`llama-server` 加载 `/root/eval_work/models/qwen38/Qwen3.8-27B-UD-Q4_K_S.gguf` + `mmproj-F16.gguf`，`--port 8002 -c 65536 -np 4 -b 4096 -ub 2048 -fa on -t 8 -ctk q8_0 -ctv q8_0`（这里是 llama.cpp 的 `-fa on`，不是 UniHIR 的 FlashAttention）。
- `temperature=0`，`enable_thinking=false`；图像 JPEG quality 88；4 线程并发。
- 当前整页一次约 526 次 VLM 调用、88k prompt tokens、43k predicted tokens、873.8s（约 14.6 分钟），其中 505 次是逐格裁剪判断。

### 3.2 agent4 流程（`benchmarks/stele_joint_eval/run_real_vlm_agent4.py`）

1. **全局分片试读**（`:191-245`）
   - 3×3 重叠 tile：x slabs `(0,700),(580,1280),(1160,W)`；y slabs `(0,410),(350,740),(680,H)`。
   - `TURN1` 要求列出每个字格，按“从右列到左列、每列从上到下”，输出 `box`（0-1000 归一化）、`char`、`status`（intact/partial/erased）、`conf`。
   - 若输出 `<25` 字重试一次；仍少则横向切半再 OCR。
   - 所有 tile 结果按 `conf` 降序，IoU<0.35 去重；按框中心 x 聚类列（`|cx-col.cx| < 32`），列从右到左、列内从上到下排序，得到 `sequence`。
   - g10：504 个初始 cell，28 列，12 次 VLM 调用。

2. **逐格裁剪确认**（`:247-324`）
   - 对 `sequence` 中每个 cell，裁剪 bbox 外扩 45% 宽 / 35% 高，宽度不足 384 时 Lanczos 放大（最多 2×）。
   - `CONFIRM` prompt **不显示任何候选答案**，只问中央目标字，返回 `status/observed/recovered/conf`。
   - 505 次调用（含 review 新增 1 格）。
   - g10 新增“先框置换、再改字”：
     - 用 `judge.observed or judge.recovered` 建 `glyph_src`（conf≥0.6）；
     - 对 tile OCR 字与 judge 字不一致的位置，在 ±3 邻域找“judge 读到该 tile 字”的源位置，把源 bbox 换给目标位置；
     - 然后对未置换位置，用 judge 的高置信结果改写 `c["char"]`。
     - g10 日志：`box permutations=72, relabels=287`。

3. **检索 ↔ OCR 纠错 loop**（`:326-462`，最多 3 轮）
   - `flagged`：`judge.status != intact` 或 `char is None` 或 tile `status != intact` 或 `conf < 0.75`。
   - `exact_retrieve(idx)`：取目标前后各 5/3/2 个非空字符，构造 `before + "□" + after`，调用 `JointRetriever.search_with_status`；仅当 `status=="unique"` 且答案是单个 CJK 时返回 `kind="exact"`。
   - 否则 `align_retrieve(idx)`：
     - 取前后各 5 个字符拼成 `query_text`，BM25 `search_text(top_k=10)`；
     - 从 query 中抽 3-gram，在候选 chunk 的 `norm_text` 中找出现位置，生成 `(chunk_id, offset)` 假设；
     - 对每个 offset，用 `idx±8` 窗口比较已知字（tile OCR 字或 crop judge 字任一匹配即算 match），要求 `known>=6` 且 `matches >= max(5, 60% * known)`，取 match 最多的一个；
     - 用该语料窗口覆盖 `sequence` 邻域中不一致的字符（`source="retrieval_align"`），返回 `txt[ans_pos]`。
   - 每轮只处理尚未有答案的 `flagged` 槽位；答案缓存，后续轮不再复核。
   - g10：round 0/1/2 答案累计 23→36→49（+23/+13/+13），`retrieval_align` 纠错 62 次。

4. **overlay review**（`:464-501`）
   - 每个 tile 把当前 flagged 框画红框，问 VLM 是否漏掉残损字；新框再走 `CONFIRM`。
   - 新槽位 append 到 `sequence` 末尾（不重排阅读顺序），也不加入 `flagged`，因此不会进入检索 loop，只能 `hold/blank`。

5. **三态处置**（`:503-538`）
   - `submit`：有 `retrieval_answer`，且 crop judge 的 `observed` 与答案不矛盾（`observed=None` 也算不矛盾）。
   - `blank`：judge `status=="erased"` 且 `observed is None`。
   - 其余 `hold`。
   - 输出 `ledger4.json`、`summary4.json`、`overlay_agent4_vs_frozen.png`。

### 3.3 之前的 agent 变体（用于理解演进）

- `run_real_vlm_agent2.py`：tile OCR → 每格裁剪 → overlay review → 裁剪后再检索（不是 loop）；三态处置；本次工作区还加了多宽度精确检索 + BM25 fuzzy anchor fallback，并把 submit 门收紧为 retrieval-unique only。
- `run_real_vlm_agent3.py`：global-first；检索先提出候选，再把候选放进裁剪确认 prompt；结果 `retrieval_unique_flagged=0`，18 个 submit 全错，存在候选锚定/附和问题。
- `run_real_vlm_agent4.py`：当前主线；裁剪确认不显示候选，检索后再纠错序列，试图做“检索 → 纠错 → 再检索”的 loop；g10 加了框置换。

### 3.4 语料修复

- `benchmarks/stele_joint_eval/add_text_to_corpus.py`：把《佛说观佛三昧海经》文本追加进合并语料 `_merged_chunks.jsonl`，按 300 字窗口 / 240 stride 切块；`norm_text = to_simplified(compact(piece))`，与既有 corpus builder 一致。
- 之前漏了 `compact`（保留标点），导致跨句 exact 查询失败；已修复并重建该经文 chunk。清洗后的原文约 81,230 字，关键句已核对。
- 语料现在能支持 49 个检索答案，说明“原文缺失”不是当前唯一瓶颈；但版次差异、异体字/繁简（如 說/说、眾/衆、爾/尔）仍会给精确匹配和窗口对齐带来噪声。

---

## 4. 实验结果总表（真实样例 `FS_12_159_2`）

| 运行 | 代码/配置 | sequence / slots | 处置（submit/hold/blank） | 检索答案 / 纠错 | 局部化 recall / precision | submit 正确 | Wall / calls | 备注 |
|---|---|---:|---|---:|---|---:|---:|---|
| agent2b | 裁剪确认 + 后续检索 | 90 slots | 未按三态；accepted=82 | — | 0.3876 / 0.5000 | 字符匹配 10/50（matched） | 848.9s / 450 | 旧参考 129；`char_acc_on_matched=0.20` |
| agent2c | agent2 变体 | 104 slots | 未按三态；accepted=104 | — | 0.3178 / 0.3462 | 字符匹配 12/41 | 870.6s / 557 | 离线重评 `agree conf≥0.8`：submit 41，正确 1，harm 40 |
| agent3 g5 | 候选进入 crop prompt | 42 slots | 18 / 23 / 1 | retrieval_unique_flagged=0 | 0.1550 / 0.3810 | **0/18** | 1009.4s / 313 | 候选锚定，不可作为最终方案 |
| agent4 g8 | HEAD `de24a35`，loop 无框置换 | 507 seq / 141 slots | 21 / 113 / 7 | 47 / 414（crop 360 + align 54） | 0.4806 / 0.4043 | **0/21** | 885.7s / 530 | loop 能收敛答案，但提交全错 |
| agent4 g10 | 工作区版本，加框置换 | 505 seq / 134 slots | **20 / 107 / 7** | **49 / 349（crop 287 + align 62）** | **0.4496 / 0.3955** | **0/20** | 873.8s / 526 | 72 次 box permutation，287 次 relabel；仍全错 |

补充：

- `agent_g10_summary.json` / `agent_g10_ledger.json` 已从 4094 复制到本目录，便于离线检查。
- 最早 agent v1 使用 270 框参考，指标口径不同，不放入上表直接比较（记录：proposals 37、slots 25、accepted 25、box_matched_iou025 41、char_correct_of_matched 11、wall 178.3s）。
- 离线重评 `disposition_rescore.json` 说明：crop judge 置信度本身不是可靠正确性证据。agent2b `conf≥0.8` 且不要求一致时 submit 37、正确 7、harm 30（precision 18.9%）；agent2c `agree` 策略 submit 41、正确 1（2.4%）。因此后来把 submit 门收紧为 retrieval-unique only 是有依据的。

### 4.1 g10 关键细查

对 `agent_g10_ledger.json` 与 129 个参考框做 IoU≥0.25 匹配：

- 134 个槽位中，只有 **57 个**能匹配参考框；其中：
  - `observed_character` 正确 **11/57**；
  - `retrieval_answer` 正确 **2/57**。
- 20 个 `submit` 中：
  - **14/20 与任何参考框的 IoU 都为 0**（主要落在 seq_idx 482–503 的左侧区域，如 bbox `[108,729,185,778]`、`[59,41,129,102]`、`[24,680,101,729]` 等）；
  - 6/20 虽与参考框重叠，但字符错误：例如 seq 362 答“说”而参考框为“所”；seq 363 答“者”而参考框为“說”；seq 465 答“诸”而参考框为“生”；seq 466 答“菩”而参考框为“因”；seq 457 答“一”而参考框为“欲”；seq 460 答“文”而参考框为“於”；
  - **19/20 的 `judge.observed` 为 `None`**（judge 状态多为 erased），唯一有观测字的是 seq 363，judge 读到“者”、检索也答“者”，但框对应参考“說”，说明是框错位而非字符判断对。
- 序列文本本身在 450–504 附近是接近原文的通顺句子（含“文殊师……唯願世尊加我……勿疑文殊师……”），检索答案拼起来也像原文；但这些序列位置对应的 bbox 却在左侧 `x=24..185, y=680..927` 区域，且与参考损毁框零重叠。**这强烈说明：文本序列的检索/纠错能跟上原文，但物理框和序列位置没有绑定正确。**

> 注意：冻结 HSR 参考本身不是人工真值，可能漏框/错字；但 14/20 submit 框完全不在参考框上、且 20/20 字符错误，仍足以判定当前提交不可用。

---

## 5. 诊断：为什么 loop 没有带来正确提交

### 5.1 主因：OCR 框与阅读序列不是一一对应

- 全图试读来自 3×3 重叠 tile，每个 tile 独立输出 cell 列表；后续按 IoU 去重、按 x 中心聚类列、列内按 y 排序。这个流程会产生：
  - 框相对字符列表整体滞后一格（之前已观察到“瓦片 OCR 的框普遍偏半格/滞后一格”）；
  - 重叠区重复/漏格、跨列合并、空列/空格漏检；
  - 列聚类阈值 32px 对倾斜/不等距版面不稳；
  - review 新增框 append 到末尾，破坏阅读顺序。
- `align_retrieve` 的核心假设是：存在 `offset` 使 `sequence[idx]` 对应语料 `txt[offset+idx]`。一旦 sequence 中多一个/少一个 cell，或某格框错位，这个假设就失效。`exact_retrieve` 的多宽度 flank 只能容忍字符错误，不能容忍“缺格/多格/顺序错”。
- g10 的框置换是在这个错误假设上打补丁：
  - 只允许 ±3 邻域交换，无法修复整列/全局 off-by-one；
  - 只在“tile 字 ≠ judge 字”时触发，且按字面值找源位置，重复字/错读字会配错；
  - 只换 `bbox`，**不换 `judge`**（见 5.3），导致后续证据与框不一致；
  - `claimed` 只标记源位置，不标记目标位置，同一 bbox 可能被多次分配。
- 因此会出现：`sequence_chars` 里文本大致正确、检索也能答出原文下一个字，但答案绑定的 bbox 是邻格/完好格/错列。

### 5.2 次因：loop 只有“文本改写”，没有“视觉复核”

- `align_retrieve` 从语料窗口改写 `sequence[j]["char"]`，然后下一轮用改写后的序列继续检索；**从未把改写后的字符/候选重新渲染或裁剪给 VLM 看**，也没有验证“这个 bbox 里是否真的像这个字/是否真的是损毁格”。
- `submit` 的条件是“有检索答案 + `observed` 不矛盾”。`observed=None` 表示裁剪判断没看到笔画（erased），并不是“确认了这个字”。g10 20 个 submit 里 19 个是 `observed=None`，实际变成了“只要检索有答案就提交”，失去了视觉闸门。
- 检索本身也不够稳：
  - `align_retrieve` 只取单个 best offset，阈值 60%，没有 top-2 margin / 多候选一致性 / 全局唯一性检查；
  - 只从 BM25 top-10 生成 offset，长文/重复套话/版次差异可能选错 passage；
  - 3-gram 偏移生成在 OCR 错误多时噪声大；
  - 用单个窗口一次性改写邻域多个字符，错误会传播；没有“改完后重新对齐、分数提高才接受”的接受准则；
  - exact 查询要求目标前后都有字，页边/列首列尾容易失败；异体字/版次差异没有统一处理。

### 5.3 已确认的代码缺陷（g10 工作区版本）

`benchmarks/stele_joint_eval/run_real_vlm_agent4.py:281-324`：

1. **置换只搬 bbox，不搬 judge**：`new_boxes[i] = orig_boxes[s]` 后，`c["judge"]` 仍是原位置 i 的裁剪结果（描述旧框里的字），而 `c["char"]` 保留位置 i 的 tile 字。后续 `permuted` 位置直接跳过 relabel，但 disposition 仍拿旧 `judge` 与新检索答案比较；这会让“矛盾判断/blank/partial”全部失真。
2. **`claimed` 只记录源 s，不记录目标 i**：多个目标可以指向同一源框；同一物理框可能被重复分配给多个槽位。
3. **置换不是全局一一匹配**：贪心按序列顺序找第一个未 claimed 的源，不保证全局最优，也不处理“目标框本身被别的位置需要”的冲突。
4. **review 新增框不进入阅读顺序/检索 loop**：append 到 sequence 末尾，邻居关系错误；虽然不会 submit（因为不在 flagged），但会污染后续 `sequence_chars` 和统计。
5. **下游 adapter 漏检 disposition**：见 2.3，`external_understanding.py` 会把 hold + observed 的槽位 accepted，需一并修复。

### 5.4 其他可能因素（待验证）

- 裁剪判断本身在真实拓片上的可靠度有限：高置信度仍可能错；`observed=None` 可能把完好格误判为 erased（g10 很多零重叠 submit 可能是这种 false positive）。
- 参考框集合（129）是 native HSR 输出，不是人工 GT；部分“漏检”可能是参考本身的问题。需要小规模人工核对子集来区分“agent 错”还是“参考错”。
- 局部 AR 下游对错误字符/错误框不会自动拒绝；端到端质量还取决于局部生成接缝（见第 2 节负结果），但当前端到端首先被上游 0 正确提交卡住。

---

## 6. 希望专家重点给建议的问题

我们想要的不只是综述，而是**可落地的方案**：状态怎么表示、工具怎么设计、loop 怎么收敛、怎么评测、先做哪个实验。建议专家围绕以下问题给建议（可附近期论文/开源项目/技术路线）：

### Q1. 多模态 Agent 的状态表示与工具接口

- 应该用自由 ReAct 工具调用，还是受约束的状态机/工作流（读取 → 对齐 → 检索 → 验证 → 提交）？
- 每个工具应该返回什么结构化状态？如何把“物理框/网格 cell/字符假设/证据/置信度/是否已提交”组织成不会丢身份的 record（例如以 cell_id 为主键，而不是并行数组）？
- 如何设计可调试、可回放、可单步断言的 agent state / ledger？近期 tool-use agent 框架里有哪些值得借鉴的做法？

### Q2. OCR 框与阅读顺序的全局对齐

- 对竖排拓片，如何从 VLM 分片 OCR 结果得到**全局一致的 cell 网格**？推荐：
  - 经典版面分析 + 周期 lattice / 列检测 + DP 对齐；
  - 检测框集合与阅读序列的全局匹配（Hungarian / 最小费用流 / 序列对齐 / set prediction）；
  - 让 VLM 直接输出整页结构/列索引/格索引，而不是只给 bbox；
  - 多 tile 重叠区的一致性融合（框聚类 + 字符投票 + 网格约束）。
- 如何处理漏格、多格、合并框、重复框、整列错位、框滞后一格？在 OCR 错误和缺失同时存在时，怎样保证 `sequence` 与 bbox 一一对应且单调？

### Q3. 检索假设驱动的闭环视觉纠错

- 用户的核心诉求是“容忍 OCR 错误，最关键的是 loop：模糊检索出来时回去能复核纠正 OCR 错误”。如何设计真正的 loop：
  - 检索返回候选 passage / 候选字符 + 对齐位置 + 置信度/margin；
  - 回到图像：裁剪目标框及其上下文，用**不锚定**的方式验证（例如多候选对比、残笔/字形一致性、遮挡测试、重新 OCR、邻字一致性）；
  - 修正后重新检索，定义接受/回滚/停止条件；
  - 如何避免把候选答案直接塞进 prompt 造成附和（agent3 的教训），同时又能利用文献先验？
- 近期有哪些 verifier / critic / self-reflection / process reward / tool-use RL 技术适合这种“OCR + 检索 + 图像复核”的 loop？在不能大规模微调（或只能小规模适配）的约束下，哪些最可行？

### Q4. 检索与古文献鲁棒对齐

- 面对 OCR 错字、异体字、繁简、版次差异、套话重复，推荐什么对齐/检索方法？
  - 全序列半全局对齐（允许 gap/mismatch） vs 局部窗口 BM25；
  - 字符级/词级 edit distance、n-gram 索引、embedding 检索、LLM rerank 的组合；
  - 如何给出“唯一且可信”的答案（uniqueness + margin + 多 passage 一致性）？
- 如何把检索到的原文窗口转成对 OCR 序列的纠错，同时避免把正确 OCR 改坏？如何检测“检索对但物理框错”的情况？

### Q5. 提交门控、不确定性与评测

- 三态 `submit / hold / blank` 的门控应该怎么定？在“完全擦除格”上，视觉无法确认字符，只能依赖检索；此时如何区分“可安全提交”与“宁可 hold”？
- 除了 frozen HSR 代理指标，建议怎样构建小而可信的评测集/分阶段指标（定位、阅读顺序、框-字绑定、检索命中、纠错收益、提交精度/覆盖率、端到端 AR 质量）？
- 如何设计消融，分别隔离：box 错位、OCR 错字、检索错配、视觉验证缺失、门控过松？是否需要合成/受控扰动数据（人为平移框、删格、改字）做单元级测试？

### Q6. 近期 Agent 新技术与路线选择

请专家结合 2024–2026 年多模态 Agent / Document AI / tool-use / RAG / verifier 方向，判断哪些技术值得引入、哪些是过度设计，并给出优先级（P0/P1/P2）与预期收益。特别欢迎：

- 多模态文档 Agent 的 tool API / state machine 设计；
- GUI/文档 Agent 的规划、验证、回滚、记忆机制；
- 视觉 grounding / set prediction / layout-aware OCR 后处理；
- 检索增强的 OCR 纠错与主动学习；
- 小模型/大模型分工（Qwen3.8-27B GGUF + CPU 检索，是否有必要引入专用 OCR/检测器/嵌入模型）。

### 约束与偏好

- 当前全本地推理，无外部 API；4094 单机 `llama-server` 4 并发 slot，Qwen3.8-27B GGUF；CPU 检索；UniHIR 在 4090 单独跑。若方案需要新模型/训练/外部服务，请标注资源与成本。
- 当前整页约 526 次 VLM 调用、约 15 分钟；希望方案不显著增加调用数，或能说明为什么值得增加。
- 下游契约：只有 `submit` 可进入 AR；mask 外像素必须保持 bit-identical；`hold/blank` 不得绘制猜测字符。
- 参考指标有噪声（frozen HSR 非人工 GT），请把评测改进纳入方案。

---

## 7. 代码与数据地图

### 7.1 本地仓库（相对 `G:\GitHub\3D-Lookup`）

| 路径 | 说明 |
|---|---|
| `benchmarks/stele_joint_eval/run_real_vlm_agent4.py` | 当前主线 agent；g10 使用工作区未提交版本（框置换在 `:281-324`） |
| `benchmarks/stele_joint_eval/run_real_vlm_agent2.py` | 裁剪优先基线；工作区有未提交的多宽度检索/fuzzy anchor/门控改动 |
| `benchmarks/stele_joint_eval/run_real_vlm_agent3.py` | 候选进入 crop prompt 的负结果版本 |
| `benchmarks/stele_joint_eval/run_real_vlm_agent.py` | 最早 agent v1 |
| `benchmarks/stele_joint_eval/retrieval_eval.py` | `JointRetriever`：多 gap 通配、完整候选唯一性、BM25/n-gram |
| `benchmarks/stele_joint_eval/add_text_to_corpus.py` | 追加经文语料，保持 `to_simplified(compact(...))` 口径 |
| `benchmarks/stele_joint_eval/run_real_vlm_ar.py` | 用 agent ledger 驱动 UniHIR full/local AR |
| `UniHIR/external_understanding.py` | ledger → `ExternalRepairRecord` → `text_merge`；注意 `:51-58` 的 submit-only 漏检 |
| `UniHIR/docs/validation/real_vlm_fs159/frozen_hsr_FS159.json` | 129 框冻结参考（评估用，不展示给 agent） |
| `UniHIR/docs/validation/real_vlm_fs159/agent_g8_ledger.json` / `agent_g8_summary.json` | g8 基线结果（HEAD `de24a35`） |
| `UniHIR/docs/validation/real_vlm_fs159/agent_g10_ledger.json` / `agent_g10_summary.json` | g10 最新结果（本次从 4094 复制） |
| `UniHIR/docs/validation/real_vlm_fs159/disposition_rescore.json` | agent2b/c 离线门控重评 |
| `UniHIR/docs/validation/local_ar_p1_4090/report.md` | 4090 局部 AR P0/P1 实测 |
| `UniHIR/docs/local_ar_protocol.md` | local AR 协议、命令、auto/local 路由 |
| `UniHIR/docs/validation/4090.md` | 4090 专家驻留/SDPA 完整实测 |
| `UniHIR/docs/repair_experiments/36h_local_ar_plan.md` | 36h 局部化实验与决策 |
| `UniHIR/docs/repair_experiments/iterative_local_hsr.md` | 6 轮 local-HSR 负结果与伪影记录 |
| `benchmarks/stele_joint_eval/results/JOINT_EVAL_REPORT.md` | Track A/B/C 联合评测总报告 |

### 7.2 远端路径

- **4094（VLM Agent）**
  - 工作目录：`/root/Test`
  - 模型：`/root/eval_work/models/qwen38/Qwen3.8-27B-UD-Q4_K_S.gguf`
  - 合并语料：`/root/eval_work/results/qwen38_27b/_merged_chunks.jsonl`
  - 冻结参考：`/root/eval_work/results/frozen_hsr_FS159.json`
  - g10 输出：`/root/eval_work/results/real_vlm_agent_g10_fs159/`
  - g10 日志：`/root/eval_work/results/real_vllm_agent_g10_fs159.log`（文件名有 `vllm` 拼写，实际是 VLM）
  - g10 复现命令：
    ```bash
    ssh 4094 'cd /root/Test && python3 -u -m benchmarks.stele_joint_eval.run_real_vlm_agent4 \
      --image /root/Test/UniHIR/examples/FS_12_159_2.jpg \
      --chunks /root/eval_work/results/qwen38_27b/_merged_chunks.jsonl \
      --reference /root/eval_work/results/frozen_hsr_FS159.json \
      --output /root/eval_work/results/real_vlm_agent_g10_fs159 \
      --workers 4'
    ```
- **4090（UniHIR 局部 AR）**
  - 代码/权重：`/root/Workspace/UniHIR`，`/root/Workspace/UniHIR/UniHIR`
  - 环境：`.venv`，PyTorch 2.5.1+cu124，无 `flash_attn`
  - 样例：`examples/FS_12_159_2.jpg`，缓存标注 `examples/FS_12_159_2.txt`
  - 输出：`results/local_ar_p1` 等（见上述报告）

### 7.3 当前工作区状态

- `git status`：`run_real_vlm_agent2.py`、`run_real_vlm_agent4.py` 有未提交修改；`agent_g7_ledger.json`、`agent_r2_ledger.json` 为未跟踪文件；本次新增 `agent_g10_ledger.json`、`agent_g10_summary.json` 和本说明文档。
- g8 对应提交 `de24a35`；g10 结果来自当前工作区未提交版本，因此**复现 g10 需保留工作区改动或先提交**。
- 当前没有 agent 端到端自动化测试；只有 `py_compile`、真实样例运行和离线 ledger 分析。下游有 SDPA/规划/像素保护等 CPU 测试记录。

---

## 8. 建议的下一步（在专家方案到来前可先做的止血项）

> 以下不是最终方案，只是避免继续在错误状态上叠加启发式的最小步骤；优先级可由专家调整。

1. **P0：冻结基线 + 修复明确 bug**
   - 保留 g10 ledger 作为对照，不覆盖输出目录。
   - 修 `external_understanding.py` 的 `submit-only` 门控，防止 hold 槽位进入 AR。
   - 修 `run_real_vlm_agent4.py` 框置换：要么把 judge 随框移动并做全局一一匹配，要么先禁用置换、把 `bbox` 作为不可变主键重构 record。
   - 把 `sequence` 从并行数组重构为以 `cell_id` 为主键的 record 列表，所有证据（tile OCR、crop judge、检索对齐、最终字符）都绑定同一 `cell_id`。

2. **P0：增加可诊断日志与单元测试**
   - 每次运行保存：原始 tile OCR 结果、去重/分列过程、每个 cell 的 box/char/judge、置换映射、检索 top-k offset/分数/margin、每轮纠错前后字符、最终 disposition 原因。
   - 用合成测试覆盖：框滞后一格、缺格、多格、重复框、review 追加、检索唯一/歧义、observed=None 提交门控、adapter submit-only。
   - 先做“框-序列绑定正确率”的独立指标，避免所有指标混在一起看不出是定位错还是 OCR 错。

3. **P1：先解决全局网格/序列对齐，再谈纠错**
   - 评估全页 cell 网格检测（列/行周期、lattice、连通域）与 VLM tile OCR 的融合；或用 DP/Hungarian 将 tile 检测框全局分配到阅读序列。
   - 对每个槽位做“框是否在参考框上 / 序列是否单调 / 相邻框间距是否合理”的 sanity check；不满足则 hold，不要进入检索。
   - 重跑前先离线验证：仅把 g10 的 bbox 换成参考框（oracle box）时，检索答案正确率能到多少；以此判断是框错还是字符/检索错。

4. **P1：把 loop 改成“检索提出 → 图像复核 → 接受/回滚”**
   - 检索返回候选 passage + 对齐分数 + margin；只在唯一/高 margin 时提出修正。
   - 对目标框做盲裁剪复核（不让候选直接锚定），或做多候选对比/残笔一致性检查；不能把 `observed=None` 当作提交依据。
   - 修正后重新检索，只有分数提升且视觉不矛盾才保留，否则回滚。
   - 对于真正 erased 的格子，考虑“检索唯一 + 框已确认是损毁格 + 上下文对齐 margin 足够”才允许 submit；否则 hold。

5. **P2：评测升级与第二样例**
   - 人工核对 20–30 个框，建立小规模可信 GT；区分“参考错”和“agent 错”。
   - 在第二张真实碑帖上复测，避免只针对 FS_12_159_2 调参。
   - 按专家建议选择 1–2 个近期 Agent 技术做受控消融，而不是同时堆叠。

---

## 9. 给专家的一句话总结

**下游 UniHIR 局部编辑已经能在 4090 上以纯 PyTorch SDPA 跑通并严格保护 mask 外像素；当前端到端瓶颈在上游 VLM Agent：它能做全图试读和检索 loop，但 OCR 框与阅读序列错位、检索纠错没有回到图像做正向验证、提交门控把“无观测”当“不矛盾”，导致最新 g10 的 20 个 submit 全部错误。请专家重点针对“多模态文档 Agent 的状态/工具设计、框-序列全局对齐、检索驱动的视觉闭环验证、不确定性门控与评测”给出一套可落地的近期技术方案。**
