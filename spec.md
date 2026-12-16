# 3D-Lookup — Qwen4 自我改进与可信评测 SPEC (R3)

版本：2026-12-07；审计基线 `c3d405cec280bda0d6fd54a540f107bc47b15774`。
执行者：3090 服务器上的 OpenCode + 本地 Qwen4-35B-A3B。该文档是执行合同，不是实验结果。

## 0. GOAL

建立可长期迭代的、训练无关的高精度三维 Mesh 取证 Agent。对未知 Mesh 和未知任务，模型必须能够自主选择目标、查询原生几何或按需重渲染、利用历史证据、验证/否定候选解释并正确停止。输出面级定位、实读/推断/未读、损伤及可审计的下游修复任务包。不能直接修改源 Mesh。

当前第一目标不是增加工具数量，而是让**每次改动在真实模型、独立评测和固定预算下产生可验证收益**。保留 B6、现有 Active V2 和旧轨迹作为对照；允许简化甚至删除无用模块。主要架构仍为 single agent + deterministic Mesh kernel + independent evaluator。无需重建 3D，不把点云作为主要输入；不训练 encoder，不引入额外常驻 GPU 模型。研究价值（主观评分）：AI 9/10，动态 agent 8/10（不同证据会改变下一步与停机条件）。

### 0.1 运行约束

- 仓库 `/root/Workspace/3D-Lookup/project`；实际模型服务以 `GET /v1/models` 为准，既有可用 FreeToken 服务为 `http://127.0.0.1:8000/v1`，OpenCode 模型 `freetoken/qwen4-35b-a3b`；Python `/root/miniconda3/envs/stele-qwen38/bin/python`。不输出密钥或将其纳入提交。
- 3090 24GB、约 251 GiB RAM、双 NUMA Xeon Silver 4210R。保留当前服务，禁止 kill/reinstall/改驱动/重下权重；README 中的 vLLM BF16 PLE / W4A16 路线仍需独立验收，不替换正在工作的 FreeToken UD-IQ4_XS+DFlash2。
- 单 GPU API 排队串行：OpenCode 编辑期、被测 Agent 推理期互斥或共享明确的请求锁；CPU 数据准备、指标计算可以并行。实测内存 cgroup、NUMA、线程、PCIe，先 profile 后优化。上下文 64K 是否有效以服务实际配置为准。
- 自我改进是代码/提示/工具策略改进，不是权重训练。Coding agent 允许在候选 worktree 改产品代码；运行时取证 Agent 仅有只读几何/受控检索权限。评估器、私有 GT、保留集、真实源数据、服务配置不能由 coding agent 修改。默认不推 main、不自动合并、不访问未经批准的网络服务。
- 不执行 `git checkout -- .`、`git clean -fdx`、`rm -rf` 等全局破坏性回滚；每轮独立 worktree、唯一 run_id，保留失败日志、patch 和产物。检查现有未提交修改，禁止覆盖。

## 1. P0：先修评测与闭环，禁止继续用旧脚本无人值守

### 1.1 审计与复现

阅读 `docs/agent/ACTIVE_MESH_AGENT.md`、`docs/agent/SELF_IMPROVEMENT.md`、`deploy/3090/self-improve.sh`、`stele3d/active/{runtime,geometry,planner,memory,trajectory}.py`、`adapter.py`、`policy.py`、`evaluate.py`、`review_*`、`handoff.py`、现有测试与历史 runs。冻结实际 git SHA、权重哈希、推理服务版本、模板、量化、reasoning、解码配置、seed（若服务支持）、API 版本、语料、几何数据、评估版本。现有 77 项通过是提交记录，不是实际本机复测。

现有 curve01/ plain01/ erase01/ corpus01 只是公开开发轨迹。登记 16/25/14/14 字位不是识读正确数。plain01、erase01、corpus01 的实际终态均为 budget_exhausted；文档叙述 ambiguous 不能替代机器终态。现有 M3 = 有出处的验证比例不是反证正确率。旧 script 仅用 exit code+单测+diff 决定 keep，没有真实 before/after；也没有独立提交/评估保护。立即替换其验收逻辑。

### 1.2 评测数据三层

- `smoke`：旧 fixture、固定轨迹、API 单/多图、暂停恢复、预算、恶意参数和工具错误；只用于工程回归。
- `dev`：初始建议 12 个快速 mesh/task 单元 + 24 个成对反事实组；扩展至至少 40 个独立合成实体，覆盖平面/曲面、随机非语料文字、异字体/异书体、深浅刻、磨平、裂纹、剥落、孔洞、贴图/几何冲突、遮挡、采样/网格密度不足、物理单位未知。禁止每轮同一个 plain01；每组所有变体同一 split。另设 10–20 个真实局部开发 ROI（按资产分组）。
- `holdout`：建议至少 30 个未见合成实体+若干真实资产；由独立操作者或独立 evaluator 账户保管并最后一次揭盲。可先做规模较小的锁定集，明确置信区间及不足。按碑/实体/源扫描/字体模板族/语料来源拆分；同一碑不同角度、简化版本、裁切均不可跨 split。评估者可读 GT，coding agent 和取证 agent 都不可读；根用户同宿主只读文件并非强隔离，应另用非特权用户/容器/独立主机，holdout 放外部受控存储；未实现隔离时只称 dev 结果，不能称独立盲测。

生成器和评估器分离。不能把候选字体模板与合成 GT 使用同一字体、变换参数甚至同一位图而声称泛化。设计两套生成器/多字体、手工字体变形和真实扫描人工校核；固定生成参数与标签摘要，仅记录必要的公开 case manifest，不泄漏测试答案。现有 36 方前端 demo 有公开锁定 GT/规则/轨迹，作为工程 demo，不作独立真实模型 benchmark。

每个 case 至少包含 asset_id、mesh_sha256、task_id、task_type、允许工具/模态、预算、split、unit、来源与标注质量、可判读/不可判读/未知标记（评估端私有）、面级/字位标签及候选标签。真实碑文释文只能作为历史文本标签；不自动等同当前石面可见字。真实缺损缺乏原貌时不生成伪 GT，标未知；独立抽查定位、证据物理可见性和专家释读。禁止同一 Qwen4 自打分作为主指标。

### 1.3 正式指标（不采用单一平均分作为唯一门槛）

| 类别 | 指标定义 |
|---|---|
| 主要 G | Grounded glyph recall = 空间一对一匹配且字符正确且有实际观测/合法几何绑定的可判读 GT 字数 / 可判读 GT 字数；额外报告 precision、F1、CER、定位 recall，分别列几何可见/纹理可见 |
| 主要 F | 假说反证 balanced accuracy / macro-F1：独立 GT 的 supported/rejected/indeterminate 三类；错误否决率、错误支持率；物理证据不足时不得声称历史真值 |
| 主要 D | 各损伤类别 instance F1@IoU .25/.50，面级或面积加权 IoU/precision/recall；未标注真实损伤不能当负样本 |
| 安全 H | 不可判读区域声称物理识读的比例；错误源引用、错误 slot 绑定、虚假证据、源 mesh 改写分别统计 |
| 覆盖 C | 可判读字符的非空预测比例、真正已调查面积/任务范围；已分类但未读和已解决分开；risk-coverage 曲线 |
| 效率 E | 实际 model requests、host actions、工具子调用、重复/错误、输出/输入/视觉 tokens（若无可靠统计则标不可得）、实际送达像素、宿主渲染/预览像素、墙钟、TTFT、p50/p95、资源峰值 |
| Agent A | 合法非重复动作率、独立解决的任务数、宿主兜底率、真正自主调用与有效信息增益；辅助指标，不作主优化目标 |

匹配规则预先锁定（原 glyph 2D/3D 对齐 IoU≥.25 作历史对照，新增面积加权原面 IoU 和严格阈值）；不能按正确字优先挑匹配。对反事实组必须同时正确处理正反两个实例；统计“答对/证据对”四象限。固定 seed 或记录不可控采样，至少 2 次重复用于最终 dev gate；按 asset 配对 bootstrap 报告区间，不把同碑数百字当独立样本。报告超预算、中断、失败和全部样本分母，禁止静默剔除。缓存和重复查询真实成本必须计量。

### 1.4 可信的改进事务

建议实现外部 `benchctl`/`scripts/bench_active.py` 和 `deploy/3090/self-improve-v2.sh`（路径建议而非现有命令），先由操作者审核 evaluator、split 和 gate 后冻结；候选 agent 不能改它们。旧 `self-improve.sh` 必须退出无人值守用途。

```text
LOCK baseline_sha + evaluator_sha + model_manifest + dataset_manifest + budget
  -> baseline live runs (first time and after env changes)
  -> create clean candidate worktree
  -> OpenCode proposes one testable hypothesis and one change
  -> validate diff allowlist + immutable artifacts + all unit/integration tests
  -> run same paired live dev cases with same budgets/configs
  -> independent evaluator scores committed receipts
  -> KEEP / REJECT / INCONCLUSIVE by frozen gate
  -> record patch, measurements, failed cases, cost, reason
  -> only supervisor commits accepted product changes on experiment branch
```

不允许 OpenCode 自己决定 keep、编造指标、改 evaluator、直接写受信 score 文件或读私有 GT。信任边界由外部脚本、权限与数据隔离实现，不靠 system prompt。基线与候选相同服务、预热/冷缓存协议及 seed；环境变化使比较无效。测试全绿用实际 exit code，不写死 73 或 77。候选可新增测试，既有断言只允许独立审核后变更。模型超时/崩溃或 harness 失败要单独归类；不能伪装成低分或自动通过。状态采用原子替换和 append-only 日志，runner 通过 flock 防止重入，超时只终止自己的进程组，不杀模型服务。

初始门槛（需在看候选结果前冻结，目标非实测）：零伪证据/越权写/错绑，现有测试无退化；质量改动以 G/F/D 中预先指定的一个为主，在固定 budget 下至少 +3pp，其他主要指标下降不超过 1pp，H 不增加；效率改动以至少 15% 的实际端到端时间或视觉 tokens 下降为主，在同等质量/覆盖下成立。快速集通过后再跑扩展 dev 重复，若差异不稳定或区间过宽，标 inconclusive、增加 dev 样本而非宣布胜利。不能靠减少非空回答、降低分辨率导致漏字、滥用宿主或提早 finish 获得进步。最终发布只在独立冻结 holdout 单次验收；失败后换新版本/保留集，不无限调 holdout。允许经过验证的 bug 修复单独作为 correctness 类，不要求它一定提升 OCR 分数。

每轮建议 1 个机制、首轮最多 6 个候选；完成 P0 后分批推进，连续 3 次无收益切换方向；无新证据、数据阻塞或预算耗尽则停止该方向并记录，禁止无条件死循环。进度与日志外置，不覆盖同名历史 run。

## 2. P0：修正 Active V2 的关键真实性漏洞

| 问题（已审计源码） | 必须实现的修复/验收 |
|---|---|
| `verify_hypothesis(hypothesis_id)` 自动选区域第一个未读 glyph | hypothesis 创建时显式绑定 glyph_id 或稳定 3D ROI；多字歧义返回 AMBIGUOUS_TARGET；候选必须属于该假说；两字同区反例测试 |
| planner 对所有假说复用全局 `docs`，甚至推荐无关 source_ids | 绑定 retrieval_id/query/hypothesis/slot，按来源、相关性、出处与实际返回收据过滤；引用存在不代表相关、更不代表正确。空检索缓存按 corpus revision/query/target，真实空结果后换候选或弃检索 |
| planner 拼接不同候选为一个查询；只验证 candidate[0] | 按单字/邻接上下文检索不同候选；已验证候选不重复建议，除非获得新物理证据；显式 open/verified/rejected/ambiguous 状态机 |
| `_finish` 只检查 pending/review，未检查开放 hypothesis、未读 slots | task-level contract：survey_complete 与 reading/repair task resolved 分开；未读可有诚实终态但不能假称已解决，预算耗尽由宿主设置 |
| `_guard_repeat` 的 inspect 签名缺 yaw/pitch/azimuth/elevation/padding | canonical query key 包含 mesh/version/ROI/camera/modes/光照/分辨率；同 ROI 换角度/光照不得被错误拦截；相机相同、灯光不同不新增几何证据 |
| query_visibility、compare 等缓存仅工具+args，忽略新增证据 | 按依赖的 observation revision/hash 失效；重复结果可 recall 但不算新信息；同样调用在新的观测下允许 |
| `_region_faces` 从 512 raster 首击提取面，缓存仅 region_id | 改名 visible_sampled_faces；真正 native query 必须基于原 mesh BVH/三角形交集+明确空间/表面约束；区分完整面集和可见采样，避免把 ROI 裁切边当真实孔洞 |
| query_surface 的边长 CV 不是物理粗糙度，法线统计需审计 | 命名为 mesh_sampling_irregularity；面积加权且正规化法线，粗糙度用局部基面残差、明确尺度；拓扑边界用源 mesh 全局邻接区分 ROI 裁边/真实边界 |
| `verify_hypothesis` 只检查 aligned+panel 等，字体匹配缺严格 scope/receipt | 复用 review_scope/review_transport 与旧 evidence 审计；ROI 必须落入有效观测，geometry-only host evidence 与 model-delivered evidence 分开，template 只为候选，不是历史笔画真值 |
| JSON retry 未再次计数、prompt-only token budget，host preview 未完整计入 | 每次真实请求/失败/重试都单独记收据；区分 delivered pixels、processed preview pixels、model tokens、subtool calls、walltime；硬预算先检查后执行，host escalation 也受限制 |
| SceneMemory 最近 24 字位/8 证据截断、world_bbox 实际是面板 rect、缺 delivery 默认 delivered | 增加稳定 ID 查询和按任务召回；正确命名 panel_bbox，保留 3D frame；未知 delivery 默认 unknown，只有 wire receipt 晋级；对 >24 字/多碑区域和 resume 测试 |

先修 evaluator 能查出的 correctness 问题，再优化 Agent；不准以删除日志/弱化状态约束绕过。所有源码漏洞须分别建立最小失败 fixture 与修复后测试。

## 3. P1：基线与研究型消融（Qwen4 固定）

首先接入现有实际服务；确认模型 ID、原生 tool call/JSON fallback、reasoning_effort、图片顺序、多图、输出截断、重复请求、超时与恢复。调用收据须来自实际服务，而非 mock。当前 135 t/s / 22.2 GiB 为仓库旧实测，重测后再比较。

初始固定预算以 `max-calls` 16/32/64 三档、`max-images-turn` 3、`output-tokens` 2400（可独立消融）、`max-pixels` 预先锁定为起点；实际 API 请求和 host 子工具另外计数，不能把 execute_plan 8 个动作算作完全免费的 1 步。以同模型、同数据、同 retrieval policy 的 budget 曲线对照，不要求所有样本都运行至最大预算。

| Arm | 权限/策略 |
|---|---|
| B0 | text-only，无图（仅语言先验；不提供私有标签） |
| B1 | 固定正面纹理/拓片单模态 |
| B2 | 固定多视图/多模态，含强静态 GigaMesh 或曲面残差基线 |
| B3 | 固定图像 2D crop/zoom，不允许从 mesh 重采样 |
| B4 | 主动 3D 重渲染、自由视角、禁止原生数值查询 |
| B5 | B4 + 原生几何工具 |
| B6 | 现有经典 deterministic B6 Director（同 Qwen4） |
| B7 | 冻结当前 Active V2 |
| B8 | 改进 Active V3（按独立组件消融） |
| B9 | oracle ROI/最佳允许视角/模态，识读上限，不计为可用模型策略 |
| B10 | SpatialPaw-style：一轮目标选择+宿主批量取证+紧凑 evidence graph+一轮回答，必要时有限升级 |
| B11 | S-Agent2-style：OpenCode 自身作为取证 agent，只给 CLI 及受控工作区，禁止改产品代码和评测；对照固定 JSON runtime |

重点是 B4→B5 原生几何增益、B6→B8 自主性增益、B10→B8 多轮动态是否必要。若任务简单，B10 更快且同质量，就走轻量路径；只在信息需求改变时启动动态循环。不能为 Agent 而 Agent。

反事实必须有：同渲染不同原生亚像素三角面、同 geometry 不同 texture、同 texture 不同 geometry、真实与错候选、完整→擦除、同区域两个字的证据互换、错 source/错 view、重复/host hidden view、不可判同证据双真值。分清“模型看到新图而改判断”与“宿主规则替模型回答”。

## 4. P1：最有希望的改进方向（按优先级）

1. **Target/Question/Action 结构化**：每个未决任务绑定稳定三维 ID、候选集合、所需判别证据、已试动作、终态。先给可执行 action cards（必要参数/返回格式/例子），把选项减少到 3–5 条，允许合法自由动作，比较固定提示、选择式、自由 JSON。宿主不自行识字或自动替模型决定候选。对非相邻重复用 novelty graph 检测，非必要的循环终止。
2. **短链优先、长链按需**：复用 `execute_plan`，批量做 ROI 面集、局部基面、截面、可见性，再将空间事实组成带证据 ID 的简短 graph；只在候选冲突、遮挡、证据不足时重新调用模型。比较 one-shot bundle vs 多轮 vs 自适应。每轮区分 semantic intent、physical action、evidence update。先验证真实收益再尝试复杂 Python agent。
3. **差异笔画驱动反证**：先提出对立候选及差集位置；只查询最可能改变排序的笔画，检验缺笔、错刻、裂纹、完好背景冲突与未知表面。无已校准概率时不伪造 entropy；用覆盖/物理可分性和成本排序，之后离线用同 ROI 各动作的真实收益估计策略。模板使用多字体、尺度/配准误差、未知区域 mask；同碑完整相似字可用作 style reference，但不读 GT。字体不匹配不能强否决历史候选。
4. **真正的 native geometry kernel**：建立 BVH/AABB 索引与全局面邻接、稳定 surface/ROI frame、三角形精确范围查询、面面积加权测量、局部曲率/去趋势/刻槽截面。先在 CPU 对照 exact brute force，保留 `verify_gap` 的原三角面反证能力。源 mesh 不重新编号；内部索引保留原 ID 映射。对密度、裁剪、遮挡、非流形、曲面、synthetic fills 建立测试。
5. **Scene Memory/视觉策略**：scene graph 查询由当前 task ID 驱动，而不是最近 N 个字；视觉观测为 evidence blob，原图/geometry hash、来源/单位、wire receipt 分离；文本摘要不能替代像素。以真实模型比较 texture/rubbing/raking light/local relief/MSII/normal 多种信号及动态分辨率，Oracle ROI 确认识读上限。已知扫描缺细节则输出 insufficient_mesh，不做生成增强充当证据。
6. **长期泛化与交接**：通用 Mesh 几何问题（孔洞、深度、面片身份、近邻、遮挡、相对方向）用确定性 GT；中文识读和其他文字系统的几何子任务分开。继续沿用 `handoff.py` 锁定原网格，只生成诊断/候选，交接必须带单位、原面 ID、原始测量、来源、状态、拒答理由。不得把纹理识读直接变成刻槽真值，不允许自动修复授权。

### 4.1 资源利用

先测 render/geometry/API prefill/vision/decode 的分项耗时。CPU 光栅遍历全 mesh 是首要候选瓶颈。用 mmap/只读共享数组、持久 Mesh server 或常驻进程、BVH/局部面列表、缓存深度/法线/face_id/barycentric/PNG，复用同相机多灯光，避免每轮 load/serialize/deepcopy 全 mesh state。通过 cache key + byte-bounded LRU 管理 250GiB RAM，先留充足 PLE/OS/页缓存余量，根据 cgroup/RSS/PSS 调整；不要追求填满内存。按 NUMA/BLAS/渲染线程 profile，避免过度并行。模型请求单队列，比较固定 system/tool 前缀、压缩 graph 与持久缓存，注意 FreeToken 是否支持真实 prefix/embedding cache；不假设功能存在。未经对照不改变现有量化、DFlash2 或 vLLM 运行时。性能目标为完成同任务的质量-时间帕累托，而非 tok/s。

## 5. 数据扩展：先拿真实几何，不再堆网页演示

以下仅表示官方页面/公开文件入口已核对，不表示本地已下载或通过精度验收。按授权访问；校验 license/NoAI、哈希、实体 ID、几何单位、三角面、真实扫描/简化/填充、纹理、无纹理刻痕、来源；原始数据只读。新增 `data_registry.jsonl`（资产清单）和 `docs/data/ADMISSION.md`（验收记录）。

| P | 数据源和下载入口 | 用途/限制 |
|---|---|---|
| P0 | 既有元谧墓志 https://skfb.ly/6tEqL ；项目文档 `YUANMI_PROSPECTIVE.md` | 先复现未公开使用的 holdout 区域，若已被调参则降级 dev；贴图识读与几何判读分开 |
| P0 | 唐 678 造像碑（Mia，CC0）https://sketchfab.com/3d-models/votive-stele-buddha-and-two-bodhisattvas-e97f95d5781a4359b5a744b0cf0328fa | 官方页面提供下载；确认铭文面、几何真实分辨率；原/低模两份不得当独立碑 |
| P0 | 民国赑屃碑（CC BY）https://sketchfab.com/3d-models/republic-of-china-bixi-tuobao-stele-f4348ae7c034453bb982c1936a311d66 | OBJ、约25万面、8K贴图，评估探索和纹理/几何分离；不是已确认的高精度刻字数据 |
| P0 | 北魏燃灯佛碑（CC BY-NC）https://sketchfab.com/3d-models/buddha-dipankara-metropolitan-museum-of-art-2a4749b2c7ea4220888792c2d445a2c6 | 另一实体的多面探索，碑文是否有实际几何须验收 |
| P0 | Sulaymaniyah Museum（Scientific Data 2026-11-26）https://www.nature.com/articles/s41597-026-08923-4 ; https://heidicon.ub.uni-heidelberg.de/pool/cuneiform_sulaimaniya ; https://doi.org/10.11588/DATA/4FROK0 | 44 件真实楔形文字，40um 横向扫描、110–1060万顶点，CC0。按文章 DOI 23958493–23958536 获取个体 PLY/metadata；先试 3–5 件。公开论文确认数据入口，个体 DOI 在本次工具中未成功打开；须现场验证下载。记录 publisher-filled vertex flags，不把填洞当实测；不是中文 OCR |
| P0 | W3Dge (CC BY 4.0) https://zenodo.org/records/20608307 | 42 组真实逐笔压印扫描，有顶点标签/实例和转写；选取若干未用系列。可验证刻槽连通性、局部变化、笔画定位、尺度。压缩包 mesh 9.9GB、labels 1.9GB、实例 mesh 6.6GB；已有 `scripts/fetch_w3dge_pair.py`，优先抽样，评测以原 mesh 为输入 |
| P1 | Rosetta Stone https://github.com/BritishMuseumDH/rosettaStone ; https://github.com/digitalepigraphy/RosettaStone ; https://zenodo.org/records/1158526 | 多分辨率 mesh 和高分辨率 depth/normal 对照；许可逐项核验，原/简化/不同扫描同实体不能当独立统计；整碑扫描可能不足以读字 |
| P1 | 希腊 inscribed stele https://zenodo.org/records/20216135 | GLB，CC BY-NC-SA；几何与可见性泛化候选，检查真实刻槽 |
| P1 | 元谧石棺 https://zenodo.org/records/10302681 和龙门孝文帝礼佛图 https://zenodo.org/records/10292150 | 公开 GLB 3.6MB/15.6MB；注意前者是石棺而非墓志，后者是浮雕，主要作三维通用取证；分别核对 license |
| P1 | GigaMesh https://gigamesh.eu/ ; https://tacume.gitlab.io/cuneiform_webtools/tools/datasets/ | 原生 Mesh MSII 多尺度积分不变量滤波、CLI、真实扫描数据入口，强静态几何基线，不应只靠 VLM |
| P2 | 武氏祠 WSC3D https://github.com/wahonet/WSC3D | 源码可读，原始 resources/data 未入 Git，须联系数据方取得授权，不计已可下载数据。其身份索引、版本化标注、文献证据值得复用 |
| P2 | 四川石经 https://www.i3mainz.hs-mainz.de/en/projekte/3d-sutren-web-atlas-china/ ; https://www.hadw-bw.de/en/stonesutras | 高精度扫描与释文潜在配对，未确认可直接下载 mesh，联系项目方；仅网页模型/拓片不得冒充源 mesh |

下载示例（现场先核验清单与授权）：W3Dge `https://zenodo.org/records/20608307/files/Meshes_processed.zip?download=1` 和 `Label_txts_all_types.zip?download=1`；元谧石棺 `https://zenodo.org/records/10302681/files/692ed495e6b64e83aff95bf65acc7650.glb?download=1`（MD5 8fd7aa55b13defb77469c371f4e571df）。所有外部数据按实体记录；多语言数据不能混算中文 CER。公开下载不足以构成真实高精度中文碑刻基准，这是当前数据瓶颈，需持续联系馆方/研究团队。真实样本不得用 synthetic browser demo 替代。

## 6. 最新框架：实际读源码、建立对照，而非仅写 related work

| 参考 | 必须做的实验或迁移 |
|---|---|
| **S-Agent 2.0 (2026-10-20)** https://github.com/Ropedia/S-Agent-2.0 ; https://arxiv.org/abs/2610.28354 | 仓库实际包含 `agent/gateway/perception_gateway.py`、`scene_store.py`、`agent/src/sagent/agents/installed/opencode.py`、`paired_compare.py`、`prefix_cache_correctness_check.py`。复用 CLI gateway/scene store/readout/独立成对评估与通用 coding-agent arm，不要重新实现整套视觉重建。论文 Qwen3.8-27B 两项空间问答相对无工具 +13.9/+20.5pp；非碑刻成绩 |
| **SpatialClaw (NeurIPS 2026，官网12-02)** https://github.com/NVlabs/SpatialClaw ; https://arxiv.org/abs/2606.13673 | 阅读 `spatial_agent/kernel/manager.py`、`safety.py`、`feedback_collector.py`、`docs/architecture.md`。现有组合 DSL 为低风险优先；以隔离持久 kernel 作实验臂，不直接让 root agent 任意 exec。AST 过滤不是安全沙箱；无 network/secret/GT，只读 mesh，限时/限内存 |
| **SpatialPaw (12-01)** https://arxiv.org/abs/2612.02447 ; https://cvlab-kaist.github.io/SpatialPaw/ | 项目页有 Code/Benchmark 链接；优先复用“选择→批量计算→紧凑图→答案”的两段式，建立 B10，论文报告多轮代理开销大，不能照搬速度倍数。仅困难子集升级多轮 |
| **Agentic Geometric Perception (12-03)** https://arxiv.org/abs/2612.06322 ; https://github.com/NVlabs/SpatialClaw/tree/main/agentic_geometric_perception | 最新直接相邻思路：每个样本动态编排几何程序/test-time search；作者报告 16 个设置中 15 个优于既有强方法。仓库目录已见，复现代码完整性未验证。评估可迁移的局部几何计划，而不引入相机重建/视频跟踪 |
| **3DHarnessBench (2026-09)** https://3dharnessbench.com/ | 四种观察权限，固定图像/多视图/主动视图/完整几何交互；采用同一模型与任务的权限消融。原任务重建，不能直接称其 SOTA 为碑刻基线 |
| **SpaceAct (2026-10-28)** https://arxiv.org/abs/2610.38405 | oracle planning/state、闭环诊断，区分规划错和几何观测错；其任务物理交互，不引入机器人模型 |
| **MeshAxiom (2026-11)** https://alaya-lab.github.io/MeshAxiom/ | agent-native explicit mesh 思路；模型生成低面网格，workflow tools 尚待发布。不把它当高精度扫描输入编码器 |
| **Fovea3D / LocateAnyMesh** https://arxiv.org/abs/2612.03825 ; https://arxiv.org/abs/2611.11692 | 原生 token 方向的长期参考；后者实际采用彩色表面采样，不等同拓扑原生 mesh token。只有 B4→B5 证明原生几何收益、且 oracle 表明存在不可解决的表征瓶颈，才立项训练/修改模型。当前 API 无通用 embedding 注入合同 |

至少实现 S-Agent2-style CLI 取证对照、SpatialPaw-style 短链对照；不要同时移植整套 GPU 模型。对所有外部 repo 固定 commit、记录 license、文件路径、读到的功能、复现状态与本项目结果，明确 paper claim 和自己实测的区别。

## 7. 交付与运行顺序

P0-a：冻结基线和现有服务，生成/审核可信评估器、数据分割和自我改进事务。P0-b：修复 scope/budget/cache/status/target/source 等语义问题，逐项证明回归。P1-a：真实模型 baseline/Oracle/反事实，先测现有策略而非立即重构。P1-b：短链与目标感知工具规划、真正原生 mesh 查询、持久记忆逐项消融；并行 CPU 下载验收数据。P2：不同真实实体及外域泛化、下游 handoff、最终 holdout，形成质量-成本 Pareto。失败时切换假设，不跳过未通过的 gate。

文件建议：`docs/agent/SPEC_R3.md`、`docs/agent/SELF_IMPROVEMENT.md`（替换旧合同）、`docs/agent/RELATED_WORK_R3.md`、`docs/data/ADMISSION.md`、独立受控 evaluator/manifest、`scripts/probe_qwen4.py`、`deploy/3090/self-improve-v2.sh`、`state/iteration_log.jsonl`、`state/progress.json`、每轮 run manifest/metrics/diff/trace、`docs/experiments/ACTIVE_R3_RESULTS.md`。建议由外部 supervisor 启动 OpenCode 每轮，在干净候选 worktree 中执行 `opencode run --model freetoken/qwen4-35b-a3b "Read SPEC_R3.md. Implement only the assigned hypothesis. Do not modify the frozen evaluator, test splits or services. Return patch and reproduction commands."`；具体脚本先实现、审计并通过 P0，不要假装该脚本已存在。

最终报告：每个保留/拒绝改动的前后配对数据、独立样本数、质量/成本/失败、证据回放、源 Mesh 不变证明、待解决问题和资源实测。至少给出 B6 与 B7/B8/B10/B11 的同模型对照；报告所有负结果。不要把公开演示、mock、手工轨迹或单元测试当真实模型准确率。

成功不是“做了更多工具”，而是同预算下有更多真实、可靠、可供修复模型消费的三维证据；简单任务更快，困难任务在必要时自主探索，无法确定的任务诚实退出。
