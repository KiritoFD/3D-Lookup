# Active Mesh Evidence Agent V2

按 [agent_arch.md](../../agent_arch.md) 落地的单 Agent：模型决定看哪里、看多细、要什么几何信息、何时停止；程序保证每个数值、每张图、每个 ID 都来自原始网格。

## 1. 已实现

| 架构要素 | 实现位置 | 说明 |
|---|---|---|
| Agent 执行循环 | `stele3d/active/runtime.py` | 单 Agent；预算、终端状态、`LOOP_DETECTED`、连续失败后的宿主只读升级 |
| 原生几何查询 | `stele3d/active/geometry.py` | `query_region` / `query_surface` / `query_topology` / `measure_relief` / `query_visibility` / `compare_regions` |
| 假说与反证 | `geometry.propose_hypothesis` / `geometry.verify_hypothesis` | 候选字由宿主字体渲染掩膜，再用**原生浮雕**打分；只做诊断，不改 `observed_text` |
| 组合查询 | `geometry.execute_plan` | 1–8 条只读几何查询；无任意代码、无网络、无 Shell |
| 持久空间记忆 | `stele3d/active/memory.py` | 由 SQLite 状态投影 surface/region/glyph/damage/hypothesis/evidence，含宿主分配的 ID |
| 聚焦与排序 | `stele3d/active/planner.py` + `runtime._focus` | 每轮给一个具体问题 + 两条最有区分力的动作；先分类再重渲染，模式/分辨率轮换 |
| 轨迹导出 | `stele3d/active/trajectory.py` | `active_trajectory.json`，含每步动作、结果、证据、宿主信号 |
| 文献检索 | `stele3d/retrieval.py` + `search_text` | 本地已批准语料（37 条碑刻/典籍，`configs/corpus/stele_corpus.jsonl`）或显式配置的 HTTP 检索端点；返回 id/title/edition/url/snippet |
| 出处台账 | `agent.search_text` → `state["retrievals"]` / `state["docs"]` | 每次检索记录 query、top_k、doc_ids、provider、endpoint、retrieved_at、grounding；引用必须命中已返回 id |
| 演示数据 | `scripts/export_active_trajectories.py` | 生成 `src/engine/activeTrajectories.ts`，供 React 单文件 demo 的「主动取证」页使用 |

保留原有确定性能力：三角面回投、`view_id` 证据绑定、`validity` 无命中图、证据哈希、`ledger.sqlite` 事实源、原网格只读校验。新增工具**不写网格**。

## 2. 命令（服务器侧）

```bash
export STELE_API_KEY=$(head -n1 /root/Workspace/qwen4-freetoken-mtp/runtime/qwen4-api.key)

python -m stele3d run \
  --mesh data/active/curve01/input.ply --unit mm \
  --endpoint http://127.0.0.1:8000/v1 --model qwen4-35b-a3b \
  --model-revision qwen4-ft-0.2.3 --agent active --arm B6 --tiles 1 \
  --max-calls 20 --max-images-turn 4 --output-tokens 1400 --timeout 300 \
  --active-goal "先量测原生几何，再判断哪些字位真实存在刻字" \
  --out runs/active-curve01

# 轨迹 → React demo 数据（在拥有 runs 的主机上执行）
python scripts/export_active_trajectories.py \
  --runs runs/active-curve01 runs/active-plain01 runs/active-erase01 runs/active-geometry-demo \
  --out src/engine/activeTrajectories.ts
npm run build:standalone     # 产出 demo/index.html 与 demo/stele3d-demo.html
```

`--agent classic`（默认）保留 B0–B9 与 B6 Director 路径，历史实验可复现。

## 3. 检索 → 反证 → 出处闭环

`search_text` 在 Active 模式下可用，查询必须**有依据**：要么出现在已登记实读文本里，要么来自一个开放假说的候选字。返回的文档带 `id / title / edition / url / snippet / retrieved_at`，同时写入 `state["retrievals"]`：

```json
{"step": 5, "query": "天", "top_k": 4,
 "doc_ids": ["qzw_parallel_yijing_005", "qzw_prefix_charset", "qzw_variant_003", "qzw_zhiyong_001"],
 "provider": "approved_local_corpus", "endpoint": null,
 "retrieved_at": "2026-12-07T03:53:19.379319+00:00",
 "grounding": "open_hypothesis_or_registered_text"}
```

反馈路径：`verify_hypothesis` 可带 `source_ids`，宿主校验每个 id 都真实返回过（否则 `UNRETURNED_SOURCE`），并把 `source_ids` / `source_titles` 写进反证记录；`register_findings` 的 `candidates[].source_ids` 同样只接受已返回 id。文献永远只是候选来源，不能改写 `observed_text`。

网络检索：`--retrieval-endpoint https://…` 启用 `HttpCorpus`（POST `{"query","top_k"}` → `{"documents":[{id,url,edition,text,title?,snippet?}]}`），每次响应都记 `endpoint` 与 `retrieved_at`；远程端点必须 HTTPS 且显式 `--allow-remote`，本地回环除外。本轮没有可用密钥，因此**未做真实外网检索实测**，只覆盖了本地语料与本地 stub 端点。

## 4. 本轮实测（RTX 3090，Qwen4-35B-A3B UD-IQ4_XS + DFlash2）

| 轨迹 | 模型 | 状态 | 步数 | 图像 | 视觉像素 | 耗时 | 无效 | 字位 | 假说/反证 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `active-curve01` | qwen4-35b-a3b | resolved | 20 | 40 | 1.44 M | 92.4 s | 5 | 16 | 0 / 0 |
| `active-plain01` | qwen4-35b-a3b | budget_exhausted | 16 | 33 | 5.02 M | 93.1 s | 2 | 25 | 0 / 0 |
| `active-erase01` | qwen4-35b-a3b | budget_exhausted | 12 | 25 | 9.83 M | 74.2 s | 2 | 14 | 1 / 3 |
| `active-corpus01` | qwen4-35b-a3b | budget_exhausted | 16 | 33 | 13.4 M | 82.6 s | 3 | 14 | 1 / 6（0 命中） |
| `active-corpus-demo` | 脚本动作（语料真实） | ambiguous | 9 | 20 | 7.10 M | 5.4 s | 0 | 1 | 1 / 2（2 次检索、7 条出处） |
| `active-geometry-demo` | 脚本动作（几何真实） | ambiguous | 9 | 20 | 7.10 M | 5.1 s | 0 | 1 | 1 / 2 |

- `active-curve01`：自主走完六面、登记 16 字位并正常 `finish`；未读一律 null。
- `active-plain01`：改进后 **6/6 面全部分类**（改进前 0/6），登记 25 字位，无效动作从 4 降到 2。
- `active-erase01`：自主执行 `measure_relief → propose_hypothesis(服/報) → verify_hypothesis ×2`；两次打分都是 `weak_partial_match`（composite 0.579 / 0.578，residue_recall 0.465 / 0.441），因此没有把候选当实读，停在 `ambiguous`。这正是「假说驱动 + 诚实弃答」的目标行为。
- `active-corpus-demo`：`search_text("天")` 命中 4 条、`search_text("夫")` 命中 3 条，`verify_hypothesis` 引用 `qzw_prefix_charset`，7 条出处连同 `retrieved_at` 全部入库；两次反证后仍停在 `ambiguous`。
- `active-corpus01`（真实模型）：模型提出的候选（為/馬、東/果）不在语料里，3 次检索 0 命中，工具如实返回「语料无命中：换候选或直接几何反证」；这条轨迹说明**检索不能替模型猜字**。
- `active-geometry-demo`：脚本动作、真实几何——178,085 个原三角面、495,799 条边界边、凹深 0.209 mm、连续性 0.112，用于展示工具面与反证结果。

推理侧：DFlash2 单卡暖机后约 135 tok/s 解码，服务显存约 22.2 / 24.6 GiB，PLE 常驻主机内存。

## 4. 本轮针对「模型卡住」做的改进

| 现象 | 改进 |
|---|---|
| 反复调同一工具 | 幂等查询结果缓存并标注 `cached`；同一动作连续三次 → `LOOP_DETECTED` |
| 报错后原地重试 | 连续 3 次失败（或 2 次 LOOP）→ 宿主代为执行一条**只读**几何查询，轮换工具 |
| 已观测区域反复重渲染 | planner 先建议 `register_findings` 分类，再轮换未用过的模式/分辨率 |
| 工具结果太长淹没模型 | 返回精简字段 + `readout` + `next`（下一步该做什么），去掉长数组 |
| 编造 glyph_id / view_id | 记忆里给出宿主分配的 ID；参数错误精确到字段名 |
| 不知道当前该解决什么 | 每轮注入 `focus`：一个具体问题 + 两条候选动作 |

## 5. 局限（诚实记录）

1. 4-bit Qwen4 能完成整碑调查与单轮假说反证，但**多工具长链规划仍弱**：plain01 与 erase01 都在预算内没走到 `finish`，状态停在 `budget_exhausted`。
2. 两次 `verify_hypothesis` 都是 `weak_partial_match`，说明该字位残留刻痕本身不足以区分「服」「報」；这是数据结论，不是模型失败。
3. 未做：真实碑刻盲测、渲染模态消融、反事实替换、跨会话 Scene Memory、原生 Mesh Token。

## 6. 复现与校验

```bash
python -m unittest discover -s tests -p 'test_active_agent.py' -v   # 策略/几何/轨迹
python -m unittest discover -s tests -v                             # 全量 70 项
```

## 7. 演示

`demo/stele3d-demo.html`（单文件，约 3.4 MB）新增 **主动取证** 页：左侧四条轨迹（绿色=真实模型，橙色=脚本动作配真实几何），中列逐步时间线，右侧展示该步动作与结果 JSON，顶部显示字位、几何查询数、`LOOP_DETECTED` 与宿主升级次数。直接双击打开即可，无需后端。
