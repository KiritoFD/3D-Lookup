# Self-Improvement Protocol (for opencode / Qwen4 on the 3090)

本文件是交给 **coding agent**（opencode + 本地 Qwen4）的长期任务书。目标不是「再写点功能」，而是让 agent 自己在可验证的闭环里持续改进 `stele3d/active/` 这套 Active Mesh Evidence Agent，并把每次改动的证据留在 `state/` 里。

运行环境：`3090`，仓库 `/root/Workspace/3D-Lookup/project`，模型 `freetoken/qwen4-35b-a3b`（`http://127.0.0.1:8000/v1`），Python `/root/miniconda3/envs/stele-qwen38/bin/python`，Node `/root/miniconda3/envs/stele-web/bin`。

---

## 0. Goal mode（本任务的核心）

不要每轮问「接下来做什么」。把目标写死，每轮只回答一个问题：**这一轮让哪个可测指标变好？**

```text
GOAL
  在 73 项测试全绿、原始网格只读、证据可回放的前提下，
  提高 active agent 在固定合成样本上的「有效动作率」与「诚实弃答率」。

METRICS（每次只动一个）
  M1 有效动作率   = 1 - invalid_or_repeated / steps          （目标 ≥ 0.90）
  M2 面分类完成率 = classified / required                    （目标 ≥ 0.80）
  M3 假说反证率   = verifications_with_sources / verifications（目标 ≥ 0.60）
  M4 视觉预算     = pixels_sent（同质量下越低越好）
  M5 全量测试     = python -m unittest discover -s tests      （必须 73/73 OK）

ACCEPTANCE（三条同时满足才可提交）
  1) M5 全绿；
  2) 本轮只改一个关注指标，且该指标不劣化；
  3) state/iteration_log.jsonl 记录了命令、前后数值、diff 摘要。
```

`goal` 的判据只能来自**命令输出**，不能来自模型自述。任何「我觉得更好了」都不算。

---

## 1. 每轮流程（15–30 分钟，最多 15 轮）

1. 读 `state/progress.json`：上一轮结论、`stale_count`、下一个候选方向。
2. 读 `state/directions_tried.json`：**新方向必须与历史全部不同**。
3. 选**一个**方向，先跑基线：

   ```bash
   cd /root/Workspace/3D-Lookup/project
   export STELE_API_KEY=$(head -n1 /root/Workspace/qwen4-freetoken-mtp/runtime/qwen4-api.key)
   PY=/root/miniconda3/envs/stele-qwen38/bin/python
   R=/root/Workspace/3D-Lookup/runs
   rm -rf $R/self-$(date +%H%M)
   $PY -m stele3d run --mesh /root/Workspace/3D-Lookup/data/active/plain01/input.ply --unit mm \
     --endpoint http://127.0.0.1:8000/v1 --model qwen4-35b-a3b --agent active --arm B6 --tiles 1 \
     --corpus configs/corpus/stele_corpus.jsonl --retrieval R1 \
     --max-calls 16 --max-images-turn 3 --output-tokens 2400 --timeout 300 \
     --active-goal "<本轮要验证的能力>" --out $R/self-$(date +%H%M)
   ```

4. 改一处代码（一次提交只讲一件事），再跑同一命令 + `python -m unittest discover -s tests`。
5. 指标变好 → `git commit`；不变或变差 → `git checkout -- .` 丢弃，并在 `directions_tried.json` 记下「已试且无效」。
6. 写 `state/iteration_log.jsonl`（见 §3），更新 `progress.json`。
7. 连续 2 轮同一方向无收益 → `stale_count += 1`；≥ 3 → 强制换**结构性**方向（见 §5），不要继续调参数。

---

## 2. 硬性约束（违反即回滚）

- **原网格只读**：不得写回、不得生成修复网格；`survey.json` 里 `repair_authorized` 必须始终为 `false`。
- **证据必须可回放**：新工具必须返回 `unit`、原生 face 绑定（`source_face_ids_sha256` 或等价）、`validity`；缺一不可。
- **不得伪造语义**：`observed_text` 只能来自模型对真实图像的判断；未读一律 `null`；文献只能进 `candidates` 并带 `source_ids`。
- **不得绕过护栏**：`LOOP_DETECTED`、宿主升级、`UNRETURNED_SOURCE`、`INVALID_ARGS` 这些拒绝路径不允许删除或降级为 warning。
- **不碰 demo 数据生成器**：`scripts/export_active_trajectories.py` 与 `src/engine/activeTrajectories.ts` 只在录制新轨迹时由人工确认后重新生成。
- **测试即合同**：`tests/test_active_agent.py` 可以新增，不得为了让改动通过而放宽既有断言。
- **上下文预算**：Qwen4 服务上下文为 65536 tokens（含生成）。读文件用 `offset/limit`，单次读 ≤ 400 行；一次只打开 1–2 个文件；报 `context_length_exceeded` 时先缩小读取范围，不要重试同一请求。

---

## 3. 状态文件（`state/`，全部 append-only 或原子替换）

```text
state/
├── task_spec.md            # 本文件 §0 的 GOAL/METRICS/ACCEPTANCE 抄本
├── progress.json           # {"iteration":7,"stale_count":1,"best":{"M1":0.88,"M2":0.67},"next_direction":"..."}
├── findings.jsonl          # 每条：{"ts","metric","before","after","command","evidence_run"}
├── directions_tried.json   # [{"direction","outcome":"improved|no_effect|regressed","run_dir"}]
└── iteration_log.jsonl     # {"ts","direction","files","before","after","tests":"73/73","decision":"keep|revert"}
```

每轮开始先写一行 `iteration_log.jsonl` 的 `start`，结束补 `end`。**不要**把结论只留在对话里。

---

## 4. 已知问题清单（按性价比排序，可直接认领）

| # | 现象 | 位置 | 建议改法 | 验收 |
|---|---|---|---|---|
| 1 | 模型把 `hypothesis_id` 传给 `verify_hypothesis`，报 `UNKNOWN_GLYPH` | `stele3d/active/geometry.py` `verify_hypothesis` | 允许 `hypothesis_id` 作为 `glyph_id` 的替代；按 region 找第一个 `observed_text is None` 的字位；找不到报 `HYPOTHESIS_HAS_NO_GLYPH` | 新增 1 个测试：`verify_hypothesis` 用 `hypothesis_id` 成功；`policy.py` 允许二选一 |
| 2 | 16 字位一次登记导致 JSON 被截断（`Unterminated string`） | 提示词 + `policy.validate` | 系统提示已要求每次 ≤4；再加一条「先登记 4 个，再 `register_findings` 追加」的显式示例 | 同预算下 `invalid_or_repeated` 下降 |
| 3 | 语料无命中时模型继续用同一候选 | `stele3d/active/planner.py` | 空命中后建议「换候选」或「用已登记实读文本作为 query」 | 空命中后下一动作不再是同 query |
| 4 | `measure_relief` 的 `continuity_ratio` 阈值 0.55 是硬编码 | `geometry.measure_relief` | 阈值随像素 pitch 归一化，并写进返回字段 | 两条不同分辨率下阈值可比 |
| 5 | 宿主升级只会跑 `inspect` | `runtime.run` 升级分支 | 按失败原因选工具：截断→`register_findings` 小批；`UNRETURNED_SOURCE`→`search_text`；其余→几何查询 | 升级后 1 步内恢复 |
| 6 | `query_visibility` 未记录 preview 像素到预算 | `geometry.query_visibility` | 把 `preview_pixels_processed` 计入 `pixels_sent` 或返回给 runtime | 预算字段与实际一致 |

禁止认领：任何「训练 3D encoder」「改推理框架」「放宽测试」类方向（超出本任务边界）。

---

## 5. 卡住时允许的结构性方向（stale ≥ 3）

- 换**观测模态组合**：`relief_local`+`validity` vs `rubbing`+`raking_light`，比较 M1/M4。
- 换**动作粒度**：把「一次一个工具」改成 `execute_plan` 两三条组合查询，看是否降低无效动作。
- 换**提示结构**：把 `focus` 从「一个未读字位」改成「一个待证伪假说」，比较 M3。
- 换**记忆投影**：`memory.compact()` 只给最近 8 条证据 vs 全量，比较 M1/M4。

每次只换一个，且必须能回滚。

---

## 6. 启动方式

```bash
# 交互式（人看着跑，适合前几轮）
cd /root/Workspace/3D-Lookup/project
export PATH=/root/miniconda3/envs/stele-web/bin:/root/miniconda3/envs/stele-qwen38/bin:$PATH
export QWEN_API_KEY=$(head -n1 /root/Workspace/qwen4-freetoken-mtp/runtime/qwen4-api.key)
opencode --model freetoken/qwen4-35b-a3b

# 无人值守（每轮独立进程，状态靠 state/ 传递）
bash /root/Workspace/3D-Lookup/project/deploy/3090/self-improve.sh 6
```

无人值守脚本每轮：注入 `state/progress.json` 摘要 → 跑一次 opencode → 跑全量测试 → 记录 → 失败自动 `git checkout -- .` 并 `stale_count += 1`。

---

## 7. 报告与停止

- 每轮结束打印一行：`round=N direction=… M1=… M2=… tests=73/73 decision=keep|revert`。
- 停止条件：达到 15 轮、或连续 3 轮 `stale_count ≥ 3`、或测试无法恢复全绿。
- 停止时输出 `state/report.md`：改了什么、指标前后、哪些方向已排除、下一步建议。**不要**用「已完成优化」这类无法验证的结论收尾。
