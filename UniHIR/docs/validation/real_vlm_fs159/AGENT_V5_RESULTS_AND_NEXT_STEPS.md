# Agent v5 结果总结、双模型速度对比与下一步决策

日期：2026-12-18  
相关提交：`c23a5df`（Agent v5 + 人工 GT + 双模型 rollout）、`e4f8173`（GPU 显存诊断）

## 1. 当前结论（TL;DR）

- **架构改造有效**：旧 agent4/g10 在人工可核验小集上 submit precision 很低、HSR proxy 0/20；新 v5 用“CV 物理字位（29×17=493）+ 文献半全局 DP + 盲局部确认 + 三态门控”后：
  - 视觉识读准确率约 **90–92%**（初始 → final），对齐覆盖 **447/493 = 90.7%**；
  - 提交字符本身几乎 **100% 正确**，大部分误差来自“哪个格子确实需要修复（损/整判定）”；
  - 27B 在人工小集上 `edge/recheck` balanced 门控达到 **precision .778 / coverage .304**；离线 `col_primary` 门控在 base 上达到 **precision .778 / coverage .609**；
  - 35B 更保守：balanced 只提交 1–2 格、coverage 4%；但 `edge + col_or_local_erased` 达到 **precision 1.000 / coverage .435**（10/10），`col_primary` 1.000 / .217。
- **A3B（Qwen4-35B-A3B）并非明显更快**：在 4094 的 FreeToken offload、8K ctx、单并发配置下，单格/列调用延迟更低，但 27B 4 slots 在高并发批量裁剪上吞吐更高；单臂总推理时间 35B 仅快约 **20–25%**，且视觉/提交质量并未明显优于 27B。
- **人工 GT 必须先于 rollout**：HSR 129 框是模型输出不是 GT；在人工 78 格小集上，HSR 与人工字符冲突 5 格，且把许多完整字格标成损毁。后续所有结论以人工 GT 为主、HSR proxy 仅作历史对照。
- **GPU2 的 20 GB 不可见显存**不是本容器僵尸进程；容器里无僵尸、无 fd 持有者，reset 不支持，属于其它 PID namespace / 容器或驱动侧 context；当前 GPU2 仅剩 ~3.7 GiB，无法运行 27B/35B。详见 `GPU_PID_NAMESPACE_DIAGNOSIS.md`。

## 2. 双模型速度对比（同一 harness，实际日志拆分）

说明：wall 时间包含固定 ~120–160s 的 15.8 万 chunk 检索索引构建；下表单独拆出 VLM 阶段。

| 阶段 | 27B（GPU3，llama-server，4 slots，workers=4） | 35B A3B（GPU0，FreeToken offload，1 slot，workers=1） | 结论 |
|---|---|---|---|
| 列初读 58 calls | 157.9s wall；约 0.37 calls/s；单 call 等效 ~10.9s | 77.4s wall；约 0.75 calls/s；1.33s/call | 35B 吞吐约 **2.0×** |
| 争议格 local crops（base） | 90 calls ≈ 49s；约 1.84 calls/s；4 并发 | 80 calls ≈ 82.4s；约 0.97 calls/s；~1.03s/call | 35B 单 call 延迟约 **2× 低**，27B 4 slots 总吞吐约 **1.9× 高** |
| 全量 493 格 local crops | 225.2s；约 2.19 calls/s（4 slots） | 458.5s；约 1.08 calls/s（1 slot） | 27B 高并发吞吐约 **2× 高** |
| 单臂总 wall（base，含索引） | 340.3s | 321.3s | 接近（索引固定成本掩盖差异） |
| VLM 推理净耗时估算（base） | ~211s | ~164s | 35B 约 **22% 快** |
| 视觉准确率（base） | .911→.920 | .905→.916 | 接近 |
| 提交质量（balanced / 人工 GT） | 11 提交 7 对（.636/.304） | 2 提交 1 对（.500/.043） | 27B 更均衡；35B 偏保守 |

**解释**：A3B 是 35B 总参数 / 3B 激活 MoE，FreeToken offload 把 16.2 GiB routed expert bank 放 host RAM、vision encoder 放 host、单请求 slots=1；它降低了单请求 prefill/decode 延迟，但当前无法通过多 slot 并行摊薄，所以不是“数量级更快”。27B 4 slots 在大量相同结构小图裁剪时反而有更高聚合吞吐。若要利用 A3B 的速度优势，可考虑：提高 FreeToken 的并发/批量（需验证显存与 KV）、或让 35B 专门做快速初读、27B 做高价值争议复核/最终提交（分角色流水线）。

## 3. 长 rollout 结果摘要

16 个 arm（27B/35B × base / unsharp / 3-round recheck / 4-round deep / edge / panel / full_crop / full_recheck），GPU 实际运行约 47 分钟（10:11–10:57 UTC），完整表见：
- `benchmarks/stele_joint_eval/results/agent_v5/rollout_summary.md`
- `benchmarks/stele_joint_eval/results/agent_v5/rollout_all/`（每个 arm 的 summary / ledger / trajectory）
- `benchmarks/stele_joint_eval/results/agent_v5/gate_sweep.json`（8 种离线 gate 的 risk–coverage）

### 3.1 关键 trade-off

- `balanced`：27B 高精确但覆盖低（最好 `.778/.304`），35B 几乎不提交（coverage 4%）。
- `col_primary`（列读判为 partial/erased 才认损）：27B base `.778/.609`；35B `.1000/.217`。
- `col_or_local_erased`（列读损或局部判 erased）：27B full_recheck `.731/.826`（高覆盖）；35B edge `.1000/.435`。
- `broad` / `local_only`：coverage 高但 precision 降到 .33–.58，不适合直接进 AR。
- `full_crop`（所有 493 格盲裁剪）：local crop 把大量 intact 格误标 partial，balanced precision 27B `.343` / 35B `.128`；**不作为默认**。
- `panel` 增强拼图会降低 27B 精度；`unsharp`/`edge` 较稳；默认 `autocontrast`/`unsharp`。

### 3.2 当前评测局限

- 人工 GT 目前 78 格（4 完整列 + 10 提交格），23 格标损；不是全页 GT；淡字损伤状态主观，需扩标或引入客观 mask GT。
- 人工小集上报告的 precision/coverage 存在样本量小、边界主观的问题；HSR 仅历史 proxy。
- 真实修复质量仍无像素级 GT；本轮（2026-12-18 晚）已把 `g0_adaptive_tight + col_or_local_erased`（39 submit）经适配器接入 4094 GPU3 的 Full / Local Phase A / Phase B 50-step 生成，并与原 128 框 pipeline 同图对照；Local Phase B 在放大字格中消除灰色标准字 tile 伪影、改动约 16.2 万像素且 mask 外零改动。详见 `vlm_v5_ar_20261218/REPORT.md`。

## 4. 下一步建议（按 ROI 排序）

1. **固定人工 GT / 扩充评测集（P0）**
   - 扩到至少 8–12 完整物理列或全页 493 格，标注 `expected_char + damage_status(observation_confidence)`；或并行用精确 mask 的合成碑刻做客观损伤/位置指标（作为独立客观集）。
   - 固化评测脚本：人工 GT 主指标（precision、coverage、char accuracy、box binding）+ 调用/时间；HSR proxy 仅作历史对照。

2. **把最优 gate 接入生产 CLI 与下游 AR（P0）**
   - 在 `run_real_vlm_agent5` 增加 `--gate-mode col_primary|col_or_local_erased`，默认仍保留 safe balanced；
   - 用 27B full_recheck + `col_or_local_erased`（高覆盖 .826）与 35B edge + `col_or_local_erased`（高精确 1.0/.435）各生成一个 ledger，选 submit 槽位跑 50-step local/full AR 配对，检查真实图质量与 mask 外零改动。
   - 保持下游 `external_understanding.py` 的 submit-only 门控。

3. **修正“损/整判定”而不是继续堆聊天轮数（P1）**
   - 全量 local crop 误报 partial；改用**列读 + 局部一致/冲突**规则，并加确定性墨迹/边缘特征；
   - 对真正争议字位才做二次不同增强工具复核，不再全页盲 crop；
   - 目标：在人工 GT 上同时提高 precision 与 coverage（当前最优 27B `.73–.78` precision 配 `.61–.83` coverage；35B 可到 1.0 precision / .435 coverage）。

4. **模型分工 / 速度利用（P1）**
   - 35B FreeToken 单请求更快但 1 slot 限制总吞吐；测试提高 `max-running-requests`/批处理（需确认 GPU0 余量，当前 GPU0 总余约 5.5 GiB）或把 35B 用于列初读、27B 4 slots 用于争议裁剪/最终门控；
   - 做跨模型一致性（27B 与 35B 对同一 cell 的 damage/char 一致才 submit）评估，可能提高 precision 而保持 coverage；
   - 若 GPU2 在宿主侧释放（20 GB），可再部署一个并行 worker 做多模型投票/重复实验。

5. **资源与文档（P2）**
   - GPU1 非本容器资源；GPU2 清理需宿主 PID namespace，容器内 reset 不支持（`GPU_PID_NAMESPACE_DIAGNOSIS.md`）；继续只用 GPU0/GPU3。
   - FreeToken runtime 已在 4094 同绝对路径 `/root/Workspace/qwen4-freetoken-mtp/runtime` 复刻，启动参数与 3090 一致；后续启动记得 `PORT=8003 CTX_SIZE=8192 ... CUDA_VISIBLE_DEVICES=0`。
