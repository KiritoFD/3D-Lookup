# Wave4：双 GPU 27B + crop 尺度 / 增强工具 / 跨视角 ensemble

日期：2026-12-18  
结论：35B A3B 无足够速度/质量优势，已停止 FreeToken 并改为 **GPU0 + GPU3 双 27B 实例**。

## 1. 部署变化

- GPU0：停止 FreeToken 35B，改为 `llama-server` Qwen3.8-27B（端口 8004，`-ngl 99` 强制全层上卡，`-c 16384 -np 4`，显存 ~22.4 GB；注意不加 `-ngl 99` 时 llama.cpp 自动 offload 到 CPU，仅 ~4.2 GB GPU、解码 2.9 tok/s）。
- GPU3：27B `llama-server` 端口 8002（`-c 65536 -np 4`）。
- 两个实例都 4 slots，可并行承担 rollout；GPU1/2 不参与。

## 2. Wave4 创新实验（11:30–12:09 UTC，约 39 分钟）

16 个 arm（GPU3/GPU0 各 8 个）：

- crop 尺度：`local_pad=0.08`（tight，减少邻字干扰）vs `0.60`（context，保留更多上下文）；
- 列增强：`autocontrast` / `unsharp` / `edge` / `gamma`；
- 局部工具链：`unsharp`、`autocontrast`、`adaptive`、`edge`、`gamma`；
- 多轮 recheck（3–4 轮，允许冲突格二次观察）；
- 两个 27B 实例独立列读/局部读，离线 `merge_agent_ledgers.py` 按 `cell_id` 合并观测做多视角 evidence 共识。

完整结果：
- `benchmarks/stele_joint_eval/results/agent_v5/rollout4_summary.md`
- `benchmarks/stele_joint_eval/results/agent_v5/rollout4_gate_sweep.json`
- `benchmarks/stele_joint_eval/results/agent_v5/rollout4_merged/` 与 `rollout4_merged_gate_sweep.json`

### 2.1 单臂 balanced 结果（人工 GT 主指标）

| arm | calls | wall(s) | vis init→final | manual sub/ok | precision | coverage |
|---|---:|---:|---:|---:|---:|---:|
| g3_tight_recheck | 120 | 193 | .911→.909 | 8/9 | .889 | .348 |
| g3_gamma_tight | 102 | 182 | .894→.889 | 8/9 | .889 | .348 |
| g3_adaptive_recheck | 120 | 189 | .911→.909 | 7/8 | .875 | .304 |
| g3_multi_recheck | 140 | 206 | .911→.909 | 7/8 | .875 | .304 |
| g0_multi_recheck | 140 | 210 | .913→.909 | 7/8 | .875 | .304 |
| g0_edgecol_fresh | 157 | 374 | .895→.900 | 7/9 | .778 | .304 |
| g3_gammacol_fresh | 167 | 339 | .901→.908 | 11/17 | .647 | .478 |
| g0_gammacol_fresh | 166 | 335 | .899→.911 | 11/17 | .647 | .478 |

### 2.2 离线 gate sweep 最佳组合

| arm | policy | submitted | correct | precision | coverage |
|---|---|---:|---:|---:|---:|
| **g0_adaptive_tight** | **col_or_local_erased** | 23 | 19 | **.826** | **.826** |
| g3_tight_fresh | col_or_local_erased | 18 | 15 | .833 | .652 |
| g0_adaptive_tight | col_primary | 16 | 14 | .875 | .609 |
| g3_adaptive_recheck | col_primary | 16 | 14 | .875 | .609 |
| g3_context | col_primary | 16 | 14 | .875 | .609 |
| g3_multi_recheck | col_primary | 16 | 14 | .875 | .609 |
| g0_gammacol_fresh | col_primary | 24 | 18 | .750 | .783 |
| g0_unsharpcol_fresh | col_or_local_erased | 27 | 19 | .704 | .826 |

### 2.3 跨实例 ensemble（37 个观测格合并）

| merged views | best policy | submitted | correct | precision | coverage |
|---|---|---:|---:|---:|---:|
| g3_tight_fresh + g0_primary_fresh | col_primary | 16 | 14 | .875 | .609 |
| m_tight_gammacol | col_or_local_erased | 20 | 16 | .800 | .696 |
| m_all_good (7 views) | col_primary | 16 | 14 | .875 | .609 |
| m_multi4 | col_or_local_erased | 25 | 19 | .760 | .826 |

跨实例 ensemble 没有显著超过最佳单臂（`g0_adaptive_tight col_or_local_erased .826/.826`）；同模型不同工具/缩放的观测高度相关（视觉准确率都在 ~.90–.92），但保留为可扩展的两卡基础。

## 3. 结论

1. **tight crop + adaptive/edge + recheck 是有效方向**：`g0_adaptive_tight` 的 `col_or_local_erased` 达到 19/23 正确、precision .826、coverage .826，是截至目前人工 GT 上的最佳风险-覆盖组合。
2. **balanced gate 仍过保守/偏字符正确率**：高精度单臂 precision 可到 .875–.889，但 coverage 仅 .30–.35；`col_primary` / `col_or_local_erased` 是更实用的生产候选。
3. **双 27B 卡并行可行**：GPU0 加 `-ngl 99` 后与 GPU3 同速；两卡并行适合做多视角/重复实验，不建议为了 ensemble 强行叠加同质观测。
4. **35B A3B 已无优势**：速度优势小、需要 host offload，质量更保守；当前配置已停用，保留 FreeToken 安装供后续研究，日常主模型使用 27B。
5. **下一步**：把 `g0_adaptive_tight + col_or_local_erased` 接回 CLI/下游 AR 配对，并扩人工 GT 到更多列；若要再提精度，方向应是独立的损伤/残笔验证器（字形模板或专用 OCR/verifier），而不是继续增加同模型同质对话轮数。

## 4. 复现要点

- GPU0 27B 启动命令必须带 `-ngl 99`；否则 llama.cpp 自动层分配在显存受限时会落到 CPU（GPU 仅 ~4.2 GB，速度 2.9 tok/s）。
- tight/context 参数：`--local-pad 0.08` / `0.60`；`--local-tools adaptive,edge,unsharp`；`--recheck`。
- 合并多视角：`python -m benchmarks.stele_joint_eval.merge_agent_ledgers --views DIR1 DIR2 ... --output OUT --manual-gt ...`。
