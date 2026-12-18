# Agent v5：物理字位、文献对齐与双模型长 rollout 报告

日期：2026-12-18  
真实样例：`UniHIR/examples/FS_12_159_2.jpg`（1836×1033，无人工像素级 GT）

## 1. 这轮改了什么

### 1.1 从“改 OCR 序列”改为“固定物理字位 + 证据账本”

- `benchmarks/stele_joint_eval/agent_v5_core.py`
  - CV 投影 + 周期 lattice 拟合出 **29 列 × 17 行 = 493** 个物理字位；每个字位有稳定 `cell_id`、`bbox_px`、`geometry_version`。
  - 裁剪带行号的列半段做全页初读；观测按 `observations` 只追加、不覆盖；文献假设、对齐结果与视觉观测分开存储。
  - `ink_fraction` 确定性墨迹比例：空白布局格 `<0.02` 判为 `empty`，防止把空白标题列/空格填成字。
  - Smith–Waterman 半全局 DP 对齐物理字位与文献窗口：允许额外格、漏格、错字、完全不可读格；`unknown_diag=-0.2` 使无墨格优先跳过、真正擦除格由两侧匹配保持映射。
  - 语料加入《佛说观佛三昧海经》全文（`add_text_to_corpus.py`，337 chunks，已验证关键句检索唯一）。

### 1.2 图像增强工具（zoom-in 之外）

`benchmarks/stele_joint_eval/image_tools.py`：

| 工具 | 说明 |
|---|---|
| `raw` | 原裁剪 |
| `autocontrast` | 自动对比度（默认；列/局部裁剪均可用） |
| `gamma` | 提亮弱笔画 |
| `local_contrast` | 双尺度局部对比增强 |
| `unsharp` | 锐化 |
| `adaptive` | 局部均值自适应二值化 |
| `edge` | 灰度底 + Sobel 刻槽红边 |
| `panel` | 2×2 多增强拼图 |

实测局部裁剪增强选择会明显影响视觉判定；`panel` / `local_contrast` 噪声偏大，`autocontrast` / `unsharp` 较稳。

### 1.3 两模型长 rollout 基建

- **27B**：GPU3 `127.0.0.1:8002`，Qwen3.8-27B-UD-Q4_K_S，4 slots；worker 4。
- **35B**：GPU0 `127.0.0.1:8003`，`qwen4-35b-a3b`，使用 3090 同款 **FreeToken 0.2.3 + DFlash2** runtime，复刻命令：
  `--moe-strategy offload --moe-cache-mem 8GiB --mm-encoder-weights host --ple-backend disk --memory-ratio 0.91`；host RAM 专家库 16.2 GiB，8K ctx，单并发（worker 1）。
- GPU1 为其它任务；GPU2 20 GB 显存在容器内无可见进程、无 fd 持有者，GPU reset 不支持，详见 [GPU_PID_NAMESPACE_DIAGNOSIS.md](GPU_PID_NAMESPACE_DIAGNOSIS.md)。仅使用 GPU0/GPU3。
- 下游 `UniHIR/external_understanding.py` 已强制三态门控：`disposition != submit` 的 hold/blank 绝不进入 `text_merge`。

## 2. 人工评测集（先对齐 eval）

没有真实全页人工 GT，先建立可核验小集：[manual_annot/manual_gt_FS159.json](manual_annot/manual_gt_FS159.json)。

- **78 格**：4 个完整物理列（C21/C22/C24/C27，68 格）+ run1 其余 10 个提交格；
- 其中 **23 格**人工标为有损伤/遮挡（partial/obscured），其余 intact/empty；
- 标注方式：增强对比度后的列半段图（行号标注）+ 400px 单格放大图；HSR/agent 输出不作为标签；经文仅用于极淡字的校勘消歧，带 `annotation_conf`；
- 局限：非全页 GT；淡字行 medium-confidence；`C15_R17` 遮挡字低置信；真实磨损与 intact 边界有主观性；
- **HSR 不是 GT**：在人工小集上，HSR 匹配 49 格、字符一致 44、冲突 5（如 `C21_R02` HSR=所，人工=說），并把许多完整字格标为残损。后续同时报告人工 GT 与 HSR proxy，且以人工 GT 为主。

## 3. 长 rollout 结果

16 个 arm（2 模型 × 8 方案）在 10:11–10:57 UTC 完成，约 47 分钟 rollout 墙钟（不含模型/人工标注准备）。所有 arm 使用同一物理网格、同一语料、同一人工小集；后两 wave 复用各模型自己的列初读以节省重复调用。完整表：[results/agent_v5/rollout_summary.md](../../../../benchmarks/stele_joint_eval/results/agent_v5/rollout_summary.md)。

| run | calls | wall(s) | vis init | vis final | manual sub/ok | precision | coverage | 4-col prec | HSR prec |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 27b_base | 148 | 340 | .911 | .920 | 11/7 | .636 | .304 | 1.000 | .824 |
| 27b_unsharp | 90 | 175 | .911 | .911 | 8/6 | .750 | .261 | 1.000 | .750 |
| 27b_recheck | 135 | 194 | .911 | .913 | 9/7 | .778 | .304 | 1.000 | .769 |
| 27b_deep | 140 | 208 | .911 | .916 | 11/7 | .636 | .304 | 1.000 | .813 |
| 27b_edge | 90 | 174 | .915 | .922 | 9/7 | .778 | .304 | .857 | .800 |
| 27b_panel | 90 | 181 | .915 | .905 | 9/4 | .444 | .174 | .750 | .800 |
| 27b_full_crop | 493 | 352 | .890 | .842 | 35/12 | .343 | .522 | .333 | .546 |
| 27b_full_recheck | 500 | 360 | .890 | .838 | 34/10 | .294 | .435 | .296 | .491 |
| 35b_base | 138 | 321 | .905 | .916 | 2/1 | .500 | .043 | — | .583 |
| 35b_unsharp | 80 | 244 | .905 | .911 | 1/1 | 1.000 | .043 | — | .800 |
| 35b_recheck | 135 | 297 | .905 | .909 | 1/1 | 1.000 | .043 | — | .778 |
| 35b_deep | 140 | 290 | .905 | .916 | 2/1 | .500 | .043 | — | .667 |
| 35b_edge | 80 | 241 | .904 | .914 | 2/1 | .500 | .043 | — | .636 |
| 35b_panel | 80 | 314 | .904 | .918 | 3/1 | .333 | .043 | — | .818 |
| 35b_full_crop | 493 | 582 | .907 | .881 | 39/5 | .128 | .217 | .094 | .297 |
| 35b_full_recheck | 500 | 690 | .917 | .857 | 24/3 | .125 | .130 | .095 | .305 |

### 3.1 关键发现

1. **两模型单独识读能力接近**：初始/最终视觉准确率均约 90–92%；文献对齐覆盖 447/493（90.7%），无模型被坐标管理拖垮（旧 agent4 是 0/20 正确提交）。
2. **提交字符几乎全对，伤害主要来自“该不该修”判定**：多数 arm 提交字符正确率 100%，但把人工判 intact 的格子提交成 `partial/erased`（或反之 hold 掉真正损格）导致 precision/coverage 取舍。
3. **35B 作为对照更保守**：严格 `balanced` 下只提交 1–2 格、coverage 4%；但列读确认下的策略 `col_primary` 精度 1.0/coverage 21.7%，`col_or_local_erased` 在 edge arm 上 10/10 正确（precision 1.0、coverage 43.5%）。
4. **27B**：`balanced` 偏好 `recheck/edge/unsharp`（precision .75–.78，coverage .26–.30）；base 的 `col_primary` 门控达 precision .778 / coverage .609；`full_recheck` 的 `col_or_local_erased` 达 precision .731 / coverage .826。
5. **全量 493 格裁剪不是好方向**：local crop 把大量 intact 格标成 partial（27B full_crop 35 提交仅 12 正确，precision .343；35B 更差 .128）；除非常用更严格列读门控，否则不能直接信 local partial。
6. **panel / 全量增强拼图**：27B panel precision 下降到 .444、coverage .174；边缘图 `edge` 对 27B 有帮助，`panel` 对 35B 略提 visual acc 但提交少；图像增强工具保留为可选策略，默认仍应 `autocontrast`/`unsharp`。
7. **人工 GT vs HSR proxy**：HSR proxy 会把 27B 的 `balanced` precision 报得更高（.82 vs 人工 .64）且会错判如 `C21_R02`；后续决策用人工 GT。

### 3.2 Gate risk–coverage 离线扫描

对 16 个 ledger 统一重放 gate，不增加模型调用：[gate_sweep.json](../../../../benchmarks/stele_joint_eval/results/agent_v5/gate_sweep.json)。代表：

| run | policy | submitted | correct | precision | coverage |
|---|---|---:|---:|---:|---:|
| 27b_base | balanced | 11 | 7 | .636 | .304 |
| 27b_base | col_primary | 18 | 14 | .778 | .609 |
| 27b_recheck | broad | 26 | 15 | .577 | .652 |
| 27b_full_recheck | col_or_local_erased | 26 | 19 | .731 | .826 |
| 35b_edge | col_or_local_erased | 10 | 10 | 1.000 | .435 |
| 35b_base | col_primary | 5 | 5 | 1.000 | .217 |
| 35b_full_crop | col_primary | 5 | 5 | 1.000 | .217 |
| 27b_full_crop | col_primary | 18 | 13 | .722 | .565 |

结论：`col_primary`（列读非 intact 才认损）和 `col_or_local_erased`（列读损或局部判 erased）在不大幅牺牲 precision 下显著提高 coverage；`balanced` 太保守，`broad`/`local_only` 高覆盖但 precision 明显下降。生产默认门控需按风险偏好选：安全优先用 `col_primary`/`col_and_local`，覆盖优先用 `col_or_local_erased`。

## 4. 复现

```bash
# 27B / 35B 单臂 runner（35B 服务在 127.0.0.1:8003，需 api key）
python3 -m benchmarks.stele_joint_eval.run_real_vlm_agent5 \
  --image UniHIR/examples/FS_12_159_2.jpg \
  --chunks /root/eval_work/results/qwen38_27b/_merged_chunks.jsonl \
  --manual-gt .../manual_gt_FS159.json --reference .../frozen_hsr_FS159.json \
  --endpoint http://127.0.0.1:8002/v1 \
  --model /root/eval_work/models/qwen38/Qwen3.8-27B-UD-Q4_K_S.gguf \
  --workers 4 --rounds 2 --max-local-per-round 55 \
  --output /root/eval_work/results/... 

# 汇总 / gate sweep
python benchmarks/stele_joint_eval/summarize_agent_v5.py --summary-dir ... --out-csv ...
python benchmarks/stele_joint_eval/eval_agent_v5_gates.py --root ... --manual-gt ... --out ...
```

FreeToken 35B 启动见 `UniHIR/docs/validation/real_vlm_fs159/GPU_PID_NAMESPACE_DIAGNOSIS.md` 与 `/root/Workspace/qwen4-freetoken-mtp/runtime/serve-3d-lookup.sh` 的复刻配置（GPU0，端口 8003，`--moe-strategy offload`）。

## 5. 仍待做

- 将人工小集扩到全页 493 格或至少 8–12 列，并把损伤状态不确定性单独记录；当前 23 个损格里含淡字/边界主观判断。
- 用精确 GT 的合成碑刻做损伤分类/位置绑定客观评测（本轮按用户要求未用合成图）。
- 对 `col_primary` / `col_or_local_erased` 接回生产 CLI gate 并做下游 AR 配对验证（当前只离线重评 ledger）。
- 如果放开 GPU2（需宿主侧释放）可跑额外 35B/27B 并行重复或更长 2h rollout。
