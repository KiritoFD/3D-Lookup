# 3D-Lookup 三线联合评测与 UniHIR 下游 AR 替换实验报告

## 1. Track A：2D/3D 局部视觉查勘 + 工作队列 Agent 消融（24 张核心碑刻）

### 1.1 `qwen4-35b-a3b`（3090，`steles_60 --core-only`）

| Arm | 说明 | Wall (s) | Tool Calls | `intact_acc` | `damaged_obs_acc` | `damaged_rec_acc` | `damage_type_acc` | `S2` obs_acc | `S3` rec_acc | `S5` false_certain |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A0` | 整页直读 | 63.65 | 0 | 0.2521 | 0.0200 | 0.0200 | 0.9297 | 0.00 | 0.00 | 8 |
| `A1` | RTL 逐列高清 | 121.49 | 108 | 0.9304 | 0.0400 | 0.0400 | 0.9349 | 0.00 | 0.00 | 3 |
| `A2` | + 局部 2D | 25.57 | 42 | 0.9415 | 0.0400 | 0.0400 | 0.9401 | 0.00 | 0.00 | 3 |
| `A3` | + 局部 3D | 50.02 | 42 | 0.9415 | 0.2200 | 0.2200 | 0.9401 | **0.80** | 0.00 | 3 |
| `A4` | + 2D + 3D + 残笔增强 | 42.94 | 42 | 0.9415 | 0.2200 | 0.2200 | **0.9479** | **0.80** | 0.00 | 3 |
| `A5` | + 文献检索联合消歧 | 48.67 | 60 | 0.9415 | 0.2200 | **0.4400** | **0.9479** | **0.80** | **0.60** | 8 |

### 1.2 `Qwen3.8-27B-UD-Q4_K_S`（4094 GPU 3，`steles_60 --core-only`）

| Arm | Wall (s) | Tool Calls | `intact_acc` | `damaged_obs_acc` | `damaged_rec_acc` | `damage_type_acc` | `S2` obs_acc | `S3` rec_acc | `S5` false_certain |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `A0` | 451.10 | 0 | 0.2953 | 0.0200 | 0.0200 | 0.9115 | 0.00 | 0.00 | 6 |
| `A1` | 594.14 | 108 | 0.9025 | 0.0400 | 0.0400 | 0.9492 | 0.00 | 0.00 | 3 |
| `A2` | 49.16 | 42 | 0.9136 | 0.0400 | 0.0400 | **0.9531** | 0.00 | 0.00 | 3 |
| `A3` | 50.20 | 42 | **0.9150** | 0.2000 | 0.2000 | 0.9479 | **0.70** | 0.00 | 3 |
| `A4` | 61.93 | 42 | 0.9136 | 0.2000 | 0.2000 | 0.9479 | **0.70** | 0.00 | 3 |
| `A5` | 69.57 | 58 | 0.9136 | 0.2000 | **0.4200** | 0.9479 | **0.70** | **0.40** | 10 |

### 1.3 独立测试集与无框定位消融（`qwen4-35b-a3b`）

- **独立随机损伤测试集 `steles_test_60`（seeds 200..259）**：
  - `A1`：`intact_acc = 0.9513`，`damaged_rec_acc = 0.06`，`damage_type_acc = 0.9349`，`s5_false_certain = 2`
  - `A4`：`intact_acc = 0.9568`，`damaged_obs_acc = 0.28`（`S2 = 0.90`，`S4 = 0.20`），`damage_type_acc = 0.9492`
  - `A5`：`intact_acc = 0.9568`，`damaged_rec_acc = 0.46`（`S2 = 0.90`，`S3 = 0.40`，`S4 = 0.30`，`S5 = 0.40`），`s5_false_certain = 8`
- **无预设格位 `--auto-slots`（经典 1D 投影 `locate_slots`）**：
  - `A5 --auto-slots`：`intact_acc = 0.0501`，`damage_type_acc = 0.2878`。说明朴素一维投影在全抹除槽位处发生列/格索引漂移，脱离 `meta.json` 网格时需要专用的二维版面格位检测器。

## 2. Track B：文献检索消融与 360 题 Layer-1 回归

### 2.1 Track A 账本检索消融（50 个损毁槽位）

| Ledger Source | `B1_col` (`A1`) | `B2_2d_lookup` (`A2`) | `B3_2d3d_lookup` (`A4`) | `B4_oracle_ctx` (`ORACLE`) |
|---|---:|---:|---:|---:|
| `35B` `recall@5` / `unique_prec` / `S3` | 0.98 / 0.8000 / 0.60 | 0.94 / 0.8276 / 0.60 | 0.92 / **0.8889** / 0.60 | 1.00 / 0.7400 / 0.70 |
| `27B` `recall@5` / `unique_prec` / `S3` | 0.98 / 0.7308 / 0.30 | 0.96 / 0.8000 / 0.40 | 0.92 / **0.8696** / 0.40 | 1.00 / 0.7400 / 0.70 |

### 2.2 360 题 Layer-1 纯文本补全回归（`D_retrieval`，CPU `5.55s`）

- `all_gap1`：`char_acc = 0.7056`，`exact_acc = 0.7056`，`recall@5 = 0.9222`
- `all_gap3`：`char_acc = 0.6870`，`exact_acc = 0.6722`，`recall@5 = 0.9222`
- `unique_in_corpus_gap1` / `gap3`：`exact_acc = 1.0000` / `1.0000`
- `ambiguous_gap1` / `gap3`：`exact_acc = 1.0000` / `0.9667`

## 3. Track C：UniHIR 下游 AR 接口替换评测（4094，6 张核心碑刻 `S0_00..S5_00`，50 步生产口径）

VLM-agent 账本（27B）经检索补全后直接驱动 AR（擦除槽位仅检索唯一答案时提交、歧义 hold、部分残笔用观测字），绕过 UniHIR 原生 DGL+HSR 感知专家。`full` 与 `local_phase_b` 同账本、同种子、50 Flow 步：

| Arm | 条件来源 | AR 模式 | Accepted | Wall (s) | `mean_dmg_psnr` | `mean_outside_mae` | `mean_stroke_pres_mae` |
|---|---|---|---:|---:|---:|---:|---:|
| `C1` | 外接 `27B A2` (2D) | `full` | 3 | 1947.2 | 11.38 | 1.067 | 3.913 |
| `C1` | 外接 `27B A2` (2D) | `local_phase_b` | 3 | 219.4 | 12.23 | 0.013 | 0.000 |
| `C2` | 外接 `27B A4` (2D+3D) | `full` | 1 | 991.2 | 11.91 | 0.538 | 1.962 |
| `C2` | 外接 `27B A4` (2D+3D) | `local_phase_b` | 1 | 112.2 | 12.23 | 0.004 | 0.000 |
| `C3` | 外接 `27B A5` (+检索) | `full` | 2 | 1901.0 | 11.64 | 1.081 | 3.961 |
| `C3` | 外接 `27B A5` (+检索) | `local_phase_b` | 2 | 154.2 | 12.23 | 0.009 | 0.000 |
| `C4` | GT 上限 | `full` | 10 | 4671.2 | 10.28 | 2.698 | 9.898 |
| **`C4`** | **GT 上限** | **`local_phase_b`** | **10** | **374.2** | **12.20** | **0.074** | **0.090** |

注：`mean_*` 为 6 张碑刻均值，含 accepted=0 碑刻（输出=输入，PSNR 为受损图对干净图），故臂间 PSNR 被稀释；逐碑看，发生生成的碑刻上 `full` 的 outside_mae 约 3.1–3.5 而 `local_phase_b` 约 0.03–0.24。`full` 用 SDPA chunk=256（512 在整页合成碑上 OOM、128 每张约 13 分钟），`local_phase_b` 用 chunk=512。每臂生成图数 = 有 accepted 槽位的碑刻数，其余直接跳过生成。

旧 20 步结果保留为协议说明：C0 原生 DGL+HSR 6/6 失败（HSR 异常框/OOM），旧 C1/C2 的 0 accepted 是无操作基线（输入 PSNR 12.24），不能当作 AR 修复结果引用。汇总文件：`track_c_vlm_agent_matrix50.json`。

### 关键结论
1. **逐列高清 + 局部 2D/3D 查勘**：将 `35B` 完好字准确率从 `25.21%` 提升至 `94.15%`（`steles_test_60` 达 `95.68%`），`27B` 从 `29.53%` 提升至 `91.50%`；局部 3D 使 `S2` 墨污遮挡字位观测准确率从 `0%` 分别跃升至 `80%`（35B）、`70%`（27B）与 `90%`（`test_60`）。
2. **多缺位检索与安全边界**：`A5` 将 `damaged_rec_acc` 翻倍（`0.22 -> 0.44` / `0.20 -> 0.42`）；但开放检索也推高了 `S5` 越界自信错误（`s5_false_certain` 增至 8–10），后续需对 `out_of_corpus` 强制保持 `uncertain`。
3. **下游 UniHIR AR 替换**：原生 `C0` 在 6 张碑刻上均发生 HSR 异常框（如 `x1 < x0`）或联合驻留 OOM；外接结构化账本（检索补全后）可跳过 DGL+HSR 直接驱动 AR。50 步下 `local_phase_b` 在全部四臂上都优于 `full`：以 GT `C4` 为例，`outside_mae` 从 `2.698` 降至 `0.074`（36×）、`stroke_pres_mae` 从 `9.898` 降至 `0.090`（110×）、`dmg_psnr` 提升 `1.92 dB`，且耗时 374 s vs 4671 s（full 整页在 chunk=256 下每张约 13 分钟）。VLM 账本臂实际提交槽位较少（C1=3、C2=1、C3=2），瓶颈在上游感知/检索唯一答案覆盖率，不在 AR 接口。

## 4. 检索与定位优化（后续复测）

### 4.1 检索工具优化

`JointRetriever.search_with_status` 现在先用每个字面片段最稀有 gram 的倒排交集生成完整精确候选集，再验证多缺位正则；BM25 只保留 60 条做展示/near-miss 排序。Layer-1 360 题（157,864 chunks 索引构建不计入查询时间）在 4094 CPU 上为 17.2 s，`recall@5 = 0.9222/0.9167`（gap1/gap3），整体 abstention 66.1%，false-certain 2.2%。注意：完整精确枚举会把旧 BM25-topk 偶然唯一命中的 ambiguous 题正确判为歧义而弃答，所以 exact_acc 下降不等于检索质量下降；应同时看 recall、弃答率和 false-certain。

Track B 复测（27B 账本，同一合并语料）：B1 recall@5 0.98→1.00、B3 0.92→0.98，unique_precision 不变（0.7308 / 0.8000 / 0.8696），每臂约 12.0 s→2.0 s。

### 4.2 无预设格位定位器 v2

`locate_slots` 改为亮墨投影分段 + 周期 lattice 拟合（pitch/相位/覆盖率/边界墨量联合评分），可补全完全擦除造成的缺行/缺列。复测：`steles_60` 格数完全正确 57/60、平均最佳 IoU 0.900；`steles_test_60` 格数完全正确 59/60、平均最佳 IoU 0.910。旧版同口径平均最佳 IoU 约 0.063。仍有 4 张碑刻格数错误，部署时须保留计数 sanity check，失败时回退到网格元数据或人工复核。

自动格位 Track A 复测（27B，core-only，与预设格位同集）：A1 `intact_acc=0.8858`（预设格位 0.9025），A5 `intact_acc=0.8955, damaged_rec_acc=0.44`（预设格位 0.9136 / 0.42）。新定位器已基本消除旧版因格漂移导致的崩溃（旧自动格位 intact 约 0.05）。

## 5. 闭环复测完成情况（12h 预算内）

- Track A `--auto-slots`（27B，A1/A5，core-only，24 张）：已完成，见 4.2（A5 intact 0.8955、damaged_rec 0.44，与预设格位基本一致）。
- Track C 完整矩阵：C1–C4 ×（`full` / `local_phase_b`）× 50 步已全部完成（见第 3 节新表）；C1–C3 启用账本检索补全，实际提交槽位 C1=3、C2=1、C3=2、C4(GT)=10。
- 远端合成实验已归档到 `results/remote_experiments/`（p0_caption、p0_boundary、tiled_ar、r1_r5 汇总）并写入 `UniHIR/docs/repair_experiments/background_branch.md`：caption 措辞是弱控制量；Phase-B 必须先膨胀 mask（bilinear 无膨胀边界跳变 118–177）；tiling 约 2× 快于整页但不及 ROI-local。
- 仍未完成/不做：v5 的 20 区 BAGEL-caption 臂（单 ROI caption 敏感性已完成，见上）；真实整页迭代 HSR 的重复框解析问题（已有负结果记录，不再重跑六轮）；扩到 60 张碑刻的 Track C（当前核心 6 张结论已足够支撑 local vs full 的排序判断）。
