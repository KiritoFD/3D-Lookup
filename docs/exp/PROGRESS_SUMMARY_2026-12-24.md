# 3D-Lookup 项目进展总汇（2026-12-24）

> 快照时间：**2026-12-24 23:05 CST**  
> 配套演示文稿（已归档并精修扩充至 **16 页**，位于独立自包含目录 `docs/ppt/1224/`）：[README](../ppt/1224/README.md) · [stele_damage_data_construction.pptx](../ppt/1224/stele_damage_data_construction.pptx) · [stele_progress_1224.tex](../ppt/1224/stele_progress_1224.tex)（含 60 份高清自包含配图与新版展示前端同步）

本文件统合了当前各条会话线上的已验证结果、运行中任务与失败/混合诊断，覆盖：**仿真器与渲染器 → YD-Net × DS V7.1 → Qwen-Image-2.1-Turbo 轻量化训练 → InternVL-U / STD-UNet 基线 → real490 & HSR50 端到端评测 → 3090 Qwen3.8-27B 常驻底座 → GGL (YD + VLM + TinyRegionUNet + 3D 转台) → 前段 VLM 评测、打框三义、Edge Agent v9.4.2 与 BAGEL 工具对比**。

---

## 一、全局状态速览（2026-12-24 23:05 CST）

| 机器 / 卡 | 会话 / 服务 | 任务内容 | 当前状态 |
| --- | --- | --- | --- |
| `4094` GPU 0 | `tmux hsr50` | `HSR50` 原生 UniHIR vs Qwen-Image BF16 配对评测（`50` 页） | **已完成（50/50）**：受损字 OCR **`Qwen 88.41%` vs `UniHIR 86.92%`（`+1.49 pp`）** |
| `4094` GPU 2 | `tmux v71long:serial` | `YD-Net × DS V7.1` `P5 final_refine`（`512²` 原生整片） | **运行中**：`step 11,050 / ~152,161`（`0.631 s/step`, `18.02 GiB`, `oom=0`） |
| `4094` GPU 3 | `tmux qwen21_256_192` | `Qwen-Image-2.1-Turbo` 纯 `BF16` `r=32` `256² (4ep) → 192² (4ep)` | **运行中**：`256² step 2,575 / 12,800`（`5.69 imgs/s`, `21.58 GB`） |
| `3090` | `tmux qwen27` | `Qwen3.8-27B-UD-Q4_K_S` 多模态常驻（`127.0.0.1:18048`） | **在线**：`4094:18148` 隧道就绪；`pred50k` 并存无干扰 |
| `4090` | `unihir_dgl` | 早期尝试起 DGL 服务 | **已停止**：接口版本不匹配，已转用 `HIRBench-DGL/real` GT 框 |

> [!NOTE]
> 以上 `4094` 与 `3090` 运行中的任务在本次文档整理过程中均未做任何重启、修改或干扰。

---

## 二、专题报告导航

- **数据仿真与渲染**：[stele-damage-simulator.md](stele-damage-simulator.md) · [stele-v61-cpu.md](stele-v61-cpu.md) · [stele-v61-kai-v3-training.md](stele-v61-kai-v3-training.md)
- **YD-Net × DS V7.1**：[stele-v71-yd-ds.md](stele-v71-yd-ds.md)
- **Qwen-Image-2.1-Turbo 轻量化与训练**：[qwen21-compression.md](qwen21-compression.md)
- **并行生成基线**：[internvlu-lora-and-std-unet.md](internvlu-lora-and-std-unet.md)
- **端到端真实评测**：[fphdr-test490.md](fphdr-test490.md) · [dgl-joint-repair.md](dgl-joint-repair.md)
- **前段 VLM、打框与 Edge Agent 攻坚**：[frontend-vlm-benchmark.md](frontend-vlm-benchmark.md) · [boxing-and-dgl.md](boxing-and-dgl.md) · [character-grounding.md](character-grounding.md) · [edge-agent-v94-chalk.md](edge-agent-v94-chalk.md) · [bagel-hsr-tools.md](bagel-hsr-tools.md) · [agent-tools-tuning.md](agent-tools-tuning.md) · [ablations-v6-v7.md](ablations-v6-v7.md)

---

## 三、仿真器、真实图库与可微渲染器 `R1s`

1. **`stele_sim_v3_simkai_sw1_128k`**（`4094:/root/bagel_exp/stele_degradation_sim/stele_sim_v3_simkai_sw1_128k`，`61 GB`，生成耗时 `35.3 min`）：
   - 总量 **`128,000`**（`train 102,400 / val 12,800 / test 12,800`）；`128×128: 96,000`、`256×256: 32,000`。
   - 字库扩充 **`86.3×`**（`318 → 27,440` 唯一字；`val` 含 `6,422` 条严格未见字，`test` 含 `6,304` 条）。
   - 破损位置模式扩充 `5 → 12` 种；修复纯 2D 白斑忽略位置偏置 bug 与裂隙脱靶问题。
   - 档位分布：`none=6,400` · `light=38,400 (0.1014)` · `medium=49,365 (0.2334)` · `severe=33,835 (0.4552)`。
2. **`real_full_fphdr`**（与 `real490` 严格零重叠 `overlap_test490=0`）：
   - 共 `1,174` 页（`1832×1032`）：`train=1,062` 页（`504,922` 框，`46.1×` 旧库）、`val (卷 2)=38` 页（`50,369` 框）、`test (卷 21)=74` 页（`35,025` 框）。
   - 采样配比严格 `≤3×` 过采样封顶：`intact 42% (0.52×) / partial 51% (2.94×) / severe 7% (2.93×)`。
3. **可微物理渲染器 `R1s` 与 `P0` 水墨校准**（`128` 探针，原生 `512²`）：
   - `fast=True, eps=0.08, drop=0.75`；`YD scales=[3, 9, 17]`（`48px` halo）、`DS scales=[7, 21]`（`64px` halo）。
   - GPU nuisance 提速 `252 → 2.19 ms`（**`115×`**），`bwd_chunk=128` 提速 `2.1–3.2×`。
   - `P0` 采纳参数：`ink=3.906`、`black=0.026`、`paper=0.939`、`gamma=1.373`；锁定 `tau=0.170`、`temp=0.055`、`psf=0.950`。分位误差：`train 0.5033 → 0.3879`、`holdout 0.4942 → 0.3778`。

---

## 四、`YD-Net × DS V7.1`（`4094` GPU 2）

> **术语说明**：**`YD`** = **Y（拓片灰度图）+ D（相对残损深度场）**（独立反演网络 `YD-Net`）；**`DS`** = **Destruction Simulator（破损模拟器）**（独立更新 `ImageCritic` 与真实破损参数分布 `Cg`）。两者中间共享可微物理渲染器 `R1s`（按尺度分别实例化）与水墨常数 `Cr`。

![YD-Net × DS V7.1 训练架构图](assets/yd_ds_v71_architecture.png)

详情见 [stele-v71-yd-ds.md](stele-v71-yd-ds.md)。网络为 `YD-Net (15.83M)`（`512` ROI / `608` 父域）+ `BoundedEtaHead`，无代理 `G`、无字符条件。

| 阶段 / 臂 | 步数 | `v3` MAE / 法线 | `ood` MAE / 法线 | `phantom` | `pure_ink_spot` | `real_obs` | `edge_touch` |
| --- | ---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `V6.1` 基线（`base32_k1`） | — | `0.0803 / 2.01°` | — | — | — | `0.0773` | — |
| `P1-A`（纯真实，`4.02h`） | `46,070` | `0.5290 / 6.59°` | `0.4663 / 6.72°` | `0.4687` | `0.3873` | `0.0114` | `0.813` |
| `P1-B`（合成+真实，`4.02h`） | `23,156` | `0.0577 / 1.68°` | `0.0516 / 1.59°` | `0.0927` | `0.0076` | `0.0183` | `0.531` |
| `P3 B-cont`（`8.02h`） | `43,626` | `0.0552 / 1.59°` | `0.0497 / 1.50°` | `0.0935` | `0.0085` | `0.0154` | `0.583` |
| `P4 C-joint`（`4.02h`） | `21,884` | `0.0548 / 1.58°` | `0.0493 / 1.49°` | `0.0887` | `0.0062` | `0.0144` | `0.656` |
| `P4 C-pair`（`2.35h`） | `21,884` | `0.0547 / 1.58°` | `0.0493 / 1.49°` | `0.0898` | `0.0066` | `0.0257` | `0.583` |
| **`P5 final_refine`（`@8,428`）** | `11,050`* | **`0.0546 / 1.58°`** | **`0.0493 / 1.48°`** | `0.0888` | `0.0067` | `0.0146` | `0.656` |

> `*` 实时状态（`2026-12-24 23:04:29`）：`step 11,050 / ~152,161`，`0.631 s/step`（`28.53 views/s`），`GPU 88%`，`peak 18.02 GiB`，`p_l1=0.05713`，`r_obs=0.01102`，`r_spikes=0.0`，`r_edge_touch=0.611`，`oom=0`。  
> **P2 `DS` 诊断**：`ImageCritic (1.27M)` 在 `256²` 原图域 4 轮均达 `round_auc=1.000`，`score_ptp: 0.125 → 0.083 → 0.104 → 0.000`，触发平坦信号保护并安全回退 `DS0`。下轮拟改为高通/归一化域 + R1/实例噪声 + label smoothing。

---

## 五、`Qwen-Image-2.1-Turbo` 轻量化与纯 `BF16` 训练（`4094` GPU 3）

详情见 [qwen21-compression.md](qwen21-compression.md)。

- **Track R1（8 步 `INT8` 零训探针）**：`R0 512²=2.490s (1.00×)` → `R1 384²=1.624s (1.53×)` → `R2 320²=1.285s (1.94×)` → **`R3 256²=1.082s (2.30×)`**，真实重损 8 字全部 **`8/8`**。
- **Track V1（视觉塔裁剪）**：**`V4_skip_vit_zero`（`vis_calls=0`）** 真实 `8/8`、反事实 `4/4`，`syn PSNR 26.07 → 25.81 dB`（仅 `-0.26 dB`），直接解锁 **`Qwen3.5-0.8B` 纯文本 TE（`1.77 GB`）**。
- **纯 `BF16` 与 Infra 标准**：满 batch 下纯 `BF16` 比 `INT8 W8A16` 快 `1–6%`（`txt=25` @ `117` 槽：`256²=58.4s`、`192²=33.9s`、`128²=16.5s`）。训练用 `compile_noGC (bs=2, gc=0)` 达 **`6.23 imgs/s`（`4.56 h/ep`, `21.18 GB`）**，较旧 `eager_gc_all (bs=8)`（`3.45 imgs/s`, `8.24 h/ep`）提速 **`1.81×`**。
- **当前串行训练（`run_256_then_192_4ep.sh`）**：`256² r=32`（`12,800` steps = 4 ep）→ 自动衔接 `192²` 原生 4 ep。
  - 实时进度（`23:05 CST`）：`step 2,575 / 12,800`（`imgs=82,400`），`5.69 imgs/s`，`21.58 GB`，已保存 `lora_step_{00800,01600,02400}.safetensors`。
  - 验证曲线（`val_fm_mse / val_x0_l1`）：`0: 0.11268 / 0.17840` → `400: 0.07134 / 0.12474` → `800: 0.06865 / 0.12087` → `1200: 0.06772 / 0.11917` → `1600: 0.06653 / 0.11775` → `2000: 0.06609 / 0.11717` → **`2400: 0.06568 / 0.11646`**。

---

## 六、并行生成基线（`InternVL-U` & `STD-UNet`）

详情见 [internvlu-lora-and-std-unet.md](internvlu-lora-and-std-unet.md)。

- **`InternVL-U (4.3B)` `r=64` BF16（`B0` 基线）**：于 `step 13,460 / 24,000` 安全停止（全部权重保留）。`val_fm_mse: 0.03344 → 0.01471 (-56.0%)`，6 字 Poster PSNR `10.21 → 27.39 dB`（`8k: 27.42 → 13k: 27.39` 平台化）。真实拓片 `15/16` 写对但 `519.9 s/页` 过慢，归档为 `B0`。
- **`STD-UNet S1 (36.54M)` 无 TE 固定中心单步（`128²`）**：采用防抄捷径 `render_std_canonical()`（移除 `bbox_xyxy` 零泄露、异构字体）。`22K`（`91.3 min`）单字 `10.16–13.85 ms`（`0.47 s/页`），`val` 未见字 `34.46 dB >` 已见字 `33.39 dB`，对齐网格超越 `B0` `+3.16 dB PSNR / -33.0% L1`。局限：偏重抄残影、忽略 STD；`v2_pure 16K` 将 STD 利用提升 `17×` 但重损补笔仍弱于大扩散模型。

---

## 七、`real490` 全量验收、`HSR50` 与 `3090 Qwen3.8-27B` 底座

1. **`real490` 终审（运维记录见 [fphdr-test490.md](fphdr-test490.md)）**：`490/490` 页、`32,420` 槽、`48,695` GT 受损字全部交付（`44h 53m`）。
   - 全局微平均：**`P=94.73% · R=63.07% · F1=75.72% · 匹配 Acc=59.74%`**（严格字面 `58.88%`）**`· 联合命中=37.68% (18,348/48,695)`**。
   - 损伤分档（`R / Acc / 联合`）：轻损 `9.49% / 80.45% / 7.63%` · 中损 `69.33% / 67.74% / 46.96%` · 重损 `93.70% / 30.02% / 28.13%`。
   - **漏检根因**：`17,984` 漏检中轻+中损占 `97.47%`（`17,529`）；AutoHDR 已覆盖 `7,944/8,033` 轻损，但候选筛选骤降至 `760`；另有 `4` 页 DGL 全空掩码（`192` 受损字：`FS_13_233_1`, `FS_13_412_1`, `FS_18_280_2`, `FS_27_46_1`）。
2. **`HSR50` 配对评测（已完成 50/50 页，详报见 [hsr50-bf16.md](hsr50-bf16.md)）**：
   - 同 50 页定位（`4,953` GT 受损字）：`previous (real490)` `F1=78.02% / Acc=58.23% / 联合=38.50%` · 原生 `DGL` `F1=77.89% / Acc=93.67% / 联合=61.84%` · **`HSR` `F1=86.18% / Acc=95.34% / 联合=75.17%`**（`4,109` 槽位，`ar_inputs` 两条 AR 路径 100% 一致）。
   - 固定 GT 框单字 OCR（AutoHDR，繁简归一）：**受损字 `4,953`：`Qwen-Image BF16 88.41%` vs 原版 `UniHIR AR 86.92%`（`+1.49 pp`）** vs 旧 `real490 78.46%` vs 原图 `66.36%`；分档 `Qwen vs UniHIR`：**轻损 `87.94% vs 84.78% (+3.16 pp)`** · **中损 `91.84% vs 89.90% (+1.94 pp)`** · 重损 `73.71% vs 76.10% (-2.39 pp)` · 完好 `93.94% vs 93.59% (+0.35 pp)` · **全页 `92.76% vs 92.17% (+0.59 pp)`**。
   - 耗时（未压缩 `512²` 单页 `--batch-pages 1`）：`dgl=132.0s`, `hsr=111.5s`, 原版 AR `112.0s`, Qwen BF16 `224.4s`（`2.00×`，后续可切 `qwen21_preencode` 或 `256²→192²` 提速）。
   - **关键结论**：**修复生成端已超越 UniHIR（`+1.49 pp`）**；端到端差距几乎全部集中在前端定位召回（`66%` vs `79%–92%`）与目标字校勘（`58%` vs `95%`）。
3. **`3090` 常驻 `Qwen3.8-27B-UD-Q4_K_S`（`fphdr-q27`）**：
   - `llama-bench`（`-ngl 99 -fa 1 -ctk q8_0 -ctv q8_0`）：`pp512=1559.90 t/s`、`pp2048=1551.31 t/s`、`tg128=47.95 t/s`。
   - HTTP `llama-server`（含 `mmproj-F16.gguf`）：1-way `1115.5 / 46.11 t/s`；**4-way 总解码 `93.08 t/s`**（单槽 `23.9–33.7 t/s`），显存 `18,883 / 24,576 MiB`（含 `pred50k 2,330 MiB`，余 `5,245 MiB`）。
   - SSH 隧道 `4094:127.0.0.1:18148 → 3090:127.0.0.1:18048` 已验证端到端 `32×32 PNG` `0.38s` 回复「白色」（`34.26 t/s`）。

---

## 八、Geometry-Guided Localization（GGL）：YD + TinyRegionUNet + VLM + 3D 转台

全部实验位于 `4094:/root/bagel_exp/ggl_exp/`，使用严格零重叠 `real490` 的真实 GT 框（`HIRBench-DGL/real` `1,114` 页，无现成预测掩码，因此已按指令停止 `4090` 旧 DGL 服务）。

### 1. 免训练几何特征与整页 `TinyRegionUNet`

- **免训练 CV**（`12` 页非 490 清单，`n=10,714`）：`y_rel_edt` `0.8704 / 0.8019 / 0.7025`；`YD dr_wide` 赢下 `test21` PR（`0.4201` vs `y_edt 0.4017`、`y_wide 0.3108`，L/M/S `0.59/0.83/1.00`）；`R1s resid` 轻损召回 `0.68`；原始 `rough` 无效（`AUC=0.545`）。
- **冻结 YD 预计算**：全部 **`1,174` 页** 耗时 **`523.3 s`（`2.24 页/s`）**。
- **`TinyRegionUNet`（`0.71M`, `<15 ms/页`, `0/112` 空掩码, `n=85,683` 未见字）**：
  - `M0_Y_only`：`AUC=0.9320 / PR=0.8735 / F1=0.7781`（`val 0.9031`, `test 0.7761`）
  - `M1_YD_only`：`AUC=0.9233 / PR=0.8578 / F1=0.7634`（轻损 recall `0.51`）
  - `M2_Y_plus_YD`：`AUC=0.9301 / PR=0.8701 / F1=0.7746`（单模型略逊于 `M0`）
  - `ENS (0.55·M0 + 0.45·M1)`：`AUC=0.9352 / PR=0.8779`
  - **`ENS (M0 + M1 + M2)`：`AUC=0.9356 / PR=0.8784`（`val 0.9079`, `test 0.7795`）**

![FS_2_284_1 7-column YD comparison](assets/ggl/FS_2_284_1_7col_v2.jpg)

![FS_2_284_1 TinyRegionUNet whole-page region](assets/ggl/FS_2_284_1_region.jpg)

![FS_21_389_2 TinyRegionUNet whole-page horizontal](assets/ggl/FS_21_389_2_region.jpg)

### 2. Agent v7 多工具复核消融（6-cell 条带，`n=240` 均衡 GT 字）

| 实验 / 工具 | Acc | F1 | P | 关键指标 / 发现 |
| --- | :---: | :---: | :---: | --- |
| `A3` 单字纯图基线 | `0.658` | `0.494` | — | 缺少邻字上下文 |
| `orig`（6-cell 原图） | `0.646` | `0.669` | — | 纯视觉基线 |
| `y2d_heat` | `0.692` | `0.664` | — | 2D 热力辅助 |
| **`yd_only_heat`** | **`0.7125`** | **`0.7064`** | — | L/M/S = `0.53/0.57/0.97`；`test FP_r = 0.56` |
| `T1` 同页完好字锚点 | — | — | — | **`test FP_r: 0.56 → 0.00`** |
| `T5` 锚点 + 百分位 | `0.696` | `0.664` | `0.742` | `FP_r = 0.08`（替代爆炸 `z-score`） |
| **`T6` 锚定 `G4+raking` 升级** | **`0.7125`** | **`0.6987`** | `0.734` | `FP_r=0.10`, `test FP_r=0.06`（疑难子集 `n=84` 较 `T5` **`+21.3 pp F1`**） |
| `T7` `3×3` 双视窗 | — | `0.454` | — | 画面字太小掉召回；但数值 `nbr_max_dr` `AUC=0.8009` |

![Same-page healthy anchors strip](assets/ggl/strip_same_page.png)

![Smoothed 4-direction raking light](assets/ggl/tool_raking_4dir_smooth.png)

### 3. 整区博物馆级 3D 转台复核（`60` 区域：`30 TP + 30 FP`）

- `R1_topdown`：`Acc=0.583 / F1=0.590 / P=0.581 / R=0.600`
- `R2` v1（暗背景/原始噪点）：`Acc=0.533 / F1=0.125 / P=1.000 / R=0.067`
- **`R3` v2（高斯平滑 + `z_scale=7.5` + 暖陶土无纹理着色 + 绿色 3D 轮廓）**：**`Acc=0.600 / F1=0.368 / P=0.875 / R=0.233`**（`TP=7, FP=1, TN=29`，**`96.7%` FP 拒识率**；召回仍偏保守，宜作为高置信拒伪复核而非单独替代）。

| TP 大面积剥落 (`FS_21_270_2`) | TP 中等缺损 (`FS_21_51_1`) | FP 完好字误报被拒 (`FS_2_176_1`) |
| :---: | :---: | :---: |
| ![TP large](assets/ggl/v2_tp_large_FS_21_270_2.png) | ![TP med](assets/ggl/v2_tp_med_FS_21_51_1.png) | ![FP rejected](assets/ggl/v2_fp_FS_2_176_1.png) |

---

## 九、前段 VLM 公平评测、打框三义、Edge Agent v9.4.2 与 BAGEL 工具对比

本节统合 [frontend-vlm-benchmark.md](frontend-vlm-benchmark.md)、[boxing-and-dgl.md](boxing-and-dgl.md)、[character-grounding.md](character-grounding.md)、[edge-agent-v94-chalk.md](edge-agent-v94-chalk.md) 与 [bagel-hsr-tools.md](bagel-hsr-tools.md) 的关键实证，作为第 13–15 页扩充演示的数据基准：

1. **前段 VLM 公平评测与读取粒度（`G1–G5`）**：
   - 同网格四变体（无下游对齐）：**`Q4P`** `0.9060 / 0.9236`（`~19s/页`）全面胜于 `Q27H`（`0.8702 / 0.9127`, `~102s`）、`BAGELN`（`0.8412 / 0.9214`, `~42s`）与 `BAGELP`（`0.6667 / 0.6856`）。
   - 读取粒度（固定 `Qwen27`）：**`G3` 整列 plain（`0.9174 / 0.9432`, `~20s`）** 显著优于 `G2` 半列（`+4.5 / +3.1 pp`）与 `G1` 逐格（`0.7567 / 0.7969`）；完整 Agent `FULL` 达 **`0.9911 / 1.0000`**（按有字格 `99.8%`），去掉检索对齐立降 `-52 / -39` 字，弹性网格在无搜索下使空白拒识由 `3/11` 升至 **`11/11`**。
2. **打框三义与 Character Grounding**：
   - 严格区分 **格框（身份）/ 紧框（笔画）/ 损伤框（DGL 门控）**；墨迹紧框中心误差 **`2.24 / 2.55 px`**（`R=0.991 / 0.996`），`AutoHDR` 在重白斑区成片漏检（视觉子集 `R=0.655`），与晶格融合 `A6` 后补回至 **`1.00`**。
3. **Edge Agent v9.4 / v9.4.2 白斑与边缘攻坚**：
   - 白斑免疫弹性 y 网格 + 累积漂移锚定（`C15_R17 cy=946.0→937.5`）、白斑安全 `M4_stele` 掩码使未提交高白斑泄漏 **`18/7 → 0/0`**、跨列尾段桥接 + `1,980` 字滑窗将 `FS159` 正文对齐拉升至 **`447/459`**（`FS138 458/459`），`steles_test_60` 全量 60 张 **`0` 重叠**（最大行高比 `1.011`），`28/28` 单测全过。
4. **BAGEL-as-Agent 工具对比（`Arm A–E2`）**：
   - `caption_only` 草稿仅命中 `6/59`（vs 原生带 DGL 草稿 `41/59`）；交换裁判 `0/3`（vs `Qwen27 8/8`）；整页 `HSR` 区域循环（初始 `0.625`）：**纯文本状态 `0.708 → 0.708`** 胜于每轮生成新图回灌（`0.708 → 0.625` 自幻觉）与证据注入（`0.542 → 0.458`）——验证 BAGEL 应留在原生管线，工具裁判继续用通用 VLM + 确定性门控。

---

## 十、后续路线图

1. **已追加（2026-12-25 10:50 CST）**：**CBETA 大正藏 `v2` 文献检索 + `RegionUNetV2` 步数对齐消融完成**，详见 [cbeta-retrieval-and-region-v2.md](cbeta-retrieval-and-region-v2.md)。`real490` 对齐率 `3.1% → 65.3%`（`Acc +11.18 pp`），`HSR50` 对齐率 `0% → 90.0%`（`+17.77 pp`）；`ENS_AD` 达 `AUC=0.9471 / PR=0.8973 / test21 PR=0.8150`；`V2_B_3600` 零 VLM 难区 `0.7777 / AP 0.8000` 超零样本 `R0`、`+R0=0.7917 / AP 0.8177`；`xyd=0` 因果消融坐实无量纲 `YD` 导数提升跨碑泛化（`test21 PR -0.92 / -0.45 pp`）。
2. **已追加（2026-12-25 02:30 CST）**：GGL Agent 3D 工具正交消融实验已完成（`28` 臂、`5,600` 次调用、合池 `n=400` 真 `logprob` 验证），详见 [orth3d-agent-tools.md](orth3d-agent-tools.md)。核心结论：禁用检测器热图（`-7.7pp`）、启用真 `logprob` 连续打分、`det + R0 + R5_normal_antidense` 达 `AUC=0.7840 (+6.8pp)`。
2. **收口当前长跑**：待 `YD V7.1` 完成 `P5/P6` 后评测一次性 `real490`；待 `Qwen21 256²→192²` 与 `HSR50` 出结果后补全对照表。
3. **下一轮迭代**：重做去域差 `P2` DS 校准（高通/归一化域 + R1/实例噪声 + label smoothing）；评估 `Qwen3.5-0.8B` 纯文本 TE 蒸馏；推进 `StdAlignUNet v2` 教师蒸馏与双模型路由。
4. **GGL → 修复闭环**：将 `TinyRegionUNet + R0/R5 logprob` 复核接入管线替换 DGL 并补全轻损召回，产出 `Damage / Preserve / Uncertainty` 三图；部署 `Q27` 整列 plain 呈现；**待 GPU 0 释放后**再评估把 `Qwen-Image` 接入 VLM 工具。
