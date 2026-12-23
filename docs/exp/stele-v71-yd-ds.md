# YD-Net × DS V7.1 训练配方与当前运行说明（512×512 原生尺度版）

2026-12-23 更新。主机 `ssh 4094`，工作目录 `/root/bagel_exp/stele_v71/release`，`tmux` 会话 `v71long:serial`（`/root/bagel_exp/fphdr_ours_1223/tmux`），运行目录 `runs/yd_ds_v71_64h`，对应提交 `1a11879`（配置 [v71_yd_ds_64h.yaml](file:///G:/GitHub/3D-Lookup/configs/v71_yd_ds_64h.yaml)）。

本轮运行启动于北京时间 **2026-12-23 22:14:54**，硬截止 **2026-12-26 14:14:54**（`64h` 总预算，含 `P0–P6` 全部阶段，冻结前要求各臂累计 **`>= 48h`** 净 `YD` 更新时长）。旧的 `256×256` 单字版运行已归档至 `runs/yd_ds_v71_64h.old256_20261223_220952`。

---

## 1. 核心结论：YD 和 DS 到底共用什么？

**一句话总结：粒度上确实是 `YD = tile level (512×512 原生整片)`、`DS = char level (256×256 单字)`；但两者共用的不只是渲染器，还包括同一套物理渲染参数 `Cr`、字库、真实图库、损伤物理算子和参数空间 `Cg`。**

| 维度 | `YD-Net`（`P1 / P3 / P4 / P5 / P6`） | `DS` 校准（`P2`） | 是否共用 |
| --- | --- | --- | --- |
| **任务粒度** | **Tile level**：`1:1` 原生多字整片 | **Char level**：单字居中（带 3×3 邻字） | **独立** |
| **ROI / 父域** | `512×512` ROI / `608×608` 父域（`48px` halo） | `256×256` ROI / `384×384` 父域（`64px` halo） | **独立** |
| **单字像素尺寸** | `~52–65px` 字板（`em≈46–58px`，匹配实测 FPHDR `p10/50/90 = [48.3, 53.0, 57.8]px`），约 `70–100` 字/片 | `~226px` 放大单字板 | **独立** |
| **物理渲染器代码** | `R1s`（`fast=True, eps=0.08, drop=0.75`） | 同一个 `Renderer` 类（`P2` 独立实例化 `renderer_ds`） | **共用代码与核心参数** |
| **渲染支撑半径 `scales`** | **`[3, 9, 17]`** px（对齐 `~53px/字`） | **`[7, 21]`** px（对齐 `~226px/字`） | **按尺度分别设置** |
| **水墨/纸色参数 `Cr`** | `P0` 在 `512` 原生 `intact` 上校准出的 `rubbing/accepted.json` | 同一个 `rubbing/accepted.json` | **完全共用** |
| **字模库** | `runs/v61/kai_sw1`（纯 `SimKai SW=1`，27,440 字），`INTER_AREA` 缩到 `52–65px` 拼整片 | 同一个 `kai_sw1`，直接贴 `256` 原版 | **共用字库（不同缩放）** |
| **真实 FPHDR 图库** | `real_full_fphdr`（1,174 页，零泄漏排除 `real490`），`sample_native_patch_batch` 裁 `1:1` 原生 `512×512`（`intact/partial/severe = 42/51/7`） | 同一个 `real_full_fphdr`，`_sample_real_256` 裁单字（**仅 `partial/severe`**） | **共用图库（不同采样）** |
| **几何/损伤物理与参数空间 `Cg`** | `scene_native_sheet` 复用 `TIER_PROBS`（90% 损伤）+ `simulator_v3` + 实碑 PSD + 同一 `Cg` 覆盖接口 | `scene`（单字）+ 同一 `simulator_v3` + 实碑 PSD，由 `ImageCritic` 更新 `Cg` 分布 | **共用物理与 `Cg` 协议** |
| **神经网络** | **`YD-Net`（15.83M）**，不看 `Critic` | **`ImageCritic`（1.27M）**，不看 `YD-Net` | **完全独立** |

> **关键设计提示（`P2 → P3` 迁移语义差异）**：
> - `P2` 在 `char level (256)` 校准出的 `ds/candidate.json`（17 个连续 `Cg` 参数）会在 `P3` 的 `C` 臂直接按 `70%` 候选 + `30%` 宽先验传入 `YD` 的 `scene_native_sheet`（`tile level 512`）。
> - 其中 **`Cg-B`（断面纹理/颗粒/边缘锐度/坑尺度）** 在不同尺度下的物理语义较一致；而 **`Cg-A`（`cov / loc_bias / loc_strength / loc_aspect / loc_ring / loc_multi`）** 是在单字中心域校准的，迁移到整片随机锚点时等价性并不严格——这正是 `P3` 保留 **`C` 对 `B-cont`** 因果对照的原因。
> - `DS` 校准的 `Cg` 只开放 17 个连续参数（`Cg-A` 7 个 + `Cg-B` 10 个）；`depth_scale / rough_scale / crack_gain_scale / crack_prob` 4 个参数在 `protocol_v71.py:LOCKED` 中默认锁定。

---

## 2. 完整训练配方

### 2.1 网络结构（仅 2 个神经网络，无代理 `G`、无深度判别器、无字符条件）

1. **`YD-Net`（`15.83M` 参数，`stele_train/yd_net.py`）**
   - 5 级 Residual U-Net，通道 **`[48, 96, 192, 384, 512]`**，瓶颈层 2 层 `Attention`（`512` 输入下瓶颈 `32×32 = 1024` token；`608` 父域下 `38×38 = 1444` token）。
   - 输入 3 通道：`(Y_gray, valid_mask, avg_pool4_context)`；无字符 ID、OCR 或字体条件。
   - 输出 1：单通道相对残损深度 **`D`**（向内为正，`H = -D ∈ [-3.9, +3.1]`，配对监督目标 `-Hd`）。
   - 输出 2：有界低维水墨头 **`BoundedEtaHead`**
     - 3 个全局标量：`m_eff ∈ [1.5, 6.8]`、`paper ∈ [0.78, 0.96]`、`black ∈ [0.01, 0.09]`。
     - **`8×8`** 去均值低频墨量增益网格（每格对应 `64×64px`，幅度限制 `±12%`）。
     - `tau / temp / psf / gamma` 严格锁定为 `Cr` 常数，禁止逐图自由拟合。
2. **`ImageCritic`（`1.27M` 参数，`stele_train/run_v71_64h.py`）**
   - 仅用于 `P2`（`DS` 破损域校准），多尺度 Spectral-Norm（`p32 / p64 / glob`，`base=48`），输入仅灰度图（无深度、无字符）。

### 2.2 共享物理渲染器 `R1s` 与 `P0` 水墨校准

- 渲染器：`stele_train/rubbing_torch.py:Renderer(mode="R1s", fast=True, eps=0.08, drop=0.75)`；`fast=True` 为可分离 FP32 卷积近似（数值核验 `gap max_err=4.17e-7`、`grad max_err=7.63e-6`）。
- 支撑半径：`YD` 用 **`[3, 9, 17]`**（`2*17+7=41 <= 48px` halo，满足 `protocol_v71.py` 校验）；`DS P2` 用 **`[7, 21]`**（`2*21+7=49 <= 64px` halo）。
- **本次正式 `P0` 校准结果**（`128` 探针，原生 `512×512` `intact` 真实 vs `clean` 整片合成；分位误差 `train: 0.5033 → 0.3879`、`holdout: 0.4942 → 0.3778`）：

| 参数 | 原始默认值 | `P0` 采纳值（`accepted.json`） | 说明 |
| --- | ---: | ---: | --- |
| `ink` | `4.800` | **`3.906`** | 可调 |
| `black` | `0.035` | **`0.026`** | 可调 |
| `paper` | `0.880` | **`0.939`** | 可调 |
| `gamma` | `1.500` | **`1.373`** | 可调 |
| `tau` | `0.170` | `0.170` | 锁定 |
| `temp` | `0.055` | `0.055` | 锁定 |
| `psf` | `0.950` | `0.950` | 锁定 |

### 2.3 数据与损伤分布（严格零泄漏 + 过采样封顶 `<=3×`）

- **真实数据 `runs/v61/real_full_fphdr`**：
  - 排除全部 `490` 页 `real490`（`real490_overlap == 0`），共 `1,174` 页（`1832×1032` px）。
  - 划分：训练 `1,062` 页（`504,922` 框）、验证卷 2 共 `38` 页（`50,369` 框）、测试卷 21 移除探索期读过的 `8` 页后余 `66` 页。
  - **训练采样配比（严格 `<= 3×` 过采样）**：
    - `intact`：`0.42`（自然占比 `80.26%`，倍率 `0.52×`）
    - `partial`：`0.51`（自然占比 `17.35%`，倍率 `2.94×`）
    - `severe`：`0.07`（自然占比 `2.39%`，倍率 `2.93×`）
  - **裁剪方式**：`sample_native_patch_batch` 直接从原图裁 `1:1` 原生 `608×608`（中心 `512×512` ROI），围绕目标字加 `±0.35×ROI` 抖动并向页内夹紧；实测 **`roi_cov = 1.0`**。
- **合成数据 `runs/v61/kai_sw1`（纯 `SimKai SW=1`，27,440 字）**：
  - `YD` 用 `scene_native_sheet`：字板 `char_w ∈ [52, 65]px`、`pitch_x ∈ [0.88, 1.02]×char_w`、`pitch_y ∈ [0.84, 0.96]×char_w`（对齐实测 `dx≈55, dy≈52px`），10% 概率带碑边留白；`pixel_spacing = 1.0`。
  - **损伤档位配比（`TIER_PROBS`）**：**`90%` 三维石刻损伤**（其中 `42%` 为 `severe + extreme`，补偿真实 `severe` 被 `<=3×` 封顶在 `7%`），`4%` `clean` + `6%` `ink_only` 作为防幻觉护栏。
  - **硬不变量**：未损区域位级不变（`max_leak == 0.0`），`ink_only` 零高度改动，`Hd <= H0`。

### 2.4 损失函数与优化超参

- **配对合成损失 `pair_loss`**（每步 `batch_synth = 12`，`brothers = 0.25` 对应每步 `10` 份独立几何 + `2` 份同几何不同拓印视图）：
  $$\mathcal{L}_{\text{pair}} = \text{L1}(D, -H_d) + 0.3 \cdot \mathcal{L}_{\text{grad}} + 0.1 \cdot \mathcal{L}_{\text{normal}} + 0.05 \cdot \mathcal{L}_{\eta\text{-global}}$$
- **真实回渲染损失 `real_obs_loss`**（每步 `batch_real = 6`，通过冻结 `R1s` 反传，**无 `no_grad`**）：
  - 多尺度 `(1, 2, 4, 8)` 权重 `(0.15, 0.25, 0.30, 0.30)` 的 Charbonnier 残差 + `0.01 * obs_grad` + `0.002 * eta_grid_reg` + `0.005 * (spikes + 0.5 * range_pen)`。
  - 权重 `lambda_real` 从 `0.05` 线性升至 `0.20`（前 `20%` 臂时长）；若深度头真实梯度连续 `50` 步超过配对梯度 `1.5×`，自动下调 `grad_guard`（下限 `0.25`）。
- **优化器与硬件参数**：
  - `AdamW(fused=True)`，`bf16` 自动混合精度，`lr = 2e-4`（`P3` 半程 `1e-4`，`P4/P5` 精修 `5e-5`），`weight_decay = 1e-4`，`clip_grad_norm = 1.0`，`EMA = 0.995`。
  - `producer_workers = 36`（`Pool` 生成 `608×608` 整片），`calibration_workers = 44`（`P2` 单字），`pinned_staging_buffers = 3`。
  - `val_every = 30 min`，`ckpt_every = 15 min`，`OOD` 连续 2 次劣化 `>8%` 自动回滚。

### 2.5 串行阶段与 64h 预算

| 阶段 | 预算上限 | 内容与对照 |
| --- | ---: | --- |
| `P0` | `2h` | 数据完整性、21 参数敏感度（单字 `256`）、`512` 整片零泄漏、`128` 探针 `Cr` 校准、真实梯度冒烟 |
| `P1` | `8h` | `B`（`DS0+DSwide + real`，前 20 分钟纯配对预热）与 `A`（纯真实），各 `4h`，同初始化 |
| `P2` | `8h` | 仅用 `partial/severe` 破损样本的 **`256` 单字** `ImageCritic` 校准 `Cg-A`（空间）→ `Cg-B`（纹理/微观），各 `3` 轮 |
| `P3` | `16h` | 若 `P2` 有候选，`C`（`DS1`）对 `B-cont`（`DS0`）从 `B/final.pt` 分叉各最多 `8h` |
| `P4` | `8h` | `C-joint`（含真实回渲染）对 `C-pair`（纯配对）从 `P3` 胜出权重分叉各 `4h` |
| `P5` | `14h` 起 | `final_refine` 精修（带 OOD `>8%` 回滚），优先补足 `48h` 净更新下限 |
| `P6` | `8h` | 余量允许时补跑第二种子 `B2/A2` 各 `1.5h`；随后冻结并评测 `fixed_sim`、`holdout`、`phantom`、`vol21` 和一次性 **`real490`** |

---

## 3. 实时基线与当前观察（2026-12-23 23:41 CST）

- **进程健康度（`P1-B`, `step=9100`, `elapsed=1.424h`）**：
  - `synth_seen = 109,200`、`real_seen = 35,658`、`real_coverage = 1.0`。
  - 稳态步速 **`0.6386 s/step`（`28.25 views/s`）**，`wait_s = 0.0001 s`（36 核 CPU 喂料零阻塞）。
  - GPU 2：**`20,483 / 24,564 MiB`**（`res_gib=19.49 GiB`, `peak_gib=18.02 GiB`），利用率 `88%`，功耗 `323.6 W`，温度 `65°C`，`oom=0`。
- **首轮完整验证（`B` `VAL@step006899`）**：
  - `v3 = 0.0633 / 1.88°`、`ood = 0.0562 / 1.78°`、`phantom = 0.0981`、**`real_obs = 0.0259`**（`step=9000–9100` 训练 `r_obs` 在 `0.0176–0.0204` 区间）。
  - 作为参考，此前 `stele_v61` `joint_kai_v3` 基线为 `E_mae=0.0803 / 2.01°`、`real_obs=0.0773`。
- **需持续观察的诊断项**：
  - **`r_edge_touch = 0.33333`**（步骤 `4000–9100` 持续出现，表示 3 个全局 `eta` 标量 `[m_eff, paper, black]` 中平均约有 1 个贴近上下界）。当前 `r_obs` 与 `p_l1` 均稳定下降、未触发发散，先不中断训练；后续可在 `P1-B` 完结后的 `val` / `replay` 中核查具体是 `paper`（`P0` 已设 `0.939`，接近上界 `0.96`）、`black` 还是 `m_eff` 触边，再决定是否放宽边界。

---

## 4. 历史对照（已归档）

- **`256×256` 单字放大版**（`runs/yd_ds_v71_64h.old256_20261223_220952`）：`YD-Net 6.69M`（`[32,64,128,256,320]`），`384/256`，`scales=[7,21]`，`68+34` 批量，`44` worker，`grid_size=4`。因单字 `78px → 256px` 放大 `3.3×` 不符合整页物理尺度而停跑归档，仅留作历史记录。

## 5. 常用查看命令

```bash
ssh 4094 "/root/bagel_exp/fphdr_ours_1223/tmux capture-pane -pt v71long:serial | tail -n 25"
ssh 4094 "cat /root/bagel_exp/stele_v71/release/runs/yd_ds_v71_64h/progress.json"
ssh 4094 "nvidia-smi -i 2"
```
