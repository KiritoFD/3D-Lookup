# InternVL-U (4.3B) Rank-64 BF16 LoRA 实验总结 & STD-UNet 支线方案

> 日期：2026-12-24  
> 实验机器：`4094`（4× RTX 4090 24 GB）  
> 状态：**`InternVL-U` 长训已于 `step 13,460 / 24,000` 安全停止（全部权重已保留）；无 TE 的固定中心 `S1`（`36.54M`, `128×128`, 1-step）已完成 `22,000 steps`（`91.3 min`）训练，在对齐网格上全面超越 `B0`（`+3.16 dB` PSNR、`-33.0%` L1）。**

---

## 一、128K Stele V3 数据集升级

脚本：[build_dataset_v3.py](../../benchmarks/stele_joint_eval/degradation_sim/build_dataset_v3.py)、[simulator_v3.py](../../benchmarks/stele_joint_eval/degradation_sim/simulator_v3.py)  
远端路径：`4094:/root/bagel_exp/stele_degradation_sim/stele_sim_v3_simkai_sw1_128k`（**`61 GB`**，生成耗时 **`2,117.6s` / `35.3 min`**）

相对旧 32K 数据集的 4 项核心改进：
1. **字库扩充 `86.3×`（`318 → 27,440`）**：引入 `AutoHDR dic_31524.txt` 并与 `simkai.ttf` 字形表取交集，叠加 `1,022` 核心碑刻字：
   - `train`（`102,400` 条，`80%`）：**`25,940` 唯一字**（`core=1,022` 权重 15%、`train_basic=18,381` 权重 75%、`exta=6,538` 权重 10%，循环洗牌袋均衡采样）
   - `val`（`12,800` 条，`10%`）：含 **`6,422` 条严格未见字**（来自留出的 `1,500` 个非核心基础汉字）
   - `test`（`12,800` 条，`10%`）：含 **`6,304` 条严格未见字**
2. **破损位置扩充 `5 → 12` 种模式**：`corner`、`opposite_corners`、`edge`、`half_cliff`、`spot`、`center`、`multi_spot`、`diagonal`、`strip`、`ring`、`neighbor_gap`、`uniform`；80% 锚定目标字中心 `glyph`、20% 锚定裁剪框 `crop`。
3. **修复纯 2D 损伤（Scenario A）bug**：`material()` 返回 `bias` 并注入 `rub()`，修复前 `18%` 的纯 2D 拓印白斑完全忽略了位置偏置。
4. **修复裂隙脱靶**：`_crack_field()` 改为穿过目标字裁剪框起笔并支持微分支。

统计摘要：
- 档位校准：`none=6,400 (0.00)` / `light=38,400 (mean 0.1014)` / `medium=49,365 (mean 0.2334)` / `severe=33,835 (mean 0.4552, p95=0.5649)`
- 分辨率：`128×128: 96,000` + `256×256: 32,000`
- 3×3 字相对位置网格：`[[2134, 10623, 2060], [10663, 72602, 9196], [2163, 9734, 2424]]`

---

## 二、`InternVL-U` Infra 审计与工程调优

模型位置：`4094:/root/models/InternVL-U`（ModelScope 全量拉取 **`8.79 GB` / `99.9s`**）  
组成：`vlm`（`Qwen3-1.7B + InternViT-24L 448px`, `2.348B / 4.70 GB`）+ `generation_decoder`（20 层 `InternVLUTransformer2DModel`, `1.808B / 3.81 GB`）+ `vae`（`AutoencoderKLQwenImage`, `0.127B / 0.25 GB`）

关键结论：
1. **纯 `BF16`，无需 `INT8`**：整套权重仅 `8.62 GB` BF16，单张 RTX 4090（24 GB）足够原生 BF16 训练与推理（零量化噪声）。
2. **包版本**：`qimg21-pkgs`（`transformers 5.27.1`）因移除 `InternVLImagesKwargs` 报错；**`qimg-pkgs`（`torch 2.11.0+cu130` / `transformers 4.57.6` / `diffusers 0.37.1`）零额外装包直接可用**。
3. **跳过 `flash-attn`**：`v2.8.3.post2` 无 `torch2.11/cu130` wheel 且无 `nvcc`；PyTorch 2.11 内置 `SDPBackend.FLASH_ATTENTION` 原生可用。
4. **3 项性能优化（逐位等价 `max_abs_diff=0.00000`）**：
   - VLM 语言模型从硬回退 `eager` 切换至 `sdpa`；
   - `enable_fast_sdpa_for_decoder()`（全有效 mask 传 `None`，padding 时传紧凑 `bool` mask）+ 动态紧凑 padding（`768 → ~448` tokens）；
   - LoRA 前向改为 BF16（权重保持 FP32 主权重给 fused AdamW）。
5. **放弃 `370 GB` 全量 `enc_hs` 缓存 → 改用 `26 GB` VAE-only 缓存 + 在线 VLM**：
   - `enc_hs`（`~405×4096` BF16 = `3.32 MB/条`）占缓存体积 `93%` 且触发写盘阻塞；
   - 仅缓存 `VAE latent + mask`（`102,912` 条仅 **`26 GB`**，耗时 **`1.52 h`**），训练时冻结 VLM 在线前向，每 epoch 可动态随机 prompt。

最终训练配置（`run1_vaecache_onlinevlm_r64_24k`）：
- 双流 gated attention LoRA（`160` 层：`to_q/to_k/to_v/to_out.0` + `add_q_proj/add_k_proj/add_v_proj/to_add_out`，`rank=64, alpha=64`，**`35.39M`** 可训练参数）
- `gc=False`, `bs=1 × grad_accum=32`（`eff_bs=32`），峰值显存 **`16.10 GB`**，稳态速度 **`3.28–3.37 imgs/s`**
- `flow_shift=3.0`, `timestep = sigma * 1000.0`, `loss = flow_mse_weighted + 0.15 * x0_l1`, `lr=1e-4` (Cosine 24K)

---

## 三、`InternVL-U` 训练结果（停于 `step 13,460`）

远端目录：`4094:/root/bagel_exp/internvlu_lora/run1_vaecache_onlinevlm_r64_24k/`  
已保留权重：`lora_step_01000` ~ `lora_step_13000.safetensors`（每份 `68 MB`）、`state_step_08000.pt`、`state_step_12000.pt`、`state_latest.pt`（可随时 `--resume` 续跑）。

### 验证集 Loss 曲线（`512` 张，严格单调下降）

| Step | 累计曝光 | Epoch | `val_fm_mse` | `val_x0_l1` |
|---:|---:|---:|---:|---:|
| `0` | `0` | `0.00` | `0.03344` | `0.07555` |
| `1,000` | `32K` | `0.31` | `0.01734` | `0.04557` |
| `4,000` | `128K` | `1.25` | `0.01596` | `0.04315` |
| `8,000` | `256K` | `2.50` | `0.01518` | `0.04138` |
| `12,000` | `384K` | `3.75` | `0.01480` | `0.04071` |
| **`13,000`** | **`416K`** | **`4.06`** | **`0.01471` (`-56.0%`)** | **`0.04059` (`-46.3%`)** |

### 6 组破损验证字跨 Step 评测（`B0` 基线，固定 seed=42，20 步 dual-CFG）

| Checkpoint | Mean PSNR | Mean L1 | `㞆` (L/已见) | `杪` (L/未见) | `惟` (M/已见) | `葚` (M/未见) | `积` (S/已见) | `背` (S/未见) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Base (`0`) | `10.21 dB` | `0.2272` | `7.31` | `11.89` | `15.25` | `9.41` | `8.67` | `8.73` |
| `1,000` | `23.83 dB` | `0.0407` | `29.36` | `29.33` | `25.68` | `22.24` | `14.34` | `22.02` |
| `4,000` | `25.12 dB` | `0.0328` | `30.74` | `30.22` | `28.34` | `17.37` | `18.76` | `25.27` |
| `8,000` | **`27.42 dB`** | **`0.0256`** | `31.26` | **`30.38`** | `27.75` | **`23.31`** | `24.89` | **`26.92`** |
| **`13,000`** | **`27.39 dB`** | **`0.0256`** | **`32.19`** | `29.88` | **`28.36`** | `21.91` | **`25.07`** | **`26.92`** |

![InternVL-U Steps Progression Poster](assets/internvlu_steps_poster_13k.png)

停止原因：
- 6 组破损图 PSNR 在 **`8k → 13k` 已基本平台化**（`27.42` vs `27.39 dB`），而继续跑到 `24k` 需再耗 `~28.6 h`；
- 已获得足够强的 **`B0` 质量基线**（`lora_step_13000.safetensors`）和完整的进步曲线 poster，且随时可续训。

---

## 四、新支线实验：无 TE 的 STD Glyph-Conditioned Pixel U-Net

核心假设：上游 Agent 已确定字符与位置，**去掉 Text Encoder、直接以跨字体的标准字形图（STD）作为像素空间内容条件**，有望降低学习难度、提升未见字泛化，并带来数量级推理加速（单步前向、零 VAE、零 LLM）。

代码目录：`benchmarks/stele_joint_eval/degradation_sim/std_unet/`

| 实验 | 架构 | 输入通道 | 推理步数 | 目标 |
|---|---|---|---:|---|
| **`S0`** | Residual Pixel U-Net（无 STD） | `[damaged, bbox_mask]` (2 ch) | `1` | 盲修复上限 |
| **`S1`** | **Residual Pixel U-Net + STD** | `[damaged, std_glyph, bbox_mask]` (3 ch) | **`1`** | **核心验证：轻量单步** |
| **`S2`** | Residual Pixel U-Net + STD（Flow Matching） | `[x_t, damaged, std_glyph, bbox_mask]` (4 ch) | `4–20` | 生成式修复相对收益 |
| **`B0`** | `InternVL-U` 13K LoRA（`4.3B`） | VLM + VAE | `20` | 已有质量基线 |

**关键防抄捷径 & 防偏移泄露约束**：
- GT 字体固定为 `simkai.ttf`；
- **STD 字体严格禁止使用 `simkai` / `STKAITI`**：训练时随机从 `KaiXinSongA.ttf` / `TH-Tshyn-P0.ttf` / `NotoSerifTC.ttf` / `ZCOOLXiaoWei-Regular.ttf`（异构字体）中采样，验证/测试固定使用 `KaiXinSongA.ttf`；
- **完全固定中心 STD（零偏移/尺度泄露）**：`render_std_canonical()` 函数签名彻底移除 `bbox_xyxy`，无论输入字位于何处、多大，STD 始终严格固定在画布正中 `(size/2, size/2)`、常量字号 `0.68 × size`（`shift_x=shift_y=0.0, scale=1.0, stroke_w=0`）；训练与验证同字体时实测 `max_abs_diff = 0.0`；
- `bbox_mask` 使用 `target_bbox_xyxy_cond`（与 `B0` prompt 中 `loc_clause` 完全一致，核查 200 条样本确认 `target_bbox_xyxy_cond == target_bbox_xyxy`）；
- `damaged` 与 `clean` 图像不做任何弹性形变。

---

## 五、固定中心 `S1` `22,000 steps` 正式结果（`exp128_b80_fixedcenter_22k`）

> 早期曾试跑一版「按 GT bbox 放置 STD」的 `exp128_b80_leaky_bak`（`4K`），因存在中心偏移（`cx std=0.121, cy std=0.119`）与尺寸泄露已立即作废并归档。下文全部为**彻底移除偏移与抖动的干净版 `S1`** 结果。

训练规格：
- 模型：`StdPixelUNet(base_channels=80, channel_mult=(1,2,4,4))`，**`36.54M` 参数**（比 `InternVL-U 4.3B` 小 **`118×`**）
- 分辨率：**`128×128`**（数据集 `75%` 样本的原生分辨率）
- 训练：`eff_bs=32`（`bs=32 × accum=1`）、`bf16`、`AdamW(lr=2e-4, cosine 22K)`、`pixel_l1 + 0.2 * gradient_l1`
- 吞吐与显存：**`128.55 imgs/s`**、峰值显存 **`13.44 GB`**、单字推理耗时 **`10.16–13.85 ms` (`bs=1`)**
- 总曝光：`704,000 imgs`（**`6.88 epochs`**），总耗时 **`91.3 min`（`1.52 h`）**
- 远端路径：`4094:/root/bagel_exp/std_unet/exp128_b80_fixedcenter_22k/s1/`

### 1. 跨 Step 收敛曲线（`val=128` 张 + 固定 6 张 poster 字）

| Step | 累计曝光 | `val` PSNR | `val seen` | `val unseen` | Poster PSNR | Poster L1 |
|---:|---:|---:|---:|---:|---:|---:|
| `0` | `0` | `22.50 dB` | `21.34` | `23.50` | `15.08 dB` | `0.1264` |
| `1,000` | `32K` | `27.45 dB` | `27.81` | `27.15` | `26.27 dB` | `0.0265` |
| `2,000` | `64K` | `28.86 dB` | `29.08` | `28.67` | `27.70 dB` | `0.0239` |
| `4,000` | `128K` | `30.44 dB` | `30.44` | `30.45` | `28.74 dB` | `0.0208` |
| `6,000` | `192K` | `30.81 dB` | `30.78` | `30.83` | `29.43 dB` | `0.0192` |
| `10,000` | `320K` | `32.24 dB` | `32.11` | `32.36` | `29.69 dB` | `0.0191` |
| `13,000` | `416K` | `32.09 dB` | `31.98` | `32.19` | `30.28 dB` | `0.0180` |
| `16,000` | `512K` | `33.04 dB` | `32.57` | `33.45` | `30.16 dB` | `0.0181` |
| `19,000` | `608K` | `33.76 dB` | `33.28` | `34.18` | **`30.34 dB`** | **`0.0176`** |
| **`22,000`** | **`704K`** | **`33.97 dB`** | **`33.39`** | **`34.46`** | **`30.18 dB`** | **`0.0179`** |

> **关键发现**：`val(128)` 上未见字 **`34.46 dB`** 甚至高于已见字 **`33.39 dB`**（零过拟合），完全证明「异构固定中心 STD 字形图 → 碑刻风格」的视觉空间映射具有极强的跨字泛化能力。

### 2. 对齐 `128×128` 网格正面对比：`S1 (22K)` vs `B0 (InternVL-U 13K)`

| 指标（固定 6 组验证字） | **`S1`（`36.54M`, 1-step, `1.52 h`）** | `B0`（`4.3B`, 20-step, `~30 h`） | 差距 |
|---|---:|---:|---:|
| **Mean PSNR** | **`30.17 dB`** | `27.01 dB` | **`+3.16 dB`** |
| **Mean L1** | **`0.0179`** | `0.0267` | **`-33.0%`** |
| **Seen（`㞆 / 惟 / 积`）** | **`31.22 dB`** | `27.49 dB` | **`+3.73 dB`** |
| **Unseen\*（`杪* / 葚* / 背*`）** | **`29.13 dB`** | `26.53 dB` | **`+2.60 dB`** |
| `㞆`（轻/已见） | **`36.92 dB` (`L1 0.0070`)** | `30.12 dB` (`L1 0.0194`) | **`+6.80 dB`** |
| `杪*`（轻/未见） | **`32.47 dB` (`L1 0.0149`)** | `30.17 dB` (`L1 0.0230`) | **`+2.30 dB`** |
| `惟`（中/已见） | **`33.68 dB` (`L1 0.0100`)** | `27.37 dB` (`L1 0.0251`) | **`+6.31 dB`** |
| `葚*`（中/未见） | **`23.65 dB` (`L1 0.0271`)** | `22.26 dB` (`L1 0.0336`) | **`+1.39 dB`** |
| `积`（重/已见） | `23.05 dB` (`L1 0.0285`) | `24.97 dB` (`L1 0.0322`) | PSNR `-1.92` / **L1 更优** |
| `背*`（重/未见） | **`31.26 dB` (`L1 0.0196`)** | `27.17 dB` (`L1 0.0266`) | **`+4.09 dB`** |

![S1 Fixed-Center 22K vs B0](assets/s1_fixed22k_vs_b0.png)

![S1 Fixed-Center 22K Step Progression Poster](assets/s1_fixed22k_progression_poster.png)

### 3. 真实拓片 `FS_12_159_2.jpg` 零样本替换 `Qwen-Image-2.1` 实测（`119` 槽位）

脚本：[run_s1_replace_qwen_fs159.py](../../benchmarks/stele_joint_eval/degradation_sim/std_unet/run_s1_replace_qwen_fs159.py)  
复用 `hybrid_v4_pass1_ledger.json` 全部 **`119` 个槽位**（`light=8, medium=80, severe=31`）与完全相同的裁剪/融合逻辑，仅将 `Qwen-Image-2.1` 替换为 `S1 22K`（`ckpt_step_22000.pt`）：

| 方案 | 模型加载 | GPU 前向（`119` 槽） | 端到端耗时 | 相对 `Qwen-Image-2.1` |
|---|---:|---:|---:|---:|
| `Qwen-Image-2.1` Pass 1 | — | — | **`390.2 s`** | `1×` |
| **`S1 22K` `policy_fov`** | `0.95 s` | `0.358 s`（`bs=1`: `2.28 s`） | **`0.684 s`**（`bs=1`: `2.61 s`） | **`570.5×`（`bs=1`: `149.7×`）** |
| **`S1 22K` `scale_068`** | `0.95 s` | **`0.319 s`**（`bs=1`: `1.84 s`） | **`0.472 s`**（`bs=1`: `1.99 s`） | **`826.7×`（`bs=1`: `195.7×`）** |

![FS_12_159_2 S1 22K Zoom](assets/fs159_s1_22k_zoom.jpg)

![FS_12_159_2 S1 22K Top16 Severe](assets/fs159_s1_22k_top16.jpg)

**关键诊断（`STD` 条件利用率为零！）：**
- 视觉上 `S1 22K` **去白斑/去噪极强**（`文 / 我 / 緣 / 竟 / 說 / 世 / 白 / 因` 背景干净利落），但在真正重损无残笔的槽位（`身 / 空 / 眾 / 下 / 華 / 番`）画出了错误字形（如 `華→花`、`空→定`、`眾→呉`），而 `Qwen-Image-2.1` 16/16 全部写对。
- **5 秒因果验证（在固定 6 张合成验证字上替换 `STD` 通道）**：

| 输入条件 | Poster Mean PSNR | 逐字 PSNR | 与正确 STD 预测的 `L1` 差 |
|---|---:|---|---:|
| **正确 `STD`** | `30.18 dB` | `[36.93, 32.50, 33.68, 23.65, 23.04, 31.28]` | `0.00000` |
| **全黑 `ZERO STD`** | `30.18 dB` | `[36.84, 32.41, 33.70, 23.59, 22.99, 31.54]` | **`0.00157`** |
| **错字 `WRONG STD`** | **`30.20 dB`** | `[36.93, 32.53, 33.70, 23.75, 23.04, 31.24]` | **`0.00080`** |

### 4. 真实拓片 `FS_12_159_2.jpg` 三路终极对照：`S1 22K` vs `InternVL-U 13K` vs `Qwen-Image-2.1`

脚本：[run_internvlu_replace_qwen_fs159.py](../../benchmarks/stele_joint_eval/degradation_sim/std_unet/run_internvlu_replace_qwen_fs159.py)  
三者全部复用 `hybrid_v4_pass1_ledger.json` 相同的 **`119` 个槽位**与融合逻辑：

| 方案（`119` 槽位） | 参数量 | 步数 | 端到端耗时 | 单槽耗时 | 显存 | 最重 16 槽字形正确 |
|---|---:|---:|---:|---:|---:|---|
| **`S1 22K`**（`scale_068`） | **`36.54M`** | **`1`** | **`0.472 s`（`826.7×`）** | **`4 ms`** | `< 1 GB` | 差（未用 `STD`，`6+` 写错） |
| **`Qwen-Image-2.1` Pass 1** | `~20B` (INT8) | `8` | **`390.2 s`（`6.5 min`）** | `3.28 s` | — | **`16 / 16`**（最稳） |
| **`InternVL-U 13K` LoRA** | `4.3B` (BF16) | `20` | **`519.9 s`（`8.7 min`）** | `4.37 s` | **`10.69 GB`** | **`15 / 16`**（仅 `眾` 偏错） |

![FS_12_159_2 InternVL-U 13K Zoom](assets/fs159_internvlu_13k_zoom.jpg)

![FS_12_159_2 InternVL-U 13K Top16](assets/fs159_internvlu_13k_top16.jpg)

核心对比结论：
- **极重损单字字形**：`InternVL-U 13K` 明显碾压 `S1 22K`，成功写出 `身 / 中 / 華 / 世 / 空 / 從 / 下 / 竟 / 說 / 文 / 番 / 緣 / 我 / 白 / 因`（**`15 / 16`**，仅 `眾` 偏错），证明 `VLM` 条件确实在发挥强控制作用；
- **整页邻字保护与一致性**：`Qwen-Image-2.1 Pass 1` 依然明显领先 `InternVL-U 13K`——`InternVL-U` 在 `medium` 密集排版区出现了邻字改写/叠影（如 `說 / 別 / 尊 / 等 / 子` 附近）与局地高对比噪点；
- **合成-真实反差启示**：虽然 `S1 22K` 在合成集上比 `InternVL-U 13K` 高 `+3.16 dB`，但真实极重损下完全相反——**合成数据集里保留过强残笔是导致盲去噪捷径、掩盖真实字形条件能力差异的根因。**

**核心结论**：
1. 现有 `stele_sim_v3` 合成数据即使在 `severe` 档仍残留大量可辨笔画，使得 `S1` 通过 **`damaged + delta` 纯盲去噪**即可拿到 `33.97 dB`，**完全无视了 `STD` 通道**；
2. 这同时解释了为什么 `S1` 在合成集全面碾压 `B0`（`+3.16 dB`），却在真实彻底遮挡槽位上无法按 `STD` 补字。

---

## 六、`StdAlignUNet v2`（`simkai sw=1` 固定中心 `STD` + `CrossAttn2d`）

代码：[model_v2.py](../../benchmarks/stele_joint_eval/degradation_sim/std_unet/model_v2.py)、[dataset_v2.py](../../benchmarks/stele_joint_eval/degradation_sim/std_unet/dataset_v2.py)、[train_v2.py](../../benchmarks/stele_joint_eval/degradation_sim/std_unet/train_v2.py)、[run_v2_replace_qwen_fs159.py](../../benchmarks/stele_joint_eval/degradation_sim/std_unet/run_v2_replace_qwen_fs159.py)

设计要点：
- **100% 原始无改动数据集**（校验与磁盘 `damaged.png` `max_abs_diff = 0.0`）；
- **`STD` 改为合成器同字体 `simkai.ttf, sw=1`**（实测覆盖房山石经 `29/29` 繁体核心字），仍严格固定画布正中、零偏移零抖动；
- 独立 `StdEncoder` + `32×32` & `16×16` 二维正余弦位置编码 **`CrossAttn2d`**，参数量 **`46.97M`**，`110.6 imgs/s`，峰值显存 `15.64 GB`，训练 **`16,000 steps / 77.2 min`**。

### 全方案横评（`FS_12_159_2.jpg`，`119` 槽位）

| 实验 | 架构 / `STD` | 合成 `val` / `poster` | 合成 `SEV dSTD (ok-bad)` | `SEV ok-zero` | 真实 top-16 `L1diff` | 真实重损字形 | 119 槽耗时 |
|---|---|---:|---:|---:|---:|---|---:|
| `S1 v1 22K` | `Concat`, `KaiXinSongA` | `33.97` / `30.17 dB` | `+0.00 dB` | `+0.00 dB` | `0.00080` | 差（纯盲去噪） | **`0.472 s`** |
| **`v2_pure 16K`** | `CrossAttn2d`, `simkai sw=1` | `33.27` / `30.13 dB` | **`+0.25 dB`** | **`+4.09 dB`** | **`0.01372`** | 略优于 `v1`（`國/身/空/下`），仍远不如大模型 | **`0.674 s`** |
| `InternVL-U 13K` | `Qwen3-1.7B` + `1.8B` DiT (20 步) | — / `27.01 dB` | — | — | — | **`15 / 16`**（但邻字易改坏） | `519.9 s` |
| **`Qwen-Image-2.1`** | `~20B` INT8 (8 步) | — | — | — | — | **`16 / 16`（最稳）** | `390.2 s` |

![FS_12_159_2 v2_pure 16K Top16](assets/fs159_v2_pure_16k_top16.jpg)

![FS_12_159_2 v2_pure 16K Zoom](assets/fs159_v2_pure_16k_zoom.jpg)

### 最终结论与后续路线
1. 架构升级（`CrossAttn2d` + `simkai sw=1`）在不改动数据集的情况下将真实 top-16 `STD` 因果敏感度提升了 **`17×`**（`0.00080 → 0.01372`）、`SEV ok-zero` 达到 **`+4.09 dB`**，局部改善了 `國 / 身 / 空 / 下`；
2. 但**仅靠 100% 原始 `stele_sim_v3` 从零训练的小模型依然无法在真实重损无残笔槽位上达到大模型水准**（因为大模型自带亿级汉字先验，而小模型在原始合成数据上靠残笔盲去噪即可拿到 `33.3 dB`）；
3. **大模型路线锁定 `Qwen-Image-2.1`**；小模型路线接下来最干净有效的破局方式是：
   - **路线 A（推荐）：`Qwen-Image-2.1` 真实拓片教师蒸馏**（零人工 Mask，真实高频白斑 + 真实 `GT`，直接让 `47M` 小模型学会按 `STD` 补齐 `身 / 華 / 空 / 眾 / 下 / 番`）；
   - **路线 B（工程立即可用）：双模型路由**（轻/中损 `v2_pure 16K` `0.67 s`，重损 `Qwen-Image-2.1` 保 `16/16` 字形准确度）；
   - **路线 C（合成侧升级）**：在 `simulator_v3.py` 本身补齐真实拓片同款重度高频白斑退化档位。
