# Stele V6.1 训练说明（SimKai SW=1 + V3 富化损伤 + 全量 FPHDR）

> 历史记录。2026-12-23 起，4094 的 GPU 2 已转为 [V7.1 单卡串行实验](stele-v71-yd-ds.md)。下文的旧进程、命令与双优化器配方仅供回溯。

## 1. 训练到底更新哪些模块？

旧双优化器训练曾在 `4094` GPU 2 的 `v61_full` 会话运行，输出保存在 `runs/v61/joint_kai_v3_full48h_big64k4`。

| 模块 | 代码 | 参数量 | 是否更新 | 角色与说明 |
| :--- | :--- | :---: | :---: | :--- |
| **逆渲染器 / 高度预测器 `E`** | `stele_train/inverse.py:Inverse` | **`31,120,026`** (`31.12M`) | **是（主模型）** | 5 级 Residual U-Net `(64,128,256,512,768)` + 2 层 Attention；输出 `k=4` 候选相对深度 `H_candidates`、异方差尺度 `scales`、混合权重 `logits`、可见性 `visibility`，以及拓印干扰参数预测头 `Nuisance`（`ink, fade, uneven, paper, tau, temp, psf, gamma, black, stain` 与 4×4 低频不均匀网格） |
| **`E` 的 EMA 副本** | `joint_loop.py` | `31,120,026` | 滑动平均 (`0.995`) | 用于验证、`best_synth.pt` / `best_real.pt` 与 `milestones/` 落盘 |
| **神经损伤代理 `G`** | `stele_train/damage.py:Damage` | **`550,085`** (`0.55M`) | **是（独立并行监督）** | `width=64` 轻量残差 U-Net；输入 9 通道 V3 控制场 + 4 维系数，拟合 V3 精确材料剥落。**`use_learned_g: false`**：默认**不回灌** `E`，仅作并行可微代理评估（防止早期模糊代理污染锋利断口与裂纹） |
| **物理拓印渲染器 `R1s`** | `stele_train/rubbing_torch.py:Renderer` | **`0`** | **冻结 (`requires_grad=False`)** | 固定算子与参数：`mode="R1s"`, `eps=0.08`, `drop=0.75`, `fwd_chunk=16`（无梯度 `gap()`）, `bwd_chunk=128`（真实反向）；3 尺度 soft-closing (`radii(256)=(7,21,56)`) + sigmoid contact + 高斯墨晕 + Beer-Lambert + PSF + gamma。真实支路只**穿过** `R1s` 回传梯度更新 `E` 与 `E.nuis` |
| **CPU 端 V3 几何与损伤分布** | `stele_train/geometry.py` + `simulator_v3.py` | **`0`** | **固定规则** | 纯 SimKai SW=1 `kai_sw1` + 固定实碑 PSD 缓存 + 固定 15 档程度/12 类部位采样分布 |
| **对抗判别器 (GAN D)** | 无 | **`0`** | **无** | **本训练没有 GAN 判别器**，避免模式坍缩与对完好笔画的虚假纹理幻觉 |

### 损失项
- **合成支路（`E`，100% 精确 V3 物理真值）**：异方差 Laplace NLL（`scale` 下限提高至 `0.04`，消除 `s=0.02` 梯度尖刺）+ `0.25 * L1` 锚点 + `0.3 * grad L1` + `0.1 * normal cos` + `0.05 * canonical raking RGB L1` + `ink/visibility` 监督 + 兄弟视角一致性（`brothers=0.25`）+ `k=4` RWTA 预热与均衡正则（`balance=True`）。
- **真实支路（`E` 经冻结 `R1s` 闭环）**：多尺度 Charbonnier 重渲染误差（`1,2,4,8` 池化尺度）+ 梯度误差 + 干扰网格平滑正则 + 高度尖刺惩罚；权重 `lambda_real` 从 `0.05` 线性升至 `0.15`（前 `30,000` 步）。
- **损伤代理支路（`G`）**：破损区加权 L1（`1 + 4 * dmg`）+ 梯度 L1；强制硬约束 `env == 0` 且 `crack == 0` 处输出严格为 `0.0`（`G_intact_leak_max = 0.0`）。

---

## 2. 数据改造与零泄漏校验

### 2.1 对旧版 `stele_v61` 的 5 项核心修正
1. **字形源**：从混采多字体 + 35% 真实代理的旧 `glyph_bank` 切换为固定 **SimKai SW=1**（`runs/v61/kai_sw1`，`27,440` 字：`train 25,940 / val 750 / test 750`，字体 SHA256 `95b3e693...`，零形变）。
2. **石头与破损配方**：废弃旧版自写大团块 + 21px 粗裂纹 + 正弦底波，改为复用经验证的 `simulator_v3.py` 断口底面、墨岛与 1–4 条脆性锯齿裂纹。
3. **消除完好区漏损**：移除 `geometry.py` 的 `np.maximum(env, 0.08)` 与 `damage.py` 的 `env.clamp_min(0.08)`，加精确阈值与硬断言 `max(h0[undamaged] - hd[undamaged]) == 0.0`。
4. **切断代理污染**：默认 `use_learned_g: false`，`E` 全程吃精确 V3 物理真值。
5. **稳态损失下限**：Laplace 尺度下限 `0.02 → 0.04`，并补充 `0.25 * L1` 锚点。

### 2.2 富化 V3 损伤分布（纯 SimKai SW=1）
- **程度覆盖（6 档 / 15 组合）**：`none/intact (8%)`、`ink_only (10%)`、`micro (6%, cov 0.03–0.09)`、`light`、`medium`、`severe (cov 0.40–0.64)`、`extreme (10%, cov 0.62–0.88, depth 0.85–1.40, rough 0.90–1.45)`。
- **空间部位（12 类）**：`corner / opposite_corners / edge / half_cliff / spot / center / multi_spot / diagonal / strip / ring / neighbor_gap / uniform`，局部锐度 `loc_strength` 扩至 `0.65–3.0`（`micro` 为 `1.4–3.0`）。
- **多形态脆性裂纹**：新增 `medium/D`；`medium/severe/extreme` 剥落 `20%` 概率叠加副裂纹，裂纹数 `1–4` 条，`crack_gain` `0.95–1.45× depth`。
- **60 场景零泄漏压测**：`max_leak = 0.0`，12 类部位与全部程度档位均正常命中。

### 2.3 全量零泄漏 FPHDR 真实拓片库（`runs/v61/real_full_fphdr`）
排查确认：`HIRBench-DGL/real`（`1,114` 页）100% 是 `FPHDR_ACL2025`（`1,664` 页、`822,184` 字框、`4,971` 不重复汉字）的子集；`HIRBench-AR/real` 重叠 `1,113/1,114`；`real490` 评测集（`490` 页、`228,654` 字框）与 `DGL/real` 页面重合度为 **`0 / 490`**。

旧 `runs/v61/bank` 因按卷误杀 14 卷 + 硬限制每页 75 字配额，只用了 `10,947` 张（`2.16%`）。新版 [real_full_bank.py](../../stele_train/real_full_bank.py) 改为**按页严格剔除 `real490` + 取消每页配额 + 内存预加载（`1,174` 页约 `2.1 GiB` RAM，索引仅 ~15 MB）**：
- `real490_overlap = 0`（硬断言）
- `train`（`1,062` 页）：**`504,922` 张**（`intact 405,269 / partial 87,593 / severe 12,060`，扩容 **`46.1×`**；开启 `balanced_real_kinds: true`：`25% / 45% / 30%`）
- `val`（`vol 2`，`38` 页）：**`50,369` 张**
- `test`（`vol 21`，`74` 页）：**`35,025` 张**
- 极性抽样中位数 `p10/p50/p90 = [12.0, 54.0, 104.0]`（0 张反转，全黑底白字）
- `context` 升级为真实 **`3×` 视野** 邻字裁剪（不再原地缩放单字）
- `preload`: `16.66s`；`sample_batch(16)` 内存读取 `24.9 ms`

---

## 3. GPU 2 Infra 优化与实测基准

优化手段：
1. **双 Renderer 分块**：无梯度 `gap()` 前向 `fwd_chunk=16`（L2 局部性最优）；可微 `real()` 反向 `bwd_chunk=128`（实测快 **2.1–3.2×** 且更省显存）。
2. **`Damage` 切片（`g_microbatch=8`）**：解决 `512×512` 控制场直接吃爆 14+ GiB 显存导致 OOM 的问题。
3. **向量化 GPU `nuisance_batch_torch()`**：将主线程串行 CPU 拓印干扰场（`~252 ms/24`）迁至 GPU（**`2.19 ms/24`，115× 加速**）。
4. **后台 `Prefetcher` + TF32 + cuDNN benchmark + fused AdamW + 批量日志 flush + `expandable_segments:True`**：`wait_s` 降至 **`~0.001 s`**。
5. **稳态甜点配置 (`mb=24, rb=32, g_mb=8`)**：

| 配置（`big64_k4` + `expandable_segments:True`） | `ms/step` | 合成 `sv/s` | 真实 `rv/s` | 总吞吐 `tot/s` | Peak / Reserved |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 旧基线 (`base32_k1`, `mb4×4`, `rb2`) | `~970` wall | `16.5` | `2.1` | `18.6` | `2.93G / 3.47G` |
| `mb24_rb16_g8` | `1045.9` | `22.9` | `15.3` | `38.2` | `13.41G / 13.42G` |
| `mb24_rb24_g8` | `1186.3` | `20.2` | `20.2` | `40.5` | `12.72G / 14.73G` |
| **`mb24_rb32_g8`（正式采用）** | **`1343.0`** | `17.9` | **`23.8`** | **`41.7`** | **`18.36G / 19.12G`** |
| `mb32_rb16_g8` | `1317.4` | `24.3` | `12.1` | `36.4` | `16.15G / 18.58G` |
| `mb36_rb16_g6` | `1459.3` | `24.7` | `11.0` | `35.6` | `20.00G / 21.05G` |
| `mb40_rb16_g8` | `1666.4` | `24.0` | `9.6` | `33.6` | `20.47G / 23.01G` |

*(注：`channels_last` 在 `GroupNorm + bfloat16` 下反而变慢，已实测排除。)*

---

## 4. 正式运行与归档记录

- **正式运行**：`./tmux` 会话 `v61_full`（`scripts/v61_joint_kai_v3_full_big64k4.sh`，`configs/v61_single4090.yaml`）
  - 输出：`runs/v61/joint_kai_v3_full48h_big64k4`
  - 实测资源：`nvidia-smi` **`21,093 / 24,564 MiB`**（`20.08 GiB` res），**利用率 `100%`**，`312.2 W`，`2730 MHz`，稳态 **`1.403 s/step`**，`wait_s = 0.00093 s`
  - 计划与 ETA：`steps = 130,000`（`hours = 96` 不硬截断），预计 **`~50.7h`** 自然跑完（覆盖 **`247 万`** 合成场景 + **`416 万`** 真实张次 ≈ `8.2` 遍全量 FPHDR）
  - 存档策略：`latest.pt`（每 1k 步或 20 min / `SIGTERM` 优雅存档）、`best_synth.pt`、`best_real.pt`、`milestones/ema_step_XXXXXX.pt`（每 10k 步）
- **保留归档**（均未删除）：
  - `runs/v61/joint/`（早期混采，step 1250 退役）
  - `runs/v61/joint_kai_v3/`（`base32_k1` V3+SimKai SW=1，step 1500：`E_mae=0.0803`, `E_normal_deg=2.01°`, `real_obs=0.0773`）
  - `runs/v61/joint_kai_v3_48h_big64k4/`（`big64_k4` 旧真实库，step 1874：`best_synth=0.0704`, `E_oracle_mae=0.0663`, `E_normal_deg=1.77°`）
