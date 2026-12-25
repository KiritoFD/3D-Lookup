# 书法单字去污与修复：数据分布、传统方法、可训练模型

- 日期：2026-12-15
- 实验位置：3090 CPU / RTX 3090；代码与结果索引提交到 3D-Lookup 主仓
- 数据：只读使用 `/root/Workspace/DiT` 现有资产；未修改原图、训练清单、latent 或 checkpoint
- 结论边界：本轮区分**外来附着物**（尘点、纤维、墨渍、边框残片）与**笔划自身损失**（淡墨、断笔、飞白）。前者可尝试删除，后者不能由去噪器凭空断言；生成式补笔属于另一个风险等级。

## 结论先行

1. 当前 raw-binary 中 57.31% 的图有形态学外来候选，clean7 中也有 49.75%；但这不是人工脏污率，合法顿笔、飞白和偏旁会被大量误报。
2. 传统安全版 `safe_cc` 在 mixed 合成退化上 IoU 0.9800、垃圾清除率 80.47%，但 clean7 恒等测试平均误删 1.38% 原墨迹，不能全量自动覆盖。
3. 3090 上训练 3,000 步的缺陷门控 RestoreNet 在合成 mixed 上 IoU 0.9948，但在真实二值脏图上门控激活面积均值仅 0.00299%，基本不工作。**合成 benchmark 通过不等于真实清洗可用。**
4. 下一步最有价值的投入不是更大的生成模型，而是 2–5k 张真实单字的人工局部 mask / raw→clean 配对，按作品留出后做真实域微调。

## 1. 为什么值得做，为什么不能直接“强力去噪”

书法单字训练数据不是普通文档扫描。脏污与合法笔画在尺度、位置和连通性上高度重叠：

- 1–2px 毛刺与 2–4px 细笔画连续过渡，3×3 opening 会直接吃掉细笔；
- 篆、隶、草书的分离部件和楷书偏旁，可能满足“贴边、远离主组件、面积较小”等装裱残片特征；
- 飞白、枯笔、顿笔的孤立墨点不是噪声，删掉会改变字形；
- 淡墨造成的阈值消失不是“多了东西”，删连通域或中值滤波无法恢复；
- 全图墨量变化很小，仍可能切断整字的一笔，因此必须同时看骨架保留率。

DiT 历史实验已经验证过这个风险：旧 v8 数据上的八轮去噪全部失败，最好的 2×2 opening+closing 仍让 5,414 / 51,321 张字（10.55%）骨架断裂，细笔组受损率 49.38%。根因是形态学结构元无法区分毛刺与细笔，而不是参数没有调好。见 `G:\GitHub\DiT\docs\archive\system_notes\30_noise_v8_deep_dive.md`。

因此本轮采用三条硬约束：

1. **先分类再处理**：外来异物与墨迹损失使用不同 mask 和不同指标。
2. **只改高置信区域**：传统安全版与学习版都保留原图其他像素，不做全图二值化、统一膨胀或全局填洞。
3. **骨架安全优先于平均 IoU**：任何平均收益都必须连同 2px 容差骨架召回、误删墨迹和逐图尾部一起报告。

## 2. 数据与标签现状

### 2.1 本轮实际读取的资产

| 资产 | 3090 路径 | 规模 | 用途 |
|---|---|---:|---|
| 原扫描 provenance 母表 | `data_audit/manifests/master.csv` | 124,486 行 | 原图路径、书家/书体/来源、eval 重叠 |
| 当前原扫描二值训练图 | `runs/pred_bias_1212/raw_binary_v2/` | 124,486 张 | 全量残留脏污分布 |
| clean7 二值训练图 | `assets/clean7/` | 102,508 张 | 全量对照、恒等安全测试、模型干净目标 |
| deep-clean v2 clean | `data_audit/manifests_v2/clean.csv` | 48,573 行 | 合成 benchmark 的干净源图 |
| restoration v2 候选 | `data_audit/deep_clean_v2/restored_v2_candidates/` | 19,609 张 | raw→restore 诊断参考，非真值 |
| DefectBank | `data_audit/defect_bank/` | 16,431 行 / 16,430 对 | 已存在版本差异诊断，不作为尘污像素标签 |

`raw_binary_v2` 已经过原分辨率 Otsu、极性修正、红印处理和部分连通域清理；它衡量的是**当前训练资产还残留什么**，不是未经处理的扫描原图。为补上这一视角，本轮另外从 `master.raw_scan_path` 分层随机抽样 4,096 张原扫描，记录纸色、对比度、红印、边缘中位亮度、原生尺寸和缩放后的残留候选。

### 2.2 现有标签能回答什么

- `quality_flags` / `v2_quality_flags`：启发式风险标记，可排序，不是像素真值。
- VLM 的 D/B/P/U/Q 轴与 trio winner：版本质量判断，不是“哪一粒是灰”的标注。
- DefectBank：`final_v1` 与 `restoration_v2` 的最大差异 patch，混有真实修复、风格变化和算法伪影。
- RepairNet 的 defect mask：合成退化或局部 CFG/VAE ROI，不是真实扫描尘污 mask。

因此，当前**没有**可直接训练真实尘污分割模型的全量像素标签。本轮先用可控合成退化训练保守修复器，同时把真实 raw→restore 仅作诊断；下一阶段必须补人工局部 mask，才能声称真实脏图修复率。

## 3. 脏污分类学与统计口径

### 3.1 五类分开建模

| 类别 | 操作定义 | 可否传统删除 | 主要风险 |
|---|---|---|---|
| 孤立尘点 speck | 非主组件、面积 ≤32px、距主组件 ≥3px | 可保守删除 | 合法顿笔/墨点 |
| 纤维/细线 fiber | 非主组件、长宽比 ≥5、短边 ≤5px、面积 8–600px | 多数可删 | 横、竖、提等独立细笔 |
| 紧凑墨渍 blot | 非主组件、圆度 ≥0.45、填充度 ≥0.55、距主组件 ≥3px | 小 blot 可删 | 粗墨点、印章局部 |
| 边框残片 border | 贴边且面积不超过主组件 5% 的非主组件 | 可删，但需字形保护 | 贴边偏旁、切字 |
| 墨迹损失 fade | 原墨迹被纸色/噪声覆盖，阈值后变淡或消失 | 不能靠删组件修复 | 补笔会改变字形 |

`dirt_score = 外来候选像素 / 全部墨迹像素`，只用于排序和分层抽样，不当作人工脏污率。

### 3.2 全量统计结果

| 数据集 | n | speck | fiber | blot | border | 任一候选 | dirt_score p50 / p95 / p99 |
|---|---:|---:|---:|---:|---:|---:|---:|
| raw-binary v2 全量 | 124,486 | 41.29% | 2.18% | 34.64% | 0.00% | 57.31% | 0.12% / 8.75% / 15.27% |
| clean7 全量 | 102,508 | 30.49% | 2.25% | 30.06% | 0.00% | 49.75% | 0.00% / 8.30% / 14.74% |
| 原扫描随机抽样 | 4,096 | 74.83% | 4.22% | 40.38% | 11.57% | 80.40% | 1.38% / 19.07% / 70.36% |

原扫描抽样中 4,092 张有效、4 张在缩放后无可用对比度；60.50% 的边框中位亮度低于 127，73.93% 为彩色图，0.71% 检出红印，原生尺寸中位数为 240×245。缩放后灰度中间调占比均值为 48.92%，说明纸色、光照和扫描噪声才是原图的主要“脏”的来源。当前 raw-binary 已全部归一为白底黑墨、纯二值、四周留白，因此反色、灰度纹理和贴边候选率都为 0；`border=0` 是裁切/留白管线的结果，不代表原始扫描没有边框残片。

按书体看，候选率并不随“潦草程度”单调变化：楷书 66.89%、行书 43.90%、草书 39.31%；草书仅 2,442 张，且其合法孤立点/连笔更容易被形态学规则漏分或误分。来源差异更明显：MCCD 的 fiber 候选率 17.11%，而 jdj_v4_clean 仅 1.23%，说明纤维/装订痕主要受采集来源影响，不能只按书体设一个全局阈值。

分布图：`docs/research/calligraphy_denoise/distribution.svg`（由 `analyze.py` 生成）。

![当前二值训练数据的残留外来候选率](research/calligraphy_denoise/distribution.svg)

### 3.3 统计解释

1. **当前二值资产已经清掉了大多数“经典噪点”，但没有清掉所有孤立墨点。** raw-binary 的反色率、灰度纹理率、贴边率都是 0；原扫描中 11.57% 的贴边候选在居中留白后也归零。残留主要是 speck 与紧凑 blot，而不是纤维或边框。
2. **49.75% 的 clean7 图仍有形态学异物候选。** 这不能直接解读为 clean7 脏，因为楷书顿笔、收笔、散点、枯笔和偏旁会满足同样规则。clean7 的 dirt_score 中位数是 0，但 p95 仍为 8.30%，说明少数图确有较多候选，只是分布长尾。
3. **来源比书体更值得单独设阈值。** MCCD 的 fiber 候选率 17.11%，jdj_v4_clean 为 1.23%；混在一起调一个 opening 核尺寸，会让某一类数据被过度处理。
4. **原扫描的主要问题是极性和纸张/光照，不是“黑点”。** 60.50% 的原扫描需要极性修正，48.92% 的缩放后像素处于灰度中间调；直接套二值去污算法会漏掉真正影响训练的背景纹理。
5. **候选率不是脏污率。** 本轮没有人工像素真值，57.31% 只表示“规则找到了可疑孤立组件”；真正自动清洗前必须用 clean7 恒等测试和人工 mask 校准误杀率。

## 4. 传统方法对照实验

### 4.1 方法

| 方法 | 做法 | 预期问题 |
|---|---|---|
| `none` | 原图 | 基线 |
| `median3` | 3×3 中值 | 平滑细笔、收笔 |
| `nlm` | Non-local means | 可能抹淡枯笔纹理 |
| `otsu` | 全图 Otsu 二值化 | 丢灰度层次、淡墨 |
| `cc24` | 删非主且面积 <24px 组件 | 不区分合法孤立点 |
| `open3` | 3×3 二值 opening | 已知会断细笔 |
| `bg_otsu` | 21×21 形态学背景估计 + 归一化 + Otsu | 全局重写，风格风险高 |
| `safe_cc` | 仅删本轮分类为 speck/fiber/blot/border 的候选，其他像素原样保留 | 仍可能误删合法点/部件 |
| `safe_hybrid` | `safe_cc` 后仅在发生变化的像素上做一次中值 | 可能扩大改动范围 |

### 4.2 合成 benchmark

从 deep-clean v2 的 48,573 张 clean 图中确定性取 288 张，每张生成 speck / fiber / blot / border / fade / mixed 六种退化，共 1,728 个输入、15,552 次方法评估。目标图已知，报告：

- Ink-IoU、precision、recall；
- 误删原墨迹比例 `ink_damage`；
- 外来垃圾清除率 `clutter_removed`；
- 淡墨修复率 `ink_loss_repair`；
- 2px 容差骨架 precision / recall / F1；
- 灰度 MAE（避免淡墨仍保持二值 IoU=1 的假象）。

mixed 退化的均值结果：

| 方法 | Ink-IoU | 垃圾清除率 | 误删原墨迹 | 2px 骨架召回 | 骨架 F1 | 灰度 MAE |
|---|---:|---:|---:|---:|---:|---:|
| 原图 | 0.9626 | 40.16% | 0.00% | 99.93% | 0.9086 | 0.0041 |
| `safe_cc` | **0.9800** | 80.47% | 0.83% | 98.44% | **0.9618** | 0.0027 |
| `safe_hybrid` | 0.9683 | **84.51%** | 1.50% | 88.33% | 0.9180 | 0.0037 |
| `median3` | 0.9615 | 68.37% | 0.98% | 88.29% | 0.9105 | 0.0054 |
| `otsu` | 0.9339 | 31.78% | 0.00% | 97.20% | 0.8762 | 0.0219 |
| `cc24` | 0.9628 | 40.50% | 0.00% | 99.93% | 0.9090 | 0.0041 |
| `open3` | 0.9612 | 72.63% | 2.20% | 88.69% | 0.9195 | 0.0194 |
| `bg_otsu` | 0.8570 | 28.50% | 8.05% | 91.41% | 0.6703 | 0.0322 |

分类型看，`safe_cc` 在 speck 上清除率 94.76%、IoU 0.9907，在 blot 上清除率 85.87%、IoU 0.9892；fiber 只有 54.49%，因为与笔画相交或尺度不够“纤维”的候选会漏过。border 仅 34.72%，说明连通域规则不足以处理贴边长条。fade 则完全相反：`safe_cc` 的 IoU 只有 0.2013，而逐图 Otsu 达到 0.9696、骨架 F1 0.9520；后者恢复了二值轮廓，但灰度 MAE 仍为 0.0174，且会丢失原有墨色层次。

这组结果支持“分类型路由”，而不是找一个通用滤波器：外来附着物用保守组件/学习门控；淡墨用逐图阈值或色调恢复；真正断笔不在这组方法的承诺范围内。

![合成退化与传统方法对照](research/calligraphy_denoise/synthetic_methods.jpg)

### 4.3 clean7 恒等安全测试

随机取 512 张 clean7，把每张图同时当作输入和参考，考察各方法会误改多少“假定干净”的数据。这里不追求高分，而是看 `safe_cc` 是否仍会删点、断骨架，以及强方法是否明显改变字形。

| 方法 | 恒等 Ink-IoU | 误删原墨迹 | 2px 骨架召回 | 骨架 F1 | 灰度 MAE |
|---|---:|---:|---:|---:|---:|
| `safe_cc` | 0.9862 | 1.38% | 98.12% | 0.9900 | 0.0020 |
| `safe_hybrid` | 0.9786 | 1.77% | 93.56% | 0.9643 | 0.0033 |
| `median3` | 0.9918 | 0.44% | 95.16% | 0.9731 | 0.0013 |
| `cc24` / `nlm` / `otsu` / `bg_otsu` | 1.0000 | 0.00% | 100.00% | 1.0000 | 0.0000 |

`cc24` 在 clean7 上完全恒等，是因为这批图几乎没有面积 <24px 的组件；但它在合成 speck 上只清除 28.76% 的垃圾，说明“干净图上不动”并不等于“脏图上有效”。`safe_cc` 平均会误删 1.38% 的原墨迹，骨架召回 98.12%，因此**不能直接全量自动覆盖训练集**；必须按书体/来源设门槛并人工复核长尾。

### 4.4 真实 raw→restoration_v2 诊断

随机取 384 张有 restoration_v2 候选的真实 raw-binary，比较各方法与该参考的差异。该参考本身是算法输出，只用于发现明显不合理的方法，不作为准确率或人工真值。

384 张真实 raw→restoration_v2 诊断中，原图对该参考的 Ink-IoU 均值为 0.6428，`safe_cc` 为 0.6386，`dit_denoised_v1` 为 0.6379，`bg_otsu` 为 0.6428。所有方法都没有明显接近 restoration_v2；这不是说清洗无效，而是说明 **restoration_v2 与 raw-binary 的灰度/阈值风格差异太大，不能当作像素真值**。该参考下原图的“误删墨迹”也有 15.59%，恰好暴露了用算法产物当 GT 的风险。

真实脏图板 `real_dirty_methods.jpg` 中可以看到：`safe_cc` 能去掉部分孤立点和贴边细线，`cc24` 偶尔会删掉合法小部件，`bg_otsu` 容易把整字重写，`dit_denoised_v1` 与 raw 的差异很小，restoration_v2 则明显更淡。视觉观察只作为定性旁证；最终结论以合成真值与 clean7 恒等安全测试为准。

![真实脏图方法对照](research/calligraphy_denoise/real_dirty_methods.jpg)

## 5. 可训练模型：保守缺陷门控修复器

### 5.1 任务定义

输入 `I ∈ [0,1]^(3×256×256)`：墨迹图、7×7 局部均值、Sobel 梯度幅值。网络输出：

- 缺陷 logit `D`：哪些像素可能需要修复；
- 有界残差 `Δ = 0.35·tanh(raw)`：最多改变 0.35 的墨迹强度。

推理时只有在 `sigmoid(D) ≥ threshold` 的位置应用 `I + Δ`，其他位置逐像素保持输入。阈值默认 0.7，并扫描 0.5 / 0.7 / 0.9。这样模型不能自由重写整字，也不能把低置信区域偷偷涂抹。

### 5.2 网络与损失

- 4 层 U-Net，通道 24 / 48 / 96 / 192，GroupNorm + SiLU，双卷积；
- 损失 = 0.5×加权缺陷 BCE + 缺陷区 L1 + 0.15×区域外残差 L1 + 0.1×缺陷区 Sobel 边缘 L1；
- BF16 AMP、channels_last、batch 32 / microbatch 8、AdamW、100 步 warmup + cosine；
- 训练集按 `source_group_id` 分组划分，剔除 eval200 重叠行，避免同作品泄漏；
- 干净样本占 10%，迫使网络学会“不动正常字”；fade 单独占 10%，避免把所有问题当删除任务。

### 5.3 为什么先用合成退化

1. 当前没有真实尘污像素 mask；
2. 合成退化可以精确控制类型、严重度和区域，能计算 clutter removal 与 ink damage；
3. clean7 是真实书法字形，不是随机线条，能保留笔锋、枯笔和间架结构；
4. 合成 benchmark 只证明“对已知退化过程有效”，不能替代真实脏图测试。

### 5.4 3090 pilot 训练结果

3090 pilot 已完成 3,000 步：train 92,153 行、validation 10,355 行，按 `source_group_id` 分组，eval200 重叠为 0；墙钟 563.94 秒，约 5.61 step/s。最佳 checkpoint 为 step 3,000，SHA256 `19c0678cb4ece995366ff4296b1ecf21f82e02408e105fd73941b8eb9e3a87f0`。

合成验证（每类 64 张，阈值 0.7）：

| 类型 | 输入 IoU | RestoreNet IoU | 垃圾清除率 | 墨迹修复率 | 误删原墨迹 | 骨架 F1 | 灰度 MAE |
|---|---:|---:|---:|---:|---:|---:|---:|
| speck | 0.9852 | 0.9958 | 73.21% | — | 0.00% | 0.9831 | 0.0008 |
| fiber | 0.9899 | 0.9988 | 89.82% | — | 0.00% | 0.9972 | 0.0005 |
| blot | 0.9911 | 1.0000 | 100.00% | — | 0.00% | 1.0000 | 0.0004 |
| border | 0.9138 | 0.9889 | 89.06% | — | 0.00% | 0.9857 | 0.0050 |
| fade | 0.3438 | 1.0000 | — | 100.00% | 0.001% | 1.0000 | 0.0290 |
| mixed | 0.9636 | 0.9948 | 94.23% | — | 0.00% | 0.9881 | 0.0017 |
| clean | 1.0000 | 1.0000 | — | — | 0.00% | 1.0000 | 0.0000 |

合成结果说明“缺陷门控 + 有界残差”能够学会任务，且没有重写干净字。但 fade 的灰度 MAE 仍为 0.0290，说明它恢复的是二值轮廓，不是原始墨色浓淡。

**真实迁移测试给出了关键的否定结果。** 在 512 张 clean7 恒等集上，阈值 0.7 的模型只改动 0.00041% 像素，IoU 保持 1.0；在 384 张真实 raw→restoration_v2 诊断对上只改动 0.00326% 像素，IoU 与原图同为 0.622117。对 dirt_score 最高的 72 张真实图，门控最大概率中位数仅 0.1418，激活面积均值仅 0.00299%，最大也只有 0.0687%。也就是说，**合成训练很好的模型在真实二值脏图上几乎不工作**。

阈值 0.5 / 0.7 / 0.9 在合成 mixed 上几乎相同（IoU 0.99315、骨架 F1 0.97287），因为合成分布上门控概率已高度饱和；这条阈值曲线不能当作真实安全校准。

![合成退化下的 RestoreNet](research/calligraphy_denoise/model_synthetic_methods.jpg)

![真实脏图上的 RestoreNet 与 safe_cc](research/calligraphy_denoise/model_real_methods.jpg)

结论：pilot 证明了训练/推理链路和保守损失可行，但**不证明真实清洗可用**。合成污点与真实残差在尺度、灰度、位置和“是否合法笔画”上分布不同；下一步必须补真实局部 mask 或人工确认的 raw→clean 配对，再做真实域微调。当前 checkpoint 只作为研究基线，不接入自动训练集清洗。

运行目录：

```text
/root/Workspace/3D-Lookup/research_runs/calligraphy_denoise_20261215/restore_net/
```

checkpoint 与哈希、日志和验证指标只登记远端路径与 SHA，不把大权重重复提交到 Git。

## 6. 对 UniHIR 的改进路线

UniHIR 页级管线当前是“BAGEL 定位 + 文本状态 + AR 修复”。单字去污器不应替代定位，也不应直接决定文字内容；它适合放在**证据预处理 / 数据清洗**层：

1. **页级证据预处理**：对裁出的单字格先做极性归一、外来异物候选检测；只把候选和原图一起交给模型，不自动改原图。
2. **难例分流**：dirt_score 高但骨架完整的图先走传统安全版并人工复核；RestoreNet 只有在真实域微调并通过盲审后才能进入这一分支。骨架已断、墨迹大段缺失的图走人工/生成式修复队列。
3. **双路输出**：同时保存原图、mask、修复候选和改动报告。UniHIR 的后续识读必须能回看原图，避免清洗器引入新证据。
4. **禁止自动改标签**：修复器只能改变像素，不能把简体/繁体、异体字或草书结构“修成”另一个字。
5. **页级混合继续维持本地定位**：3090 远程 VLM 的像素 grounding 已实测不可靠，单字去污研究不改变这一结论。

推荐接口状态机：

```text
raw glyph → polarity / candidate detector
  ├─ no candidate → unchanged
  ├─ foreign-only, high confidence → safe_cc → audit diff
  ├─ foreign-only, real-domain model validated → RestoreNet → audit diff
  ├─ ink loss / broken skeleton → hold for generative or human repair
  └─ ambiguous → keep both, attach mask + metrics, never overwrite
```

## 7. 对 DiT 书法训练数据的清洗路线

### 7.1 现在就能做的低风险处理

- 保留原扫描与 raw-binary 母版，所有清洗结果写新版本目录；
- 只处理高置信外来异物，输出 mask 与逐图骨架召回；
- 对 clean7 做恒等回归，任何骨架召回下降超过阈值的样本进入复核；
- 草书单独设更保守门槛，不能套用楷书阈值；
- 不自动填洞、不全局二值化、不统一膨胀、不自动改字标。

### 7.2 训练数据怎么补

| 阶段 | 数据 | 目标 | 验收 |
|---|---|---|---|
| P0 传统安全版 | 全量 raw-binary + clean7 恒等测试 | 建立可解释基线 | 骨架召回、误删率、人工抽检 |
| P1 合成 RestoreNet | clean7 在线退化 + 真实分布参数 | 验证“门控+残差”可行性 | 合成六类指标 + 真实脏图盲审 |
| P2 真实 mask 标注 | 从高 dirt_score 真实图中分层抽 2–5k 张 | 训练真实缺陷分割/修复 | 双人标注 IoU、难例仲裁 |
| P3 真实配对微调 | 人工确认的 raw→clean 局部对 | 缩小合成/真实域差 | 按作品留出、未见字/书体测试 |
| P4 生成式补笔 | 仅骨架断裂且无干净替代的样本 | 恢复缺失笔画 | 字形一致性、人工通过率、风格漂移 |

P2 标注规范必须包含：`foreign / ink_loss / ambiguous / legitimate_stroke` 四类像素或笔划级标签，并记录书体、笔宽、脏污是否接触笔画。只有“异物与笔画接触”的样本才需要学习式修复；完全分离的小尘点传统方法已足够。

### 7.3 训练与评测协议

- 按作品 / `source_group_id` 划分，不按随机行；
- 至少保留未见字、未见书家×书体、未见来源三个测试层；
- 报告 mean + p10 + 受伤率，不只报告均值；
- 骨架指标用 2px 容差，同时报告原骨架保留率；
- 人工盲审原图、传统版、学习版、参考版，打乱顺序；
- 任何自动清洗都先生成 diff board 和 mask，不直接覆盖训练集。

## 8. 复现与产物

代码：`tools/calligraphy_denoise/`。本地与 3090 均通过 11 项 unittest，`ruff check` 无告警；checkpoint 加载统一走 `load_restore_model`，并有“权重确实载入”的回归测试。

```bash
# 3090；结果写到独立 run 目录
cd /root/Workspace/3D-Lookup/research_runs/calligraphy_denoise_20261215/tools
bash run_3090.sh

# 单图 / 目录推理
/root/miniconda3/envs/s4_cpu_eval/bin/python restore.py \
  --checkpoint /root/Workspace/3D-Lookup/research_runs/calligraphy_denoise_20261215/restore_net/checkpoints/best.pt \
  --input /path/to/glyphs --output /path/to/restored --threshold 0.7
```

本轮提交的小型结果：

- `docs/research/calligraphy_denoise/summary.json`：全量统计、分类型指标、协议；
- `docs/research/calligraphy_denoise/real_audit_sample.csv`：分层真实审计样本；
- `docs/research/calligraphy_denoise/distribution.svg`：分布图；
- `docs/research/calligraphy_denoise/real_dirty_methods.jpg`：真实脏图方法对照；
- `docs/research/calligraphy_denoise/synthetic_methods.jpg`：合成对照；
- `docs/research/calligraphy_denoise/synthetic_metrics.csv` / `clean7_safety_metrics.csv` / `real_reference_metrics.csv`：传统方法逐项均值与分位数；
- `docs/research/calligraphy_denoise/model_completion.json`：训练完成状态、最佳 step 与 checkpoint SHA；
- `docs/research/calligraphy_denoise/model_validation.json` / `model_threshold_sweep.json`：合成验证与阈值扫描；
- `docs/research/calligraphy_denoise/model_checkpoint_evaluation.json`：真实参考、clean7 恒等与门控诊断；
- `docs/research/calligraphy_denoise/model_synthetic_methods.jpg` / `model_real_methods.jpg`：模型合成与真实输出对照。

大特征表、逐图输出与 checkpoint 保留在 3090 run 目录，Git 只保存可审查结果与复现代码。
