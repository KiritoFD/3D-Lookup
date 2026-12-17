# UniHIR Local Pipeline 与接入 3D-Lookup Caption 的整套修复管线设计

> **阶段决策（2026-12-17）**：暂停 P2 微调训练。当前仓库仅包含两张真实碑帖样张（`FS_12_138_2.jpg` 与 `FS_12_159_2.jpg`），OCR 仅提取出 24 个可用字符框，数据规模远不足以支撑跨碑刻泛化的 Caption 对齐微调。本文档固化前期已验证的实验结论，并给出当前免训练 **Local Pipeline 基线** 以及后续接入 **3D-Lookup（`stele3d`）** 后的完整修复管线设计。

---

## 一、前期实验核心结论

### 1. 冻结 UniHIR 权重强绑定于「蓝底 + 黑字」视觉条件与固定指令

- **全局 Full AR 蓝框 vs 黑框消融**（`FS_12_159_2.jpg`，128 框，50 步 Flow，seed 42，PyTorch SDPA）：
  - `full_blue`（原版 `AnnotationRenderer` 蓝底 + 标准黑字）：耗时 **764.73 s**，峰值分配显存 **19.91 GiB**，改动 **1,849,748** 像素；所有蓝框完整消除，笔画自然融入碑帖底纹（[full_blue.png](../validation/full_ar_box_ablation/full_blue.png)）。
  - `full_black_fill`（仅将框色改为黑底 + 白字，其余配置完全一致）：耗时 **758.49 s**，峰值显存 **19.91 GiB**，改动 **1,818,554** 像素；模型未能消除黑框，反色输出后直接在原图上残留 128 个白底黑字方框（[full_black_fill.png](../validation/full_ar_box_ablation/full_black_fill.png)）。
- **P0 Caption 敏感性 4 组对照**（固定 `512×512` 裁剪、同一 Mask、seed=42、50 步、`cfg_text_scale=1.0`，仅改文本指令）：
  - 视觉条件图上为「依、汝、所、說」，当文本指令故意改为完全不同的目标字「龍、壽、永、和」（`D_wrong_char`）时，Mask 内与原版指令（`A_original`）的 `MAE` 仅为 **2.389**，生成字符仍然完全跟随视觉条件图（[caption_sensitivity_4arm.png](../validation/p0_validation/caption_sensitivity_4arm.png)）。
  - **结论**：冻结生成器当前几乎不响应文本侧的细粒度语义控制，因此不能在不解决空间 Mask 修补的前提下直接堆长 Caption。

### 2. 局部 AR 早期失败原因与 Phase A / Phase B 修复验证

早期局部改造失败的五个直接原因：
1. 去掉标准字形或改用带像素坐标的分布外（OOD）Prompt，导致冻结模型退化为复制纯色块或原图；
2. 紧致 `512×512` 裁剪（`context=48`）在密集区 Mask 占比过高，丢失全局墨色与风格参照；
3. 像素级硬框粘贴放大了框内亮度漂移，形成矩形灰块接缝；
4. 将局部带伪影的中间结果喂回 HSR，导致 HSR 误检或停滞重复；
5. 密集页拆成 20 个 ROI（`20×50=1000` 步 Flow）反而比 Full AR（`1×50=50` 步）更慢。

对应的两阶段推理修正（[local_ar.py](../../local_ar.py)、[utils.py](../../utils.py)、[modeling/bagel/bagel.py](../../modeling/bagel/bagel.py)）：
- **Phase A**（恢复原版蓝底黑字条件与原版训练 Prompt + `roi_size=768, context=96` 扩大上下文 + 非 Mask 区域线性色调对齐 `_align_roi_tone`）：耗时 **1012.70 s**（9 个 ROI），左中部百余字符已无灰块伪影，仅右侧边缘少数字符仍有轻微灰底残留（[local_phase_a.png](../validation/local_phase_ab/local_phase_a.png)）。
- **Phase B**（Phase A + Rectified Flow 潜空间投影约束，且分离 `M_latent` 与 `M_pixel`）：耗时 **1015.32 s**，峰值分配显存 **18.39 GiB**，改动 **479,850** 像素（Mask 外严格零改动）；右侧残留灰框完全消失，全页 128 字自然融入底纹（[local_phase_b.png](../validation/local_phase_ab/local_phase_b.png)）。

### 3. `M_latent` 与 `M_pixel` 分离的多尺度边界验证

由于 BAGEL 1 个生成 token 对应 `16×16` 输入像素，直接双线性下采样像素 Mask 会在边界产生大量半投影 token。将 `M_latent` 改为 **MaxPool + 向外膨胀 1 个 token**（覆盖 VAE 感受野邻域）、`M_pixel` 保持精确窄羽化贴回后（[p0_validation.py](../../benchmarks/p0_validation.py)）：

| 损伤尺度 | 方法 | Interior PSNR (dB) | 边界跳变 (`boundary_jump`) |
|---|---|---:|---:|
| `small_crack` (577 px) | `Telea` / `phase_b_bilinear` / `phase_b_dilated` | **11.775** / 5.343 / 9.242 | **2.961** / 129.020 / 20.757 |
| `medium_blotch` (2,601 px) | `Telea` / `phase_b_bilinear` / `phase_b_dilated` | **10.932** / 4.394 / 8.778 | **1.904** / 176.799 / 14.243 |
| `large_patch` (10,201 px) | `Telea` / `phase_b_bilinear` / `phase_b_dilated` | 8.825 / 5.045 / **9.193** | 0.618 / 117.451 / **0.372** |

- 边界跳变在 `large_patch` 上从 `117.451` 降至 **0.372**；在大面积白斑（10,201 px）上，`Telea` 出现明显放射状模糊，而 `phase_b_dilated` 在 PSNR 与边界连续性上均反超 `Telea`（[boundary_and_multiscale_comparison.png](../validation/p0_validation/boundary_and_multiscale_comparison.png)）。

### 4. P1 小样本验证（证明机制可行，但需等数据充足再扩训）

在 `4094` 双卡（GPU 2/3）上基于 [p1_lora.py](../../p1_lora.py) 与 [p1_train.py](../../p1_train.py)（`r=16` AR 专属 GEN LoRA + 零初始化 `MaskAdapter`，8.49M 可训参数，仅在 `FS_12_138_2.jpg` 上训练 160 步）验证，在**独立验证碑刻 `FS_12_159_2.jpg`**（无蓝框输入）上：
- `small_crack`：`9.113 -> 9.375 dB`，`boundary_jump` `46.980 -> 0.931`；
- `medium_blotch`：`7.642 -> 9.873 dB`（`+2.231 dB`），`boundary_jump` `110.164 -> 4.292`；
- `large_patch`：`4.765 -> 10.927 dB`（`+6.162 dB`，反超 Telea `+2.102 dB`），`boundary_jump` `99.406 -> 4.137`（[step_0160_large_patch.png](../validation/p1_lora_run1/eval/step_0160_large_patch.png)）。

---

## 二、当前推荐的 Local Pipeline（免训练生产基线）

在数据尚不足以支撑 P2 微调前，局部修复管线按以下原则运行，确保零回归、零未授权区域改动：

```mermaid
flowchart LR
    Src["原始受损碑帖"] --> HSR["DGL + HSR（始终基于原图与 FusionCharAnnotator）"]
    HSR -->|"收敛后的 text_merge"| Router{"ROI 规划与路由 (auto)"}
    Router -->|"密集页（局部 token 成本 >= 整页）"| FullAR["原版 Full AR (full_blue, 50 steps)"]
    Router -->|"稀疏页（roi_size=768, context=96）"| Cond["AnnotationRenderer 蓝底+黑字 + 原版 Prompt"]
    Cond --> PhaseB["Phase B Flow Inpainting (M_latent = MaxPool + 1-token dilation)"]
    PhaseB --> Align["非 Mask 区域线性色调对齐 (_align_roi_tone)"]
    Align --> Paste["M_pixel 精确窄羽化贴回 (Mask 外零改动)"]
    BG["非文字小裂纹/小斑块 (<1000 px)"] --> Telea["传统 Telea 修补 (fast & clean)"]
```

关键工程约束：
1. **HSR 与 AR 严格解耦**：禁止将局部 AR 的输出重新喂回 HSR。
2. **密度自适应路由**：仅在稀疏破损页启用局部 AR；密集全页走原版 `Full AR`（耗时更短且全局一致）。
3. **非文字小损伤兜底**：小面积背景裂纹/斑块由传统 `Telea` 处理，不强行经过 50 步 Flow。

---

## 三、接入 3D-Lookup（`stele3d`）后的整体修复管线设计

结合 `stele3d/` 的现有能力（`relief_local`、`normal_rgb`、`rubbing`、`validity`、`trace_stroke` 刻痕骨架、`measure_relief` 刻深与连续性、`hypothesis_verify` 候选字与证据门禁），后续管线应遵循 **“空间几何走对齐图与 Mask，语义意图走结构化 3D Caption，分阶段零训练/微调演进”** 的原则：

```mermaid
flowchart TD
    subgraph S1["1. 3D-Lookup 证据采集与结构化打包"]
        M3D["3D Mesh / 多视角渲染<br/>(rubbing, relief_local, normal_rgb, validity)"]
        Geo["几何分析<br/>(measure_relief 刻深/连续性, trace_stroke 骨架)"]
        Hyp["候选字验证 (hypothesis_verify)"]
        M3D --> Pack["ROI 对齐包"]
        Geo --> Pack
        Hyp --> Pack
    end

    subgraph S2["2. 分级修复路由与执行器"]
        Pack -->|"情况 A：当前免训练基线"| ZeroShot["用 3D 高置信字与 trace_stroke 纠偏框/字<br/>→ 走 Phase B Local AR（蓝底+黑字）"]
        Pack -->|"情况 B：纯背景小裂纹/浅凹陷"| Trad["Telea / 传统纹理修补"]
        Pack -->|"情况 C：未来 P1/P2 微调模型"| Learned["空间通道: rubbing + relief_local + trace_stroke + M_latent<br/>文本通道: 3D 结构化 Caption (CFG 2.0~2.5)"]
    end

    subgraph S3["3. 修复后物理一致性门禁"]
        ZeroShot --> Gate["校验 1: M_pixel 外改动像素 == 0<br/>校验 2: 连续刻痕区 (continuity >= 0.55) 笔画不偏移<br/>校验 3: 磨平区字符可读性与书风一致性"]
        Trad --> Gate
        Learned --> Gate
    end
```

### 1. 接口层：3D-Lookup 向生成管线输出的标准化 ROI 包

不把精确坐标、毫米级刻深等数值硬塞进长篇自然语言让生成器自己猜，而是拆成三路清晰信号：
1. **空间对齐视觉条件（同分辨率正射裁剪到 ROI）**：
   - `rubbing`（或原始拓片）作为基础外观输入；
   - `relief_local`（去趋势局部浮雕图，用于揭示极浅风化刻痕）与 `trace_stroke` 骨架先验；
   - `validity`（遮挡/无效区域掩码）。
2. **分层精确 Mask（`M_latent` + `M_pixel`）**：
   - 由 `measure_relief` 连续性指标自动区分：
     - **残存刻痕区（`continuity >= 0.55`）**：窄 Mask 保护已有刻痕骨架，只修补断裂处与周边剥落；
     - **彻底磨平/遮挡区（`continuity < 0.55` 或 `cover_fragment`）**：完整字框或大斑块 Mask，允许生成器重构字形或底纹。
   - 非文字背景破损 Mask 严格与文字保护区求差集，避免误伤完好碑字。
3. **结构化 3D Repair Caption（语义意图与约束）**：
   - **文字修复示例**：
     ```text
     任务：文字修复
     目标文字：<来自 hypothesis_verify 的高置信字>
     残存证据：<来自 trace_stroke / measure_relief 的真实残笔方位与连续性摘要>
     风格：参考同碑邻近完好字书风与墨色
     约束：保留可见残存刻痕，不改动 Mask 外文字与底纹
     ```
   - **背景/石花修复示例**：
     ```text
     任务：底纹修复
     损伤类型：<浅凹陷 / 剥落白斑 / 裂纹>
     参考：邻近完好石面颗粒与明暗
     约束：不生成文字笔画，保持已有刻字边界清晰
     ```

### 2. 分阶段落地策略（避免空转训练）

1. **当前阶段（免训练立即可用）**：
   - 利用 3D-Lookup 的 `hypothesis_verify` 和 `trace_stroke` 纠偏 UniHIR DGL/HSR 容易错检/漏检的字框与目标字，把更准确的 `text_merge` 喂给 **Phase B Local AR**（保留蓝底黑字触发器）。这样**无需任何模型训练**就能把 3D 识字与定位精度转化为最终图像修复质量提升。
2. **未来训练重启准入条件（P1 → P2）**：
   - 收集覆盖**多块不同碑刻/书风**的配对数据（按碑刻来源严格划分 train/val，建议至少数千级别局部 ROI，且真实 3D Caption 仅来自 `stele3d` 真实几何测量，不编造虚假三维数值）；
   - 先训好 **P1（`GEN` LoRA + `MaskAdapter`）** 的无蓝框局部修补与接缝控制，再开启 **P2（结构化 Caption + 15% Dropout + 必要时 `und` `k/v_proj` LoRA）** 对齐 3D-Lookup 描述与生成控制。

---

## 四、仓库现状说明

- 已停止 4094 上的 P2 后台训练进程，GPU 2/3 已释放（当前显存占用 15 MiB）。
- 已保留的实验代码与基础设施：
  - 推理基线：[local_ar.py](../../local_ar.py)、[utils.py](../../utils.py)、[modeling/bagel/bagel.py](../../modeling/bagel/bagel.py)
  - 评测工具：[benchmarks/run_ar_experiment.py](../../benchmarks/run_ar_experiment.py)、[benchmarks/p0_validation.py](../../benchmarks/p0_validation.py)
  - P1/P2 训练脚手架（待数据充足后复用）：[p1_lora.py](../../p1_lora.py)、[p1_train.py](../../p1_train.py)、[p2_train.py](../../p2_train.py)
