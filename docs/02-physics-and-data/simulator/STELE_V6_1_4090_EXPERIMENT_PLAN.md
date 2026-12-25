# 碑刻双向仿真与逆向几何｜V6.1 单卡实验计划

**实验目标**：在只有真实拓片、没有真实配准 RGB-D 的条件下，训练可控的正向损伤—拓印仿真器和逆向残损几何估计器。验证非配对真实观测是否能改善仿真外观与逆模型的跨域表现，并保持合成几何锚点、参数可控性和多解表达能力。

**资源**：1 × RTX 4090 24 GiB；双路 AMD EPYC 7542（64 物理核 / 128 逻辑线程，双 NUMA，256 MiB L3）；251 GiB 主存，报告时约 178 GiB 可用；无 Swap；Docker 容器。资源以实际 cgroup、CPU affinity、NUMA 及 GPU 查询结果为准。

**预算**：建议首轮 36 小时单卡实验（从核心接口与最小流水线可运行开始计时，前期开发量另计），前 3 小时先测吞吐；以时间上限、实际有效样本数及阶段验收决定推进，不承诺未测算速率。CPU 几何生成与 GPU 训练并行，GPU 实验臂串行。若有额外时间，优先复测胜出臂，不盲目扩大模型。

**依据**：V6《碑刻双向模型：从仿真到逆向几何》原方案（因果模型、Training I–III、P0–P4、A0–A7），以及本轮针对渲染器、混合分布、黑盒校准与 EPYC 工程的审阅意见。本计划重排阶段编号以便单卡执行，并明确哪些意见需验证而非直接假定成立。所有参数、门槛和时间均为计划起点，不是实测结果。

---

## 0. 总决策：直接锁定的主线

```text
CPU: 真实字形/TTF bank -> 完好几何 X0 -> 参数化材料损伤 G -> Hd
                                      |                         |
                                      |       RAM 几何缓存       v
GPU:                    固定/校准后的可微 R + 独立纸墨参数 -> Is
                                      |                         |
                                      |                合成配对监督 E
真实拓片 Ir -> 严重度/风格分层 -> 判别器 D -> 参数分布更新 -> G/R
       |                                                       |
       +-----------------> E -> H 候选 + nuisance -> 冻结 R -> Ir_hat
```

- **G 留在 CPU**。使用多进程、OpenCV/NumPy 和大 RAM；先测吞吐，再决定是否迁移个别热点。禁止为追求 GPU 化重写整个 V3。
- **R 放在 GPU**。采用可微、各向同性的非平坦软闭运算作为主力候选，补充黑电平、有限维空间墨量/失墨和共享采集退化。
- **E 先确定性、再多候选**。5 层 Res U-Net，输出当前残损高度；B0 是几何锚点，B1 才引入 K=4 假设。B2 暂不排主线。
- **对抗校准只学习可见形态与纸墨分布**。完好域先校准，损伤域后校准。真实拓片不能单独决定材料深度、石材颜色、历史完好字形。
- **真实适配默认冻结 R**。始终混入有高度真值的合成样本；不使用无约束 CycleGAN；真实回渲染不经过 G（当前表面已经受损）。
- **评价以视觉和物理干预为主**，合成真值误差用于检测几何退化，判别器分数仅用于训练诊断。无真实扫描时，不输出真实深度精度结论。

## 1. 首先冻结数据与接口

### 1.1 四种数据池

| 池 | 来源 | 用途 |
|---|---|---|
| `clean_synthetic` | TTF、历史字形模板、程序化石面 | 保证内容多样性与已知几何 |
| `clean_real_anchor` | 真实拓片的完好字、无字背景 | 真实字形代理、完好域纸墨校准、字体捷径审计 |
| `real_damaged` | 真实部分残损、重损、不可辨拓片 | 非配对判别与真实回渲染 |
| `fixed_eval` | 独立种子、字形、损伤算子与碑刻来源 | 冻结评估，不参加采样器更新 |

真实清晰字通过人工抽检 + CV/OCR 提取字形掩码；掩码是二维字口代理，不是刻槽深度真值。剔除残损疑似字、印章、严重接缝和掩码不可信区域。程序化地给真实掩码分配 V/U/平底槽深，仍属合成几何。不要把原图纹理直接拷贝到高度场。

真实数据按碑刻/拓印来源分组切分，所有裁剪、近重复版本及从该页抠出的字形都继承 split。若数据不足以按碑留出，先按独立页做开发验证，报告不能称跨碑泛化。真实验证与最终测试分开，禁止挑选最像的测试图做训练模板。

建议启动规模（根据真实数据量调整）：真实完好锚点 1k–5k 个、真实残损 3k–20k 个、人工核对可见程度及明显纸面异常 300–500 个。冻结严重度标签集：`intact / partial / severe / illegible / unknown`。字形分层不要求知道具体字；真实严重度只有可辨识/遮蔽信息，不含材料损失深度。

合成以 256×256 ROI 为主，128×128 用于快速 smoke；场景生成在 320–512 像素父区域（或多字页块），保证周围参考面和随机裁剪。几何/观测同坐标、同一 crop transform；训练默认给 E 同一目标 ROI 及低分辨率邻域，可关闭上下文做对照。至少一部分裁剪无完整中心字、含相邻字或纯背景。

### 1.2 坐标、单位与标签

- 高度 H 是沿石面外法线的相对高度，越低越凹；d_ref 是全数据统一的仿真刻深单位，w 是典型字宽。真实无尺度时采用固定规范单位，绝不逐图 min-max 冒充真实尺度。
- 合成 H0/Hd 同基准面、同坐标；可使用同一个预定义零点或固定的低频参考面规范。E 不接收合成独有的基底、原始 glyph 或 d_ref 真值作为捷径。单独报告固定规范尺度与允许尺度/平面对齐的误差；后者只能诊断形貌，不能替代前者。
- 物理运算/有限差分/最终保存的审计高度用 FP32，RAM 常驻高度允许 FP16（量化误差必须小于验收阈值）。计算法线时用高度差和像素间距的统一比例。无真实深度单位时法线亦为规范几何下的法线。
- RGB 暂指统一材质、标准掠射光或从材质先验采样的可视化；真实石材反照率没有监督。不得输出伪造的真实 RGB-D GT。

```python
# 逻辑接口；不要求将所有字段同时送 GPU
Scene = {"scene_id", "source_group", "split", "glyph_id", "seed_base",
         "crop_transform", "pixel_spacing", "height_gauge", "H0", "Hd",
         "material_loss", "valid", "theta_g", "operator_id", "version"}
View = {"scene_id", "view_id", "theta_r", "theta_capture", "seed_rub",
        "I", "contact", "visibility", "obs_mask", "severity_2d"}
Prediction = {"H_candidates", "weights", "scales", "nuisance", "visibility",
              "standard_raking", "gauge", "provenance"}
```

`H0` 只用于构造和审计；正常 E 输入没有完好图、目标字符或损伤 mask GT。真实数据缺失的 H、深度损伤标签保持 null；预测单独存。完整损失、失墨、几何可见性是不同概念。

### 1.3 随机流与可复现

以 `(global_seed, scene_id, stage_version)` 为主键，固定编码为整数（不要 Python hash），用 `SeedSequence.spawn` 分派 `base / geometry / crop / rub / capture` 独立随机流。每个兄弟 view 用 `view_id` 单独派生观测流。训练、验证、最终测试使用不同 seed namespace；训练采样器版本和序号写入 checkpoint。比较参数时使用共同随机数（CRN），评估再换新随机种子。

CPU 跨 worker 数应可复现（固定库、算法、线程数与平台），GPU 浮点实现不承诺跨设备比特一致；以 FP32 误差容限和版本化 golden fixture 为准。禁止数据生成依赖 worker 到达顺序。

---

## 2. G：保留 V3，增加两个必要自由度

### 2.1 最小物理框架

完好表面：

\[
H_0(x)=B(x)-D(C,x),\qquad D\ge0.
\]

- C：固定的雕刻字形；距离场控制槽宽与截面，允许初始不同刻工风格，但破损后不弹性形变。
- B：低频基底 + 多尺度随机粗糙度 + 可选方向性浅微槽 + 点蚀底纹。微槽的方向、波长、幅度均随机，不能让它成为识别合成图的固定条纹。

材料损失：

\[
S(x)=\max(0,W(x)[d\,f(x)+a\,r(x)]),
\]
\[
H_1=\min(H_0,B-S),\quad H_d=H_1-T-S_{edge}-S_{crack},\quad T,S_{edge},S_{crack}\ge0.
\]

`S` 是相对基底的截断深度，`T` 是现有表面退缩，后两项是局部非负移除。实际总移除量 `H0-Hd`；不把 S 自身当成已经被移除的材料量。所有算子逐点 `Hd <= H0`，不允许通过减掉低频后再把高度差当成物理破坏量。沉积物若后续实现，另设支路和标签。均匀 T 不能代替刻槽钝化。

### 2.2 字口崩残与基底纹理

- 用原始字口附近的距离场、原始高度梯度（去除基底梯度）得到边缘带 E_edge。`S_edge = a_edge * E_edge * positive_random_field * local_activity`；字口内外均可移除，随机幅度 0–0.6 d_ref，宽度 0.005–0.05 w（栅格不足时超采样）。该项表示棱角损失，不做笔画平移、弹性变形或把字体膨胀直接当高度真值。
- 对照关闭该项、轻微、明显崩口三档。检查正常未损字槽不被批量扩大、不会制造独立重复笔画。
- B 的方向性微槽与点蚀在完整表面阶段生成，损坏后沿材料截断更新，独立于纸墨纹理。与各向同性基线做视觉对照。

### 2.3 参数空间与可训练切分

所有范围是初始搜索支持域，不是岩石物性标定。优先用 V3 实测配方映射到新接口；尺度以 w/d_ref 及采集分辨率表示。

| 组 | 参数与初始支持域 | 首轮策略 |
|---|---|---|
| 页级空间 | 主区域数 1–6，中心可落在裁剪外，半径 0.15–2w；长宽比 1–4，方向随机 | Cg 校准位置偏移/范围/聚集 |
| 斑块形状 | V3 spectral/fBm/复合场；粗尺度 0.2–1w、细尺度 0.005–0.15w，破碎度 0–1；真实掩码库候选 | Cg 校准粒度与形态；不硬编码矿物微元 |
| 字口/裂隙 | 开关、出现概率、线宽 0.005–0.12w，边缘带宽度；损伤相关随机场 | 先宽先验，外观可信时只学习发生率或宽度 |
| 物理深度 | 截断 0–2.5 d_ref；断面起伏 0–0.8 d_ref；崩口深度、退缩量、原始槽截面 | `theta_prior_locked`；保留浅/深/纯观测分支 |
| 纸墨外观 | 全局墨量、局部失墨包络/粒度/强度，黑白电平、PSF 等 | Cr 校准，与 Cg 分步更新 |
| 裁切 | 字宽/框外偏移 ±0.5w、页块位置、数字采样 | 先匹配真实字号和版式；不让 D 自由改变 crop 筛选 |

**校准向量必须小**：Cr 每次更新 4–6 个可见超参，Cg 每次更新 5–6 个可见超参；合计约 8–12 个自由超参，但不在同一轮联合拟合 20+ 维。真实深度不可辨识项固定分布、固定相关结构、固定对比权重。重加权只作用于可校准块，不按样本评分直接挑选深度粒子；每个可校准粒子对锁定深度档做共同随机数平均。若按可见严重度条件采样，记录由条件筛选引起的深度边缘分布变化，必要时分层配额恢复原先验。报告 `prior_locked` 的总体与分条件统计，避免隐式深度校准。

---

## 3. R：可微拓印渲染器与 P0 审计

### 3.1 核心：各向同性软抛物面闭运算

硬方形 max/min-pool 对单侧台阶边缘可能无架空过渡，且梯度集中在极少数像素。主力候选 Rsoft 使用径向抛物面结构元（软 rolling-ball 代理），不是完整的湿纸力学。是否优于 V3 由 P0 图像和梯度测试确定。

定义半径支持域 r、曲率尺度 κ、平滑温度 ε > 0，均与 H 的规范单位相容。`b(u) = -||u||²/(2κ)`，u 采用统一像素或规范长度坐标。对有限窗口：

\[
\mathcal D_\epsilon H(x)=\epsilon\left[\log\sum_{u}\exp((H(x-u)+b(u))/\epsilon)-\log\sum_u\exp(b(u)/\epsilon)\right],
\]
\[
\mathcal E_\epsilon H=-\mathcal D_\epsilon(-H),\qquad P_k[H]=\mathcal E_{\epsilon,k}(\mathcal D_{\epsilon,k}H).
\]

这是对称结构元的软膨胀—软腐蚀；归一化使常值平面保持常值。硬非平坦闭运算有相应形态学性质，有限温度软版本不保证严格广延性/幂等性，故不要把这些性质写成无条件成立。使用 `g_k=clamp(P_k[H]-H, min=0)`，并比较平滑的正部近似（避免给完全平面制造偏置）。`g=sum softmax(a)_k*g_k`。

首轮尺度 r/w 取 {0.04, 0.12, 0.32}，V6 的 {0.02,0.08,0.2,0.5} 作为扩展；κ 用边缘处抛物线落差 `r²/(2κ)` 表示，采样 {0.25,0.75,1.5} d_ref；ε/d_ref 起测 0.03/0.08/0.15。κ/r 与 τ/T 深度耦合，锁定物理先验，不从二维对抗分数反推毫米曲率。最终只保留 2–3 个视觉有效尺度。

GPU 实现要点：

- 不允许在 256²×B×大半径上 materialize `unfold(K×K)`。B=32、31² 核仅一个 FP32 展开张量已约 7.5 GiB（未计梯度）。
- 抛物面在方形截断支持上可分离：按 x、y 依次做 1D 加权 logsumexp；严格圆盘截断则不可完全分离，保留小核圆盘 FP64/FP32 参考实现验证旋转误差。方形支持的径向权重仍有有限截断边界误差，扩大有效支持或使用圆盘分块控制。不要声称有限离散网格完美各向同性。
- 用 `torch.logsumexp` / 稳定 max-shift，FP32 计算 gap、exp、log；1D 滑窗也分块或 checkpoint。对有界高度可另测 separable weighted exp convolution 的稳定实现，但必须验证大动态范围下无溢出/下溢。先 PyTorch eager，优化前做 profile；编译只在通过测试后启用。
- 大半径在低分辨率计算参考面再上采样是候选提效（不是严格等价）；薄笔画/裂隙可能损失，必须与全分辨率参考对照。训练初期只计算需要的尺度；正向造数据 `no_grad`，真实回渲染才需 R 梯度。
- 边界用父场景真实 halo；无法提供时 reflect/replicate 作为近似并 mask 掉边缘。闭运算两次局部传播，halo 至少 `2*r_max + blur_radius`；不足时扩大父场或缩小有效区，不让 crop 边缘成为伪损伤。

### 3.2 接触、黑电平和独立纸墨

\[
p(x)=\sigma((\tau-g(x))/T),\quad T>0;
\]
\[
M=K_\ell*[m(x)\,p(x)\,(1-F(x))],\quad K_\ell\ge0,\sum K_\ell=1;
\]
\[
I_{raw}=I_{min}+(P_{paper}(x)-I_{min})\exp(-M)+\delta_{stain}(x),
\quad I=C_\nu(I_{raw}).
\]

`I_min` 为黑电平；`P_paper > I_min`，灰度 [0,1]，采集 C 做 PSF、面积降采样、受限 gamma 与裁剪；无附加随机高频泄漏通道。τ/T 初始沿用 V6 的 0.03–0.5 / 0.02–0.3 d_ref；m 0.4–4；失墨强度 0–0.98；I_min 0.015–0.20、P_paper 0.75–1；gamma 0.7–1.5；PSF 0–2 像素（输出尺度）。这些是搜索范围，按实际真实完好锚点调整，并维持 τ/T 的独立深度先验。

**nuisance 接口统一**：E 的全局 nuisance 头输出 8–12 个有界全局参数，再输出 4×4 粗网格的有效局部墨量/失墨 16 个系数，另可输出 4×4 低频纸色或污渍 16 个系数，总自由度约 40–44。主线使用双线性粗网格（零均值控制局部调制）；4×4 DCT 是对照，6×6 仅在验证真实局部残差明显时替换单个场，总预算不超过约 64。每个通道 clamp/sigmoid 至支持域，惩罚幅值与高阶变化。

m(x) 与 F(x) 的乘积不可独立辨识：合成时允许二者独立变化；真实逆向默认只估计全局 m0 + 低频有效失墨 U（或直接有效墨量场），不要同时开放两张任意高自由度空间图。真实明显高频污渍/纸折痕使用固定观测异常 mask 或鲁棒低权重处理，不可由 E 任意输出 mask 来关掉损失。合成生成仍可有复杂独立高频纸纹/斑点，真实回渲染不要求精确还原它们；固定噪声种子组或期望渲染，禁止为每张真实图优化高频随机场。

### 3.3 渲染器对照与硬门槛

| ID | 设计 | 目的 |
|---|---|---|
| R0 | V3 CPU/旧硬形态学，原始可复现配方 | 已有视觉基线 |
| R1h | 原尺度硬方形 closing + 新墨色公式 | 分离黑电平改进和参考面改进 |
| R1s | 软抛物面 closing + 新墨色公式 | 主候选；真实适配可反传 |
| R1d | 小核严格圆盘/非平坦参考实现 | 数值与形状对照，不进入全量训练 |
| R2 | 双尺度纸/拓包或迭代墨扩散 | 仅 R1s 仍缺少关键外观时启动 |

P0 单测（CPU FP32 / GPU FP32）：

1. 平面、斜平面、高度整体平移、窄 V/U 槽、宽平底坑、单侧台阶、斜向槽、随机崩口、孤立尖点共至少 10 组。验证平面接触、坑中央可重新着墨、台阶附近合理架空、转角无方块伪影；允许台阶在某些压力参数下接触，不强行把白边写成所有情况下的真值。
2. 固定高度/参考面，只增大局部 gap 时接触概率单调不增；固定接触，增加有效墨量时灰度不增（无污渍/采集扰动时）。黑电平/白纸值和输出范围正确。
3. 同一几何整体旋转 90° 应在边界容限内一致；30°/45° 比较插值影响下的 gap、着墨、边缘纹理。用旋转对照而不是只看四方向。
4. Autograd 对高度的方向导数 vs FP32/FP64 中心差分（避开 clamp 不可微点，扰动步长扫 1e-2/1e-3/1e-4 d_ref）。有限、非零、合理空间分布；相对误差目标 < 5% 或绝对小量容限。对照硬 max/min 梯度覆盖；不能以梯度覆盖率最大为唯一目标。
5. 真实回渲染时小幅高度噪声/FP16 量化不能被放大成明显不同的图像。检查 `mean/quantile |dI/dH|`，尖刺、饱和、梯度范数；如果 τ、ε 太小使梯度全灭，先修 R 而非增大学习率。
6. GPU microbenchmark：batch 4/8/16/32，256 分辨率，分别测 forward no_grad、forward+backward（含 E）、峰值 allocated/reserved；保留可行 batch。R 反传慢时先减尺度/窗口/使用 chunk/checkpoint，不降低 G 的物理约束。

通过：所有确定性不变量满足；FP32 参考误差和梯度稳定；视觉对照至少不劣于 R0，特别是宽坑边缘与内部残岛；R1s 若视觉或吞吐不达标，保留 R1h/R0 作为基线并调参数，不在未知错误上训练。真实回渲染不得使用不可微 R0。

---

## 4. E：5 层逆向网络与概率训练

### 4.1 主干与输出

`I[1,256,256] + valid/context` → Res U-Net，通道 32/64/128/256/512，4 次下采样至 16×16，GroupNorm + SiLU；瓶颈 2 层轻量全局 Self-Attention（SDPA，4–8 heads）或大核卷积对照；共享 decoder、skip。实际参数数及显存由实现测量，不预设 15–20M 必然正确。输出用受限高度范围和统一 gauge，不让网络直接复制反相灰度充当深度。

- B0：1 个 H 及 per-pixel Laplace scale；确定性几何输出可直接与灰度/传统近似对照。
- B1：共享 decoder + K=4 高度候选及 scale；全局 logits 经 softmax 得 π；共享低频基础结构 + 候选相关空间残差（可由分支小卷积生成）；避免 K 个完整 U-Net。
- nuisance：共享全局头 + 粗空间头，严格按 §3.2。预测深度可见性/置信度来自合成反事实及几何证据，不把损伤程度分类当深度标签。
- B2：只有 B1 在多个独立损伤区域的组合测试中覆盖不足时才试。首选带 16×16 空间 latent 的 cVAE 或 20–30M 条件 Flow Matching 二选一（先 cVAE，若过度平滑再 Flow）；训练和采样成本实测。第一轮不为 B2 牺牲 B0/B1 全链路。

### 4.2 合成配对损失（修复高维指数坍塌）

对有效 mask V，每个候选计算每像素平均的 Laplace 分数：

\[
a_k=\frac{\sum_x V(x)(|H_d-\mu_k|/s_k+\log(2s_k))}{\sum_x V(x)+\epsilon_0},
\qquad s_k\in[s_{min},s_{max}].
\]

`H, s` 用 d_ref 单位；s_min=0.02、s_max=0.8 起测，避免 scale→0 或无界扩大。全无有效像素跳过。用 FP32 `log_softmax` 与 `logsumexp`：

\[
L_{mix}=-\tau_{mix}\log\sum_k \pi_k\exp(-a_k/\tau_{mix}).
\]

这是温度化、按像素归一的 mixture score，**不等同于整幅独立 Laplace 的严格联合 NLL**。初始 τ_mix 0.1/0.25/0.5 小扫，监控后验责任 `softmax(logπ-a/τ_mix)`。真实回渲染 mixture 同样按样本有效像素归一，另有 T_obs。用数值稳定计算，不直接 `exp(-sum_pixels)`。

头部防死亡：前 20–30% B1 更新采用 RWTA 混合暖启，最小 a_k 候选权重 0.9，其余平分 0.1（winner 和责任权重 stop-grad）；之后将非最优总权重退火至 0.02 或 0。训练 π 时用 detached soft responsibility/带温度的 assignment，避免只回传最优头。batch EMA 占用率熵/负熵约束针对全局头使用而非强制每张图都均匀；仅在包含歧义样本的均衡批上施加轻量正则。监测头部利用率、候选之间结构差异与 top-K oracle，而非单纯追求多样性。若已知同一真实几何可唯一识别，不强制模型制造不同深度。

\[
L_{pair}=L_{mix/RWTA}+0.3L_{grad}+0.1L_{normal}+0.1L_{nuis}+0.02L_{balance}+0.05L_{brother}.
\]

系数均为起始值。梯度/法线损失按有效相邻像素，基于 winner 或 detached 软责任，避免将所有候选拉向同一目标；B0 用单头分数。每项归一并记录相对梯度范数；必要时按量级修正。nuisance 合成监督限于可辨识的有效墨量/低频场等，τ、深度尺度等只施加范围或先验约束。

### 4.3 兄弟样本与多解数据

- 每批约 20–30% scene 生成 2 个不同 view；共享 Hd，独立纸墨/采集种子。GPU 可复用同一高度参考面（仅当参考面参数相同；若 κ/r 改变则重算），不用 CPU 再造几何。证据充分处约束预测一致；不可辨处要求概率覆盖真实共享 Hd 而不是两个确定性结果相同。
- 构造独立的 ambiguity suite：同一字形、位置、外观大致相同的“浅损失+失墨 / 深剥落+适量失墨”，以及多处独立失墨（2^n 组合）。只对在实际分辨率下证据确实相近的样本做多目标软覆盖，不能因两张图略像就把不相同真值硬配为一张图的标签。
- 比较 B0 的不确定性、B1 的 top-1、top-K、mix-weighted error 与区间覆盖；输出多个可解释的深度候选，不把逐像素均值当作真实表面。概率覆盖的校准仅对合成及独立算子测试成立。

---

## 5. 非配对校准：先去掉字体捷径，再学损伤

### 5.1 P2a 完好锚点体检与纸墨校准

冻结 G（无损）。用真实完好拓片/纯背景与程序完好渲染训练小 D，输入统一位深、分辨率、灰度极性、字号分布、crop、JPEG/扫描增强。分别测试以下真假分类器：全图、32–64px patch、仅边缘、仅背景。按页/碑分组评估 held-out AUC，记录最容易区分真假的区域（saliency/遮挡诊断 + 盲评）。

若完好 AUC > 0.85（工程报警线），或视觉上 D 明显抓字口/扫描编码，禁止直接开始 Cg。先使用 Cr 校准 I_min、墨量、PSF、纸色、局部墨色不均等；用 `clean_real_anchor` 掩码代理替换相当比例的 TTF，且在真/伪数据中匹配字体风格、字宽、背景。真实背景块可以用于独立纸纹统计而非复制带字的原图。

D AUC 接近 0.5 不自动表示匹配成功（也可能欠拟合）；需要留出真实完好图盲评、独立 critic 及已知错误退化的识别能力。若真实掩码不可获得或桥接仍明显失败，先推进合成 B0/B1 与 R，不宣称对抗几何校准成功。

### 5.2 P2b 参数分布、严重度与判别器

- 严重度网络独立训练：小 CNN（约 0.5–2M）由合成反事实可见性预训练 + 300–500 真实人工标注校准；训练好后冻结。用完好/部分/重损/不可辨粗分层，低置信样本进入 unknown 或软标签。禁止让真实性判别器共享严重度头并自由改变定义。
- D：多尺度 PatchGAN（32/64 局部）+ 全局低分辨率分支，GN 或 spectral norm，小模型；输入真实/合成相同 augment，几何增强对掩码同步。D 不看 source ID、生成参数或数据压缩路径；保持 1:1 条件采样。D 用 logistic loss + 小权重 R1（每 16 step lazy，记录等效权重）或 spectral norm 稳定。独立 D_val 用于验证，不被参数更新反复优化。
- 初始参数分布 pψ 为每块 **2–3 分量对角 logistic-normal**（连续有界量）+ 小 categorical（算子），条件仅按 severity 的共享偏移或至多两个粗风格，避免 severity×字体×碑种全组合分箱。用均值/方差与轻量相关结构开始，不上大参数 MLP。
- P2a 只更新 Cr；P2b 固定 Cr 的主纸墨/采集分布，更新 Cg 空间形态（范围、粒度、碎裂、位置/聚集等），另设少量独立失墨概率的小块校准。对合成真实锚点混合、D 只看局部损伤区域等做对照。真实损伤 masks 可作为形态库/真实形状先验，但不作为真实几何标签。

### 5.3 保守密度比重加权（第一轮主线）

每个外循环：采样 256–512 个可校准粒子，每粒子在 8–12 个固定共同场景（字形、背景、锁定深度档均衡）评估，共约 2k–6k 张/轮；必要时扩大到 1024 粒子，而非增加过多条件箱。分箱样本太少则共享参数或合并条件。CPU 复用 RAM 几何池；Cr 变动无需重造 Hd。训练 D、冻结，使用新的合成评分样本（与 D 训练 seed 不同），每粒子聚合截尾均值 logit（Patch 分数是启发式，不把它严格等同整图密度比）。

```python
# each calibration block only; prior-locked variables are integrated out
scores = robust_mean(logits_over_common_scenes, axis=1)
z = (scores - median(scores)) / max(robust_scale(scores), 1e-3)
w = exp(clip(beta * z, -log(3), log(3)))
w /= w.sum()
ess = 1 / (w**2).sum()
# beta initially 0.25, optionally 0.5/1.0 only if ESS & validation stable
# weighted diagonal mixture fit; moment floor and support constraints
p_fit = weighted_fit(theta_calibratable, w, components=2_or_3)
p_next = mix(0.5*p_current + 0.5*p_fit, p_wide_prior, prior_mass=0.30)
```

实现中 mixture 权重更新、尺度 floor、prior mixture 需显式归一；混合后若分量数膨胀，保留独立宽先验分支与固定 2–3 可学习分量，重新拟合而非无限增殖。`ESS/N >= 0.4` 初始门槛，单分量最小采样权重建议 0.05，方差不能小于初始尺度的 0.2（按参数空间定义）；限制每轮均值/标准差变化（例如均值 ≤0.25 初始标准差），必要时 KL 或 moment trust-region。若 ESS 不足减小 β、扩大共同场景或回滚。D 训练过强/饱和时降低训练量、增强/使用更稳定得分，不能通过挑最模糊的图通过。

每轮对留出种子出盲评网格：固定字形和深度，只扫一个形态或观测参数；比较真实参照、V3、更新前、更新后；检查是否只增加模糊、全白面积或吞没字形。保存 sampler 版本、实际锁定深度分布、评分及回滚。目标 3–5 轮有效更新，不以迭代数强制通过。

对照：S0 手工宽先验；S1 只做统计/视觉选配方；S2 上述重加权；S3 AVO score-function + baseline（只在 S2 稳定但无明显收益时投入）。主线不训练高维生成网络、不搞不可验证的端到端 G 梯度。对 R 的单调接触曲线/共享 ρ 的学习作为后置单独对照：冻结 E 和 D，限制低维单调响应，在真实外观校准中优化，之后重新锁定，绝不从真实回渲染直接同时更新 E/R。

---

## 6. 真实拓片回渲染：防止纸纹被刻进高度

### 6.1 损失与训练顺序

P3 先冻结 R、G、D、sampler，对真实 I 只更新 E（包括有界 nuisance 头）。对 E 的候选 H_hat 使用同一 R，输入只能是 H_hat、低维参数、独立固定随机流。若需 crop/坐标微调，仅全局受限刚性/仿射，不能使用密集 warp。

\[
L_{obs}=\sum_{s\in\{1,2,4,8\}}\alpha_s\,\operatorname{RobustMean}_{V_s}(B_s(I)-B_s(\hat I))
 +\lambda_h L_{grad,robust}.
\]

B_s 为抗混叠降采样/低通；初始权重 0.1/0.2/0.35/0.35，`lambda_h=0.02`（从 0 开始对照）。RobustMean 使用 Charbonnier/Huber 或截断鲁棒残差；异常 mask 与降权必须由固定规则或人工标注提供、对预测 `detach`，并记录有效覆盖率，不能 E 自己把所有困难像素遮掉。高频误差仅用于明显非异常区域，使用有界梯度/影响函数，禁止强制匹配纸褶、印章、虫蛀、扫描噪点。人工异常子集单独留出。

对每个候选：

\[
\ell_k=L_{obs,k}+\lambda_\eta L_{nuis,prior}+\lambda_H L_{geom,prior},
\qquad L_{real}=-T_{obs}\log\sum_k\pi_k\exp(-\ell_k/T_{obs}).
\]

Lobs 先按有效像素和尺度归一，初试 T_obs=0.05/0.1/0.2；geom prior 仅限制规范高度、异常尖刺与合理表面变化，不要求历史完好字或惩罚真实深裂缝。nuis prior 限制粗网格带宽、参数支持与幅值，参考 Cr 冻结后的分布。B1 的真实损失保持 soft 责任，监控是否所有样本固定选同一头；不强迫真图产生唯一标签。

启动 `L = L_pair + lambda_real*L_real`，真实:合成从 1:3 开始，`lambda_real` 0.05 → 0.1 → 0.2（最多先到 0.3）；只有合成 in-domain 与 cross-operator 锚点保持才增加到 1:1。可先冻结几何主干、仅训练 nuisance 500–1000 步（检测低频解释能力）；之后交替 nuisance 与几何更新或以 nuisance detach 的几何步对照，避免彼此替代。主线不让真图高频残差强行驱动深度。

### 6.2 重拓印干预：后置、停止梯度

```python
with torch.no_grad():
    H_teacher = E_ema(I_real).candidate.detach()
    I_prime = R_frozen(H_teacher, theta_r_new, seed_new)
    visible_both = evidence_mask_fixed(H_teacher, I_real, I_prime).detach()
H_student = E(I_prime)
loss_intervene = consistency_or_coverage(H_student, H_teacher, visible_both)
```

第一次预测、R 中的 teacher、权重与 mask 全 detach；只训练第二次 E，优先 EMA teacher 与 B1 分布覆盖，不对完全无证据处强制确定性一致。P3 后半、真实适配稳定才引入，权重 0.02 起测，最高 0.1。与无干预对照；不能以自洽图替代真实几何验证。

### 6.3 必跑泄漏/作弊测试

| 对照 | 判断 |
|---|---|
| 直接反相灰度作 H | 排除 E 只做灰度到深度的捷径 |
| 合成纯失墨，Hd 不变 | 白斑不能被一律判成凹坑；不确定性应上升 |
| 合成真材料损失，观测固定 | E 对残存刻痕敏感，深浅不被抹平 |
| 纸折痕/藏书印/污渍人工或合成子集 | 不制造对应尖锐石裂缝 |
| nuisance 交换、置零、扫值 | 固定 H 的拓片变化合理，改变墨色不改变 H |
| H 加微扰/量化/低通后回渲染 | 排查高频隐写及 R 对尖刺敏感 |
| 深度置平 + 最优低频 nuisance | 若仍轻松复原文字，R/nuisance 容量过大 |
| 未见过的损伤算子/字体、真实跨碑 | 排查只学习单一仿真器外观 |

如果真图回渲染更漂亮，但合成跨算子几何明显下降、纸面异常变成假裂缝或多候选塌缩，直接回滚适配权重。无真实深度不能用真实回渲染误差决定实际几何正确性。

---

## 7. 单卡 + 双路 EPYC：工程实现与 RAM 优先策略

### 7.1 P0 机器体检（必须记录原始输出）

下列命令在目标容器内执行，不假定当前可见 GPU 编号、CPU 编号或 NUMA 节点与宿主机一致。

```bash
mkdir -p runs/preflight
{
  date -Iseconds
  nvidia-smi
  nvidia-smi topo -m
  nvidia-smi --query-gpu=index,uuid,memory.total,memory.free,temperature.gpu,power.draw --format=csv
  lscpu -e=CPU,CORE,SOCKET,NODE,ONLINE
  numactl --hardware || true
  grep -E 'Cpus_allowed_list|Mems_allowed_list' /proc/self/status
  cat /proc/self/cgroup
  for p in cpu.max cpu.stat cpuset.cpus.effective cpuset.mems.effective memory.max memory.current memory.high memory.events; do
    f=/sys/fs/cgroup/$p; if test -r "$f"; then echo "$p"; cat "$f"; fi
  done
  free -h
  grep -E 'MemAvailable|SwapTotal|Shmem|Cached' /proc/meminfo
  df -h /dev/shm . /tmp
  df -i .
  ulimit -a
} 2>&1 | tee runs/preflight/environment.txt
```

cgroup v1 容器补读 cpu.cfs_quota_us/period_us、memory.limit_in_bytes/usage_in_bytes 以及对应挂载位置。实际可用 CPU 取 `sched_getaffinity`、cpuset、quota 与物理核拓扑的交集；quota 不是固定核绑定。内存预算按当前容器 cgroup 剩余和宿主 `MemAvailable` 中较小值算，而非 251 GiB 标称值。

Docker 默认 /dev/shm 可能仅 64 MiB。若能重启容器，建议 `--shm-size=16g` 或 `32g`（按队列实际需求）。`torch.multiprocessing.set_sharing_strategy('file_system')` 改变共享内存句柄机制，**不保证绕过 /dev/shm 容量**。若无法扩大，直接使用下面的普通文件 mmap 几何池 + 小型索引队列；不要把几何张量塞入 multiprocessing queue 或 PyTorch DataLoader 大批量共享内存。

### 7.2 进程和 NUMA 配置

```bash
# 在导入 numpy/scipy/cv2/torch 之前生效
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export BLIS_NUM_THREADS=1
export OMP_DYNAMIC=FALSE
export MKL_DYNAMIC=FALSE
# PYTHONHASHSEED 只辅助进程一致性，scene seed 不使用 Python hash
export PYTHONHASHSEED=0
```

CPU 几何 worker 只导入 NumPy/OpenCV/必要 SciPy，不初始化 CUDA；入口 `cv2.setNumThreads(1)`，若确需 torch CPU 再 `torch.set_num_threads(1)`。用 `threadpoolctl` 检查 BLAS 是否服从约束。使用显式 `spawn` 或 `forkserver`，不要在已初始化 CUDA 的进程中 fork。worker 常驻、少创建大 Python 容器。

依据 `nvidia-smi topo -m` 查 GPU 所在 NUMA 节点。推荐实际拓扑允许时：

| 角色 | 初始分配 | 说明 |
|---|---:|---|
| GPU 主训练/渲染 | 4–8 个靠 GPU 的物理核 | pin staging、batch assemble、CUDA launch；不让后台生成器抢核心 |
| 在线几何 producer | 12–16 个物理核 | 先满足 GPU，通常不必使用全部 CPU |
| 离线/校准生成 | 32–48 个物理核 | GPU 评估时根据供需动态调整；与主线程不重叠 |
| 系统余量 | 至少 8 个物理核（资源允许时） | SSH、文件系统、真实图库解码、其他任务 |

同一物理核的 SMT siblings 不同时分给两个繁忙 worker；先压测 SMT 是否有益。GPU 侧 pinned staging 与训练主线程优先本地 NUMA；每个 CPU producer 绑定所属节点的物理核并在该节点 first-touch 自己的 pool/shard。可用另一节点负责预生成与预读，但避免每个 worker 随机访问双节点大数组。优先单节点的本地内存与吞吐；第二节点仅在确实需要时扩展。先查每节点可用内存再绑定，避免严格 `--membind` 因局部不足 OOM；容器权限不允许绑定时降级 `taskset`/affinity 与 first-touch，不反复失败。

```bash
# 示例：必须用 preflight 实际查到的 GPU UUID、allowed CPU list、NUMA node 替换
CUDA_VISIBLE_DEVICES="$GPU_UUID" \
  numactl --physcpubind="$GPU_LOCAL_CPU_LIST" --preferred="$GPU_NUMA" \
  python -m stele_train.run --config configs/v61_single4090.yaml
```

训练 orchestrator 应为各 producer 分别设置 affinity（或另启本地 NUMA 子服务）。如果主进程绑定的 mask 会被子进程继承，则先为 producer 明确设置允许的不同核组，不能只在最外层固定一个小 CPU 集合再希望 48 个 worker 自动扩展。

### 7.3 用大 RAM 建立可复用几何池，而不是造海量 PNG

数据路径采用三层存储：

1. **不可变 bank**：预渲染 TTF/真实清晰字掩码、必要的字口距离场、字体 ID、布局模板、真实拓片预解码数组与少量真实形态库。按页/字体分组，固定尺寸的 `uint8`/FP16 数组或 LMDB；大型数组 `np.load(mmap_mode='r')`。预热训练 split，OS page cache 自然共享；禁止 worker 每步打开 TTF、解压大图片或复制整个 bank。
2. **可变几何池**：连续的固定形状 slots，保存 Hd（及需要时 H0、mask、scene ID、版本和参数）。生产版优先 NUMA 分片的共享 mmap；普通文件 mmap 在高速本地盘上、热页由 RAM 缓存，`/dev/shm` 足够才考虑共享内存。单写者占 slot、完成后发布 `(slot_id, generation)`，读者持有引用或完成事件，禁止覆写仍在使用的 slot。队列只传 ID/短 metadata，绝不传大 numpy 对象。使用有界 ring 与背压。
3. **GPU staging**：主进程从 slots 拷到少量 page-locked 连续 batch buffer（双/三缓冲），独立 H2D stream + event；每个 buffer 在 GPU 拷贝完成前不复用。GPU 只拿当前 batch 的 Hd、valid、坐标和观测参数；生成合成标签/法线在 GPU 即时计算。多视图共享几何；不把全部 RAM pin 住。CPU 几何池按 epoch/outer round 持续刷新一部分，缓存不是固定训练集。

**建议内存预算（按实测调整）**：定义 `headroom = min(MemAvailable, finite_cgroup_limit - memory.current)`，不限额项忽略。启动时总新增工作集上限 `min(110 GiB, 0.70*headroom)`，同时保证宿主和 cgroup 至少有 `max(24 GiB, 0.20*initial_headroom)` 安全余量；若当前 headroom 明显不足，缩小池或暂停。预算示例（178 GiB 可用且 cgroup 无额外限制）：

| 分项 | 初始 | 扩展目标（仅在需要时） |
|---|---:|---:|
| 字形/距离场 bank + 真实图像页缓存 | 12–20 GiB | 25–35 GiB |
| 在线几何池（含 halo，分节点） | 12–24 GiB | 30–40 GiB |
| P2 校准共同场景/锁定深度粒子缓存 | 6–12 GiB | 15–20 GiB |
| 旧版本 replay + 固定评估集热缓存 | 8–12 GiB | 15–20 GiB |
| CPU worker 临时数组 + 预读 + pinned staging | 4–8 GiB | 8–12 GiB |
| 合计 | 42–76 GiB | 单独调整，不将所有上限同时相加超过 cap |

每个 256² `Hd` FP16 是 128 KiB、uint8 valid 64 KiB；100k 条仅二者约 18.3 GiB。若同时存 H0、两张 mask 和 I，总约 42.7 GiB/100k 条（不计额外字段）；320²/512² 父场、FP32 和多 view 按实际形状重新计算。不能把所有中间层和 full-resolution normal/raking 都缓存。主要 RAM 用于复用几何、真实锚点、校准共同场景和回放，非堆满无用衍生图。FP16 深度缓存经 P0 验证；需精确审计的 golden 和固定 eval 仍保留 FP32。

队列目标：在线预取 4–16 个 GPU batch 起测，稳定后按实际波动扩至 32；容量不足时 producer 阻塞，GPU 空闲时从 replay bank 临时补货并记录。`prefetch_factor=2–4` 仅用于确实使用 DataLoader 且共享内存充足的路径。固定 `persistent_workers=True`；在线新样本比例不少于约 50%，旧宽先验 replay 30–50%，避免重复训练狭窄粒子池。CPU 生产速率、GPU 消耗速率、队列深度/等待时间、数据版本都写入日志。

存储：真图库、固定验证、必要 P2/P4 回放和配方采用 WebDataset tar shard（0.5–2 GiB）或 LMDB/Zarr，普通 mmap bank 另存整块 `.npy`。不用几十万个 png/npz。日常样本按 seed 可再生成，不全量落盘。raw geometry 必须保存 gauge、mask、version；最终交付保存可复现配方、固定图和关键 checkpoint，原始训练缓存可清理。不要在容器 overlay 内制造巨大随机写临时文件；优先实际工作卷。

### 7.4 CPU 热点优化顺序

| 热点 | 优先实现 | 正确性/验证 |
|---|---|---|
| TTF/真实掩码解码 | 预渲染 bank，距离场可一并缓存 | 字形坐标与 crop 对齐 |
| 距离变换 | `cv2.distanceTransform(uint8, DIST_L2, 5)`，必要时 precise | 对精确 EDT 比较细笔画/槽深；近似误差不能改变拓扑 |
| 随机场 | 多尺度低分辨率 FP32 噪声 + `cv2.resize`；频谱 `scipy.fft.rfft2/irfft2`，单线程 | 避免 NumPy FFT 无意升 float64；幅值/尺度分布一致 |
| 断面/包络 | OpenCV 连通域、形态学、批量 numpy ufunc | 无负材料损失、原地复用不覆盖真值 |
| 裂隙 | 低维路径控制点 + 预分配栅格/距离场 | 减少 Python 像素循环；避免不受控锯齿 |
| 排版、裁剪 | 父场景复用、随机 view/crop 索引 | 坐标、halo 一致，无中心偏置 |
| 数组内存 | 预分配 scratch buffer、`out=`、避免大中间对象 | 每个 worker 有独立 scratch；不做隐式广播巨数组 |
| 多进程传输 | mmap/ID queue，批量 8–32 个 scene 任务 | slot 生命周期正确；压测单节点与双节点 |

优先 profile `G()` 与数据装配，未证实为热点的函数不重写。目标单核 10–30 ms/256 ROI（含准备与损伤），不是硬性门槛；有 halo/超采样时可能更慢。若 CPU 供给至少是 GPU 消耗的 1.2–1.5 倍，不继续优化 G。仅当测得 CPU 阻塞超过 10–15% step time 且增 worker 无效，才逐步迁移 fBm/距离场等简单算子到 GPU；同时测 GPU 训练是否被抢占。禁用以牺牲可控性换吞吐的修改。

### 7.5 压测协议与 GPU 策略

压测固定相同 scene IDs，至少 100 次单核、并行每档 500–2000 张。记录 `G_only`, `bank_read`, `assemble`, `queue_wait`, `H2D`, `R_fwd`, `E_fwd_bwd`, `R_bwd`, `step` 的 p50/p95；1/8/16/32/48 worker 曲线，单节点与双节点分别测；CPU 绑定、存储模式、库版本全部记录。用 `psutil`/`smaps_rollup` 的 PSS、cgroup `memory.current`、`memory.events`、宿主 MemAvailable、`df /dev/shm` 看真实内存，而非简单累加 RSS。

建议实现以下 CLI（是本轮开发任务，不假定仓库已有）：

```bash
python -m stele_train.bench --mode geometry --workers 1,8,16,32,48 --scenes 2000 --size 256 --out runs/p0/cpu.json
python -m stele_train.bench --mode renderer --batch 4,8,16,32 --size 256 --out runs/p0/renderer.json
python -m stele_train.bench --mode pipeline --minutes 10 --out runs/p0/pipeline.json
```

通过条件：10 分钟稳定运行，队列饥饿 <10% step time（目标）；无 OOM/SIGBUS、NaN、泄漏或失控 worker；内存不持续增长；1/8/16/32/48 的确定性样本核对通过。无需所有核都线性扩展，选吞吐/功耗/内存最优配置。理想情况下 16 worker×30 ms 可有约 533 scenes/s 的理论上限，实际需考虑 NUMA、halo、传输和 CPU 配额，以压测结果为准。

GPU：BF16 autocast 训练 E/D，FP32 执行 R 的 logsumexp/指数/高度差与 mixture loss；TF32 可用于矩阵乘。开始合成 batch 16，真实回渲染 batch 4–8（K=4 计算开销更大），通过 gradient accumulation 形成有效 batch 16–32。优先避免峰值 reserved 持续超过 21–22 GiB；OOM 时减少微批、候选分块及 reference scales，保持有效 batch/公平更新数。K 个候选按 chunk 计算真实回渲染（保留正确的 logsumexp 梯度或 checkpoint），不得 detach 后再称端到端反传。非必要不启用 compile；若长时稳定且编译开销可摊销再比较。每个 stage 记录纯计算时间和含 I/O、验证、重启的 wall time。

**零 Swap 运行纪律**：后台 watchdog 每 10–30s 采集 cgroup 内存、MemAvailable、queue、GPU 显存/温度/利用率；接近 cap 时停止补充缓存、释放不再引用的 shard/缩小环形池，先保存 checkpoint；出现 `oom_kill` 或 SIGBUS 立刻降级配置并复查。不能依赖 `drop_caches`、root 权限或无边界 `tmpfs`。不占用其他 GPU。

---

## 8. 实验编排：36 小时、单 GPU、CPU 后台并行

阶段目标是尽早跑通完整链路。每个阶段均设硬截止；不能因一个次要候选迟迟不收敛挤掉真图适配。P0 后以 200–500 稳态 steps 的实测每步时间估算预算：`steps=floor(available_seconds*0.85/median_step_seconds)`，0.85 留给验证/checkpoint，另按已测编译/校准时间调整。下表的步数是建议规模与最低比较窗口，不是单卡保证。CPU 在 GPU 训练时预生成下一阶段几何，最多保持一个重 GPU 作业。

| 阶段 | 时间窗口 | GPU 工作 | CPU/RAM 工作 | 主要交付与门槛 |
|---|---|---|---|---|
| P0 环境与物理算子 | 0–4h | R0/R1h/R1s 数值/梯度测试、视觉网格、显存压测 | bank、字形掩码、G 扩展、worker/NUMA 预热 | `p0_audit.md`；单元测试通过；选 renderer；生产吞吐 |
| P1 合成几何锚点 | 4–10h | A0/A1/A3：灰度、旧 R、新 R 的 B0 短训同预算；主线 R+E smoke | 在线宽先验池、固定跨算子集 | B0 稳定且比灰度有收益；R 选择有视觉/几何证据 |
| P2 前向非配对校准 | 10–17h | 完好 D 体检→Cr→Cg；S0/S1/S2，3–5 次可用更新；真实盲评 | 真实完好掩码、共同场景、2k–6k/轮的几何/观测粒子，缓存复用 | 字体捷径不过门就只校准纸墨；深度先验未被隐式压窄 |
| P3 校准后逆向训练 | 17–25h | A4 B0 + 等步旧分布对照；A6 B1 warmup/兄弟样本；若资源不足先完成 B0 | 在线刷新、新旧 30–50% 混合、歧义 suite | B0 比较公平；B1 多头有效，无虚假候选 |
| P4 真图回渲染 | 25–32h | A5 及 B1 真图适配；1:3→可选 1:1；冻结 R；后期可试 detach 干预 | 预解码真实拓片、异常区域和 replay bank | 真实观察拟合改善；合成跨算子 anchor 不掉点；不刻纸纹 |
| P5 收拢与复测 | 32–36h | 同 seed 对照、胜出臂第二 seed/外循环小复测、固定可视化 | 独立测试组、图集、配置与日志打包 | 最终选择一个 B0/B1 前向+逆向版本；保留未通过项及原因 |

### 8.1 每阶段最小工作量与降级策略

**P0**：已有 V3 应先做固定种子复现，不重写全部代码。测试 10+ analytic cases、256–512 个匹配 seed 视觉样本（每 R arm 同样本），再做 2k–5k 随机 smoke。优先比 R1h vs R1s，把黑电平/空间 nuisance 的变化固定一致。至少挑出 48 组不同形态、不同严重度、真实参照并列供人工看图。P0 内不做大规模网络训练。若 R1s 太慢，先降低参考尺度数、优化分离实现或退到可微简单 R1h；未通过梯度测试的 R 不用于 P4。

**P1**：以 B0 作为统一 backbone。短训每臂目标 2k–5k 更新（或实测可承担的相同步数），训练分布/初始化/seed/effective batch/样本暴露量尽量一致；R0 生成可不可微都无妨，E 配对监督不需 R 反传。若 V3 CPU render 缓存受限，提前预渲染固定尺寸配对或以相同 GPU R1h 作为廉价对照，明确与原 V3 非完全等价。选主力 E 后目标累计 10k–20k 更新（视实测）；至少跑出 learning curve 和收敛趋势，不以固定 50k 代替验收。

**P2**：先训练严重度估计器与独立小 D（短程 500–2000 steps 起测），每轮 D/粒子评估最多约 45–75 分钟；依据 AUC/盲评提前停止。2–3 个 Cr 更新 + 2–3 个 Cg 更新是目标，不要求强行凑轮数。D 与合成参数块之间交换的每轮先保证锁定深度档同配额。若真实锚点数量不足或分布无法匹配，则降级 S0/S1 及可控 Cr，记录 Cg 未验收，不把 D 的数字当胜利。

**P3**：从 P1 胜出 B0 的同一 checkpoint 分叉，一支用冻结宽先验继续训（A3-cont），一支用校准分布+同配比 replay（A4）。目标各 5k–10k 有效更新或同预算短跑，保持 seed/优化器状态一致、对照实际 scene/view 数；若只跑一个分支则不得声称校准带来的几何提升。B1 从 A4 初始化共享主干，K 个头小幅独立初始化而非完全复制，先 20–30% RWTA，再温度化混合目标。至少做 2k–5k 更新与多解 suite，若头部利用/覆盖不佳保留 B0。余量优先 B0/B1 同步数比较，不直接转 B2。

**P4**：从同一冻结版本分叉，真实适配与继续合成监督控制各 2k–5k 有效更新起测；先 nuisance-only 500–1000 steps 或较短 smoke，再交替/全 E 适配。每 500–1000 更新检查固定合成 anchor；只有稳定才释放高真实比例。混合头回渲染过慢时 B0 优先，B1 用候选分块降低峰值。先进行 A5（B0），再进行 A6 的适配；算力不足时只完成 A5，B1 仍保留合成多解实验。重拓印干预是独立小分支，不绑定主线通过。

**P5**：测试集最后一次统一评估；若无足够时间做第二 seed，明确单 seed 局限。优先生成最终视觉报告和复现资产，而非增加最后一轮没有对照的训练。额外 GPU 时间顺序：胜出臂第二 seed→独立跨算子/真实来源扩展→小规模 AVO/单调接触曲线→B2 cVAE/Flow。不要把未跑臂标作完成。

### 8.2 训练超参起点

| 项 | 起点 | 备注 |
|---|---|---|
| E 优化 | AdamW lr 2e-4，wd 1e-4，warmup 300–500 步，cosine/constant | P1/P3 同一比较用同 schedule |
| 真实适配 | lr 2e-5–1e-4，先 5e-5 | 合成锚点和真实损失同时记录 |
| D 优化 | AdamW lr 1e-4，betas (0.5,0.99) 起测，batch 16–32 | real/fake 1:1，R1 lazy 或 SN，先稳定再评分 |
| Batch | 合成 16，真实 4–8，accum 得 16–32 | 依据 R/E 峰值调整；匹配有效样本预算 |
| EMA | E 0.995/0.999 | 训练步长对应更新，评估统一使用 EMA 或原权重 |
| Grad clip | E 1.0（global norm） | 记录 clip 频率；高频触发先查数值 |
| 验证/checkpoint | 500–1000 updates 或每 20–30min | 以较早者；原子写入，保存 optimizer/scaler/EMA/seed/sampler |

不要预设模型 50k steps 能在几十分钟完成；真实可微 R、多尺度和 K 候选往往是主要开销。所有性能结论使用实际 profile。

---

## 9. 消融矩阵、决策规则与图集

### 9.1 主要实验臂（单卡串行）

| 臂 | 配方 | 目的 / 优先级 |
|---|---|---|
| A0 | `H=-a*I`（黑底白字，凹槽为负）或固定局部滤波（统一方向、统一 gauge） | 无学习基线，必跑；禁止逐图使用 GT 拟合尺度作主结果 |
| A1 | V3/旧 R0 + B0 合成配对 | 旧系统基线，必跑 |
| A2 | R1h + 新墨色公式 + B0 | 软形态学消融；P0 视觉必做，训练可选 |
| A3 | R1s + B0，宽先验 | 新 R、G 的合成锚点；必跑，另做关闭 S_edge/方向底纹图集 |
| A4 | A3 同 checkpoint + 校准参数；与 A3-cont 同步数继续训 | 非配对前向校准的实际增益，必跑 |
| A5 | A4 + 真实回渲染适配，冻结 R | 真实域适配，必跑；有 A4-cont 合成继续训练控制 |
| A6-s | A4 主干 + B1/RWTA + 兄弟样本 | 多假设输出；优先 |
| A6-r | A6-s + 真实回渲染适配；后期干预小臂 | 主线通过后执行 |
| A7 | T2Net/CUT/SimGAN 风格桥接，限定外观和标签保真 | 可选；完好域桥接失败才优先 |
| A8 | B2 空间潜变量；S3 AVO；单调曲线 ρ | 各自独立对照；首轮不强制 |

A2 vs A3 若同时改变 G/边缘纹理，不可把所有提升归因 R；在 P0 固定 G，仅换 R，后续训练配方明确。A6 相对 B0 的收益若混入兄弟样本，增加等预算 B0+brother 或 B1-no-brother 小臂定位原因。真实适配与合成继续训控制相同 optimizer updates、尽量匹配总合成样本；若真实样本挤占合成曝光量，额外报告差异。

### 9.2 固定评估集

建议 P0 生成并冻结：

- 约 2k 合成 IID 验证、2k 跨字体/真实掩码代理验证、2k 独立损伤算子验证（算子不参与训练）；固定 seed/分层严重度，规模随资源调整但不在训练后修改分布。
- 约 200–400 组 matched 兄弟样本；另 100–200 组多处独立遮蔽/深度歧义与纯观察失墨反例。
- 真实 held-out 验证与最终 test 各约 100–300 crop（有足够来源时），覆盖完好、部分、重损、不可辨及纸面异常；另保存整页低分辨率和局部放大。人工盲评用固定真实参照、相同输出尺寸、同一真实裁剪配方；不靠最终测试图反调参数。

### 9.3 指标：量化只为解释图像和物理问题

| 类别 | 报告内容 |
|---|---|
| 正向视觉 | 真实参照 vs V3 vs R1h/R1s vs 校准后；等尺度展示白斑形状、粒度、黑色残岛、崩口、墨色/纸纹、邻字和跨字关系；盲评 `更自然/持平/更差` 及原因 |
| 物理控制 | G 非负移除、固定字形；θg/θr 单轴参数扫描；同 Hd 多拓片、相似拓片多 Hd；黑电平、台阶、梯度、方向性测试 |
| 合成几何 | 规范尺度 height MAE/RMSE、法线角误差、刻痕边缘/梯度、局部丢失和背景；分 `intact/partial/severe/illegible`、深度/失墨条件，另报允许对齐结果 |
| 概率输出 | top-1、top-K oracle、mixture-weighted error、候选利用率、覆盖率/区间宽度、候选差异；归一化 mixture score 明确为 proxy，不拿严格 NLL 名称混淆 |
| 真实无配对 | 原拓片→高度→法线/掠射→重拓印；中低频残差、纸面异常与不确定性图；无真实深度误差（N/A） |
| 工程 | 单核/多核 throughput、GPU img/s、实际 scene/view/step 数、VRAM/RAM 峰值、队列饥饿、wall time、重启次数 |

优先生成高分辨率可读 PNG 图集：

1. `render_primitives.png`：平面、台阶、窄槽/宽坑、斜槽、参数扫值，对比 R0/R1h/R1s 与 gap/contact/梯度图。
2. `real_vs_synth_blind.png`：同字宽真实参照与各生成方法、不同随机种子，列次随机、隐藏方法名；单独保存解盲映射。
3. `damage_controls.png`：固定 H0 扫深度、范围、边缘崩残、粗糙度；同时展示 H0、Hd、normal、raking、rubbing。
4. `same_depth_diff_rubbing.png`：固定几何，多种独立墨色/失墨；检查黑色残岛及拓片自然性。
5. `same_rubbing_diff_depth.png`：外观相似、几何不同；画 B0/B1 候选、权重/不确定性与真实合成候选。
6. `real_inverse_gallery.png`：真实图、预测 H、法线、标准掠射、各候选重拓印和残差、低频 nuisance；专门展示纸折痕/印章反例。
7. `failure_cases.png`：每个失败类型至少数张，禁止只展示最像的 cherry-pick。

### 9.4 阶段 gate（建议阈值，P0 冻结口径）

- G/R：物理不变量与 FP32 单测硬通过；视觉上不明显退化。R1s 吞吐不过关时先优化或使用 R1h，不在不稳定 R 上做适配。
- B0：合成跨算子高度/法线较 A0 有实质改善，至少一个关键误差改善约 10% 作为开发目标，不能只凭训练 loss。误差改进伴随可视化合理。
- 前向校准：完好捷径审计通过、参数单轴扫图仍可控；留出盲评对胜出方案有多数偏好，参考开发阈值 >55%（报告样本数/区间）；锁定深度档与 ESS 保持。若真实集很小，不把 55% 当统计显著性。
- 真实适配：相对 A4 观察重建改善，但合成 IID 和 cross-operator 关键几何误差退化不得超过约 3–5%（依 P0 重复测量噪声确定）；深度尖刺和纸面假裂缝不得增多；在盲评中观察到更合理的残存刻痕与损伤形态。任一失败就降 λ_real、减高频项或回滚。
- B1：不能只报 top-K 最优误差；要求 top-1 不明显下降，歧义集 top-K/覆盖有收益，四个头不长期死亡（例如至少三头有 >5% batch 责任，且非仅靠正则噪声占用），确定性样本不制造无谓多样性。未满足则 B0 胜出，B2 仅在组合覆盖证据充分时开启。
- 最终选择按真实视觉质量 + 合成几何保护 + 控制能力 + 运行成本联合决定；不给真实深度未知项赋伪真值。预测高度用于下游 HIR 时需与原拓片同一模型对照，收益表示表征/归纳偏置，而非独立三维证据。

---

## 10. 代码组织与实施清单

尽量在已有 V3/V6 工程上扩展，不预设下列文件当前存在。先审查现有接口、固定 golden，再新建缺失模块。可由 3–4 个独立执行者并行开发 CPU 算子、GPU R、E/训练和评估，但训练 GPU 始终只有一张，公共接口先冻结。

```text
stele_train/
  geometry.py          # H0/G、字口崩残、方向纹理、种子、纯移除不变量
  glyph_bank.py        # 真实清晰掩码与 TTF、距离场、split、mmap 索引
  rubbing_cpu.py       # 原 V3 金标准 / 小尺度数学参考
  rubbing_torch.py     # separable soft closing, contact, ink, capture
  pool.py              # NUMA producer、mmap ring、索引队列、pinned staging
  sampler.py           # 低维可校准块 vs 锁定先验、共同随机数
  calibrate.py         # severity、D、重加权、ESS、trust-region、回滚
  inverse.py           # 5-level U-Net、B0/B1、nuisance、EMA
  losses.py            # tempered mix/RWTA、robust real cycle、detach intervention
  train_pair.py        # 合成配对与匹配预算的对照
  train_joint.py       # 冻结 R 真实适配、replay、检查点
  evaluate.py          # 固定 suite、盲评和全量失效图
  bench.py             # CPU/GPU/端到端吞吐与资源
  run.py               # 阶段、deadline、单 GPU 锁、resume、watchdog
configs/
  v61_single4090.yaml
  arms/{a0,a1,a2,a3,a4,a5,a6}.yaml
  priors/{wide,locked,calibrated}.yaml
tests/
  test_geometry.py
  test_rubbing_primitives.py
  test_rubbing_grad.py
  test_mixture.py
  test_nuisance_leakage.py
  test_seed_pool.py
  test_split.py
  test_resume.py
```

推荐配置骨架（按实测填写 GPU UUID、NUMA 列表及真实数据路径）：

```yaml
experiment: v61_single4090
budget_hours: 36
seed: 20261223
hardware:
  gpu_count: 1
  gpu_memory_target_gib: 21
  producer_workers: 16
  calibration_workers: 32
  max_cpu_workers: 48
  threads_per_worker: 1
  ram_new_working_set_cap_gib: 110
  ram_headroom_fraction: 0.70
  queue_batches: 8
  staging_buffers: 3
  use_mmap_pool: true
  pin_batch_only: true
  monitor_interval_seconds: 15
data:
  size: 256
  parent_size_initial: 512  # 根据 ROI + 2*halo 自动扩大
  halo: auto_from_renderer
  replay_wide_prior_fraction: 0.35
  sibling_scene_fraction: 0.25
  train_real_fraction_initial: 0.25
geometry:
  base: v3
  edge_chipping: true
  anisotropic_base_texture: true
  elastic_deform: false
  locked_depth_prior: true
renderer:
  mode: soft_parabolic
  radii_over_glyph_width: [0.04, 0.12, 0.32]
  fp32_physics: true
  black_floor: true
  nuisance_grid: 4
  real_highfreq_randomness: fixed_seed_bank
inverse:
  channels: [32, 64, 128, 256, 512]
  bottleneck_attention_layers: 2
  k: 1  # B1 arm sets 4
  rwta_warmup_fraction: 0.25
  tau_mix: 0.25
  scale_range: [0.02, 0.8]
calibration:
  components: 3
  particles: 384
  common_scenes_per_particle: 8
  beta: 0.25
  min_ess_fraction: 0.4
  wide_prior_mass: 0.30
  update_blocks_separately: true
  clean_anchor_audit: true
training:
  precision: bf16
  batch_synth: 16
  batch_real: 4
  effective_batch_target: 16
  lr_pair: 0.0002
  lr_real: 0.00005
  lambda_real_initial: 0.05
  lambda_real_max: 0.30
  lambda_real_gradient: 0.02
  freeze_renderer_on_real: true
  intervene_after_stable: true
  intervene_teacher_detach: true
```

P0 先开发/验证最小端到端路径：`G -> R -> E -> Lpair.backward`，再 `Ir -> E -> R -> Lreal.backward`。第二条只更新 E 的参数，测试 R 的所有权重/参数版本未变化、H 梯度存在；再校准 D/sampler。所有输出路径记录代码 commit/hash、配置快照、数据 manifest 与依赖版本。每阶段完成保存阶段 manifest（实际运行的臂、step 数、是否通过 gate、失败原因、续跑入口）；不允许用计划步数代替结果。

## 11. 最终交付物与完成定义

### 必须交付

```text
runs/v61/
  preflight/environment.txt
  p0/renderer_audit.md + cpu.json + renderer.json + pipeline.json
  p1/metrics.jsonl + ckpt + gallery
  p2/sampler_versions.json + critic_audit.json + blind_gallery + locked_prior_audit
  p3/paired_eval.json + ckpt_B0 + ckpt_B1_if_valid + ambiguity_gallery
  p4/real_adapt_eval.json + ckpt_if_valid + leakage_audit
  final/REPORT.md + comparison_table.csv + final_gallery/ + selected_config.yaml
  manifests/ + seeds/ + golden_fixtures/ + reproduction_commands.md
```

完成定义：至少一条通过 P0 的 CPU G + GPU R + B0 合成逆向链；独立完好锚点审计和一次实际非配对校准试验；冻结渲染器的真实适配与匹配预算的合成对照；固定合成几何、歧义和真实图集评估；明确记录失败和回滚；可复现的代码、配置与 checkpoint。B1 如通过多解 gate 则作为推荐，否则保留 B0。真实校准失败时保留宽先验主线，不强制选出胜者。

### 暂不做

微观矿物和宣纸化学力学、完整三维体素仿真、全量 G CUDA 重写、大型基模 LoRA、无约束图像 CycleGAN、真实深度判别器（没有真实深度正样本）、下游整页 HIR 全链路重训、绝对毫米深度/RGB 反演。B2 及完全可微参数采样器都后置。

### 实验后如何进入真实 RGB-D 阶段

未来采集优先获取同状态、共坐标、带尺度的当前残损 RGB-D 与真实拓片；只有当前几何 GT，历史完好 H0 仍未知。未配准深度只用于几何先验校准；配准同状态的 I/Hd 才能直接监督 R 和 E。先冻结 G，少量真实数据校准 reference/contact、度量尺度和不确定性；再用完好扫描区替代程序 X0 生成真实几何半合成配对。按碑独立测试实际深度误差与拓片重建。保留本轮的多解输出、锁定先验、数据 manifest 和盲评协议，避免未来重构训练体系。

---

## 12. 核心判断

这次最重要的不是更大的模型或更多物理细节，而是把三个不同的监督来源分开：**CPU 仿真负责严格已知的几何配对；真实拓片的判别器负责可见分布校准；固定可微 R 的回渲染负责真实域适配。** 大 RAM 让共同场景、旧版本与在线样本持续共存，单张 4090 足够检验这一闭环是否有价值。若缺失真实 RGB-D，就如实保留深度尺度与失墨—几何歧义。漂亮的拓片或低循环误差只能作为观测拟合证据，不能替代真实几何验证。
