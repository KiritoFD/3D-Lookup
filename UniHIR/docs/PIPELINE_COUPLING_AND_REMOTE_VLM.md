# UniHIR 管线耦合分析、专家驻留优化与 3090 远程 VLM 实验

- 日期：2026-12-14
- 硬件：4090 主机（单卡 RTX 4090 24GiB，模型常驻于该机）与 3090 主机（RTX 3090 24GiB，空闲）
- 输入样本：`examples/FS_12_159_2.jpg`（竖排繁体古籍页，左侧大面积残损）
- 结论先行：**UniHIR 页级管线的文本生成与 BAGEL 自身的 KV cache、定位图、框格式深度耦合，远程 VLM 不能无损替换其中定位环节；可行的分工是“本地专家驻留做定位与生成、远程 VLM 做独立转写/核验类任务”。** 完整的 50-step 远程混合管线实测为 551s，慢于纯本地专家驻留的 498s，原因在第 6 节。

---

## 1. 页级管线解剖

`UniHIRInferencer.interleave_inference`（`utils.py`）的实际执行链：

```
输入图（反色）+ 提示词 "请对图中破损位置进行定位，并输出破损定位图。"
  │
  ├─ update_context_image(vae+vit)      # BAGEL und 预填：图像 token 进 KV cache
  ├─ update_context_text(提示词)         # 文本进同一 KV cache
  ├─ gen_image(50 step)                  # DGL 草稿：生成的"破损定位图"（蓝 mask 叠加在原图上）
  ├─ update_context_image(draft, vit)    # 草稿图以 ViT 方式进 KV
  └─ gen_text()                          # 草稿文本：长篇转写 + 行内破损框（约 2760 token）
        │                                # 框格式 <|box_start|>x1,y1,x2,y2,字符<|box_end|>，坐标 1-1000 归一化
        ▼
  parse_ref_annotations(gen_text) → 在原图上重绘蓝框 → annotated_img
        │
  HSR 循环 × ref_count（默认 6）:
    ├─ update_context_image(annotated, vae+vit)   # 新 KV cache
    ├─ gen_text 前的提示词内嵌 reflec_text（从上一轮文本正则抽出的全部框）
    ├─ update_context_text(提示词+reflec_text)
    ├─ gen_text()                                  # 反思文本（每轮约 316–551 token）
    ├─ merge_ocr_texts(reflec_text, gen_text)      # 按固定中文节标题解析增删改，产出新框集
    └─ 按新框集重绘 annotated_img；gen_context 整体重建
        │
  最终 AR:
    ├─ AnnotationRenderer 按 text_merge 框在原图上绘蓝 mask
    ├─ update_context_image_gen(2048 标注图, vae+vit)   # gen 模式条件预填
    ├─ update_context_text(修复提示 + 一句硬编码文本)
    └─ gen_image(50 step, 2048) → save_results（反色回原极性）
```

### 耦合点清单

| 耦合 | 表现 | 对"外包生成文本"的影响 |
|---|---|---|
| **KV cache 耦合** | `gen_text` 不是独立调用：它消费 BAGEL 已预填的图文 KV，并把生成 token 追加进副本 cache；AR 阶段的生成条件完全建立在 BAGEL 自家 und 预填的 KV 上 | 远程文本无法提供 BAGEL KV；本地预填（快）省不掉，省的只是解码 |
| **草稿图耦合** | 草稿文本是对 BAGEL 自己生成的定位图（图2）与原图（图1）联合阅读后的产物，框坐标与定位图的蓝区对齐 | 远程模型没见过这张图时只能凭原图猜定位；给了图也要能精确读出蓝区边界 |
| **框格式耦合（硬解析）** | 下游全部靠正则 `<\|box_start\|>(\d+),(\d+),(\d+),(\d+),(.)<\|box_end\|>` 与 `merge_ocr_texts` 的固定中文节标题（"以下的破损字符预测错误"等）工作，无容错层 | 外部模型输出必须逐字合格式；多/少一个标记即整段失效或走错合并分支 |
| **坐标系耦合** | 坐标为 1–1000 双轴归一化，渲染器按 `x*W/1000` 落像素 | 外部 VL 的原生 grounding 也是 0–1000 形式，但精度取决于模型对该图的定位能力（见第 6 节实测） |
| **文本即状态** | HSR 每轮的 `reflec_text` 由上一轮 `gen_text` 正则抽出，`merge_ocr_texts` 的输入是纯文本框集；轮次间没有图状态传递，全靠文本 | 理论上最适合外包的一环：输入（标注图+框列表）齐备，输出被解析为增删改 |
| **最终修复的文本条件** | AR 的 `gen_text` 变量在最终阶段被硬编码句子覆盖，生成条件文本与草稿/HSR 文本无关 | 最终修复质量不直接依赖前面文本的措辞，只依赖合并后的框集（mask 位置）与字符预测 |

一句话：**定位框是全管线的"货币"——由 BAGEL 生成、经文本传递、最终决定修复 mask。谁能可靠地生产框，谁才能替换对应环节。**

---

## 2. 单卡专家驻留优化（已完成并验证）

背景：原始 Accelerate 按层切分 device map，22GiB 预算仅放 10/28 层，每次 forward 经 PCIe 重搬权重；且 `infer_auto_device_map` 未传 BF16 dtype，meta 模型按 FP32 规划、虚高约 2 倍。

改造（`modeling/expert_residency.py`、`utils.py` 的 `--residency expert`，默认；`legacy` 保留）：

- **und 模式**：理解专家 BF16（12.35GiB）+ embedding/lm_head/ViT 常驻，生成专家回 CPU。用于文本预填与自回归解码。
- **gen 模式**：生成专家 BF16（12.15GiB）常驻，理解专家只以分组 NF4 副本（3.28GiB）驻留——Flow 中仅 2 个文本边界 token 走理解路径。用于 VAE 条件预填与 Flow 采样。
- 阶段切换两遍走（先卸后装防双份显存峰值）；卸出权重保存在 **pinned 内存**（实测分页内存 GPU→CPU 仅 ~1.2GiB/s，pinned 双向 ~22GiB/s，热身后单次切换 0.8–1.9s）。VAE 编解码单独用 `off` 模式卸光权重（2048 VAE 激活大）。
- SDPA 默认选 Flash 后端（GQA 28Q/4KV 下比 Math 快 8–31 倍；Efficient/cuDNN 不支持该形状）；掩码因果前缀路径按 512 查询分块防注意力矩阵物化 OOM。

实测（官方参数 50-step、`ref_count=6`、无任何截断）：**总墙钟 498s，峰值显存 18.87GiB**。分阶段：草稿 Flow 34.3s、草稿文本 2760 token 129.5s、HSR 6 轮文本合计 93.6s、最终修复 Flow 92.0s，其余约 141s 为加载/预填/切换/渲染。拼图对照见 `docs/validation/4090_official50/compare_input_output.jpg`。

---

## 3. 3090 远程 VLM 部署

3090 主机空闲且同局域网（与 4090 互 ping 0.35ms）。其上已有现成的 Qwen4-35B-A3B 部署（FreeToken + DFlash2 投机解码，UD-IQ4_XS GGUF + mmproj-F16 视觉投影，32K 上下文），启动脚本：

```bash
setsid nohup bash /root/Workspace/qwen4-freetoken-mtp/runtime/serve-3d-lookup.sh \
  > /root/Workspace/qwen4-freetoken-mtp/runtime/serve-unihir.log 2>&1 &
# 127.0.0.1:8000，OpenAI 兼容 API，max_running_requests=1，首次加载约 3 分钟
```

容器网络无端口发布，4090 侧经既有 SSH 密钥建隧道直连（`ssh -L 18000:127.0.0.1:8000`），客户端为 `modeling/external_vlm.py`（自动建隧道，统一走 `chat()`，环境变量可覆盖）。4090 侧关键文件：API 密钥 `/root/.config_qwen4_key`（权限 600，不入仓）。

关键调用参数教训：**必须发 `chat_template_kwargs: {"enable_thinking": false}`**。开思考时推理链占满输出配额、耗时随推理量在 4–23s 间波动且个别识别反而出错；关思考后稳定、短输出。

---

## 4. 远程替换实验与实测证据

### 4.1 远程转写能力（强项）

单图整页转写（9xx×阶段提示，非官方内部提示）：11.8s、1919 prompt token、438 completion token、`finish=stop`，全文转写与 BAGEL 草稿文本相当或更好。**纯转写（无坐标要求）远程完全胜任。**

### 4.2 远程定位能力（短板，两组证据）

- **行内嵌框提示**（原图+草稿定位图双图，仿 BAGEL 任务）：输出 447 token，**框数量为 0**，模型只做了转写未按格式埋框 → 触发本地回退。
- **转写+独立框列表提示**（单图，框单列）：给出 46 个框，但坐标是模型自编的等差网格序列（x 从 940 起每次减 50），与真实破损位置无关，属文本生成的伪定位。
- BAGEL 草稿文本的框则与其定位图蓝区对齐（微调训练过该任务，约 200 个框）。

结论：该量化部署的视觉 grounding 不可用，**草稿定位/框生产必须留在 BAGEL 本地**。可行的远程替代只剩"转写文本本身"，而管线真正需要的是框。

### 4.3 HSR 反思文本远程替换（有条件可行）

HSR 环节输入齐备（标注图 + 框列表文本），输出为对既有坐标的增删改——不需要模型自己定位，只需抄用给定坐标。第一轮实测输出格式完全合规（节标题、框格式均对）。问题在于：

- 每轮 completion 顶满 2048 上限（无"只列修改项"约束时模型复述大量框）；
- 倾向过度删除（第一轮删框数明显多于本地版）；
- 轮次间不收敛（后续轮重复近似修正，token 数逐轮相同）。

代码中已加入守卫（`utils.py` 的 `_remote_hsr_text`）：`max_tokens=1024`、"只列修改项"指令、`finish_reason != stop` 回退、删除数 >40% 框回退。但该 v2 配置的完整运行在阶段切换前被用户停止，未取得结果（日志仅至模型加载），**v2 不视为已验证**。

### 4.4 v1 完整混合管线结果（已完成，作对照）

配置：草稿远程（失败回退本地）+ HSR 远程 v1（无守卫）+ 其余本地，官方 50-step、`ref_count=6`：

- 总墙钟 **551s**（比纯本地 498s 更慢：草稿远程白跑 15.4s + HSR 每轮约 20s × 6 轮 ≈120s，抵消了其省下的本地解码）
- 最终图与本地版肉眼质量相当（见 `compare_three.jpg`：输入/本地/远程三联），但文本侧 `text_step2` 累积量显著更大（全文件框总数 647 vs 271），反映远程 HSR 的冗余迭代。
- 结论：v1 混合不成立；瓶颈不在网络（隧道往返可忽略），在远程输出的长度失控与定位不可用。

### 4.5 代码现状（`utils.py`）

- `UNIHIR_REMOTE_VLM=1`：HSR 环节走远程（带上述守卫，未全程验证）；草稿环节默认仍本地。
- `UNIHIR_REMOTE_DRAFT=1`：额外尝试草稿远程（已知定位不可靠，仅实验开关）。
- 任一远程环节失败/不合格式/触发守卫，自动回退 `gen_text` 本地解码，管线其余部分不受影响。

---

## 5. 对 DiT 书法单字清洗的意义（拆分方案）

DiT 侧数据是单字 256px（白底黑墨）、124,486 行，已有 Klein 全量清洗（flux-full）、clean7 启发式分级与 deep-clean v2 审计（Gold/Silver/Bronze）。UniHIR 的可拆部分与远程 VLM 的定位应分开看。单字脏污分布、传统方法对照与 3090 RestoreNet pilot 的最新实测见[书法单字去污与修复研究](../../docs/CALLIGRAPHY_DENOISING_RESEARCH.md)：

| 环节 | 来源 | 处置 |
|---|---|---|
| 残损 mask 估计 | 经典算法（碎点、断笔端点、噪声连通域） | 不依赖任何大模型；VLM 给出的破损判断实测不可靠（合成擦除的样本被误读为另一字符且报无损） |
| 标签/字形核验 | **3090 远程 VLM**（`verify_char`，关思考约 2.2s/字） | 只作识别与标签一致性证据，进人工队列；禁止自动改标（DiT 有简繁字形漂移的历史问题） |
| 残损修复 | **4090 本地 AR Flow**（生成专家，单字适配：mask 标注图 + 目标字符条件） | 只处理"残损但该书家×书体×字格无干净替代"的样本（约 1–3k 量级）；仅在 mask 膨胀区合成像素、区外保留原图以防风格污染 |
| 门禁 | DiT 既有口径（ink-IoU ≥0.70、bbox 形态、细笔腐蚀、骨架 F1、极性角点判定） | 极性绝不问 VLM（实测误判黑白底） |

吞吐约束：512px 单字修复约 3–7s/字（20–50 step），全量不可行；远程核验串行约 2.2s/字，3k 队列约 2 小时。Pilot（300 张分层样本、256/512 两档、20/50 step 三臂对照已有 Klein 输出）为后续一切决策的前置，详见会话方案；本轮未执行。

页级管线与单字线的根本区别：单字没有"下一轮靠文本维持状态"的结构，核验与修复可解耦到两台机器；页级管线中文本即状态且框即货币，解耦成本高、收益仅在 HSR 一环。

---

## 6. 建议路线（决策记录）

1. **页级官方管线保持本地专家驻留**（498s，峰值 18.87GiB）。这是当前唯一完整验证过的生产路径。
2. 远程 VLM 的即时用途：DiT 单字核验队列、独立整页转写（纯文本无坐标场景）。
3. 若再攻页级混合，只按以下顺序验证，不要跳步：
   a. 草稿框的经典提取：从 BAGEL 草稿定位图阈值提取蓝色连通域得到候选框，与 BAGEL 文本框对照（IoU/召回）——这是绕开远程 grounding 的唯一可信路径；
   b. 字符赋值：用远程转写（纯文本）按阅读顺序与候选框对齐赋值，计数不一致即回退；
   c. HSR v2 守卫版完整跑通并与本地对照（耗时与最终图），在此之前不宣称提速。
4. 3090 服务保持常驻（重启命令见第 3 节）；大批量单字核验时可另起 Qwen3-VL-8B 服务分担简单请求，35B 留给整页与难例。

---

## 附：关键实测数字汇总

| 项 | 数值 |
|---|---|
| 本地专家驻留 50-step 全程 | 498s，峰值 18.87GiB |
| 远程混合 v1（草稿回退+HSR远程） | 551s，最终图质量相当 |
| BAGEL 草稿消除解码 | 2760 token / 129.5s（约 21 tok/s） |
| 远程整页转写（关思考） | 11.8s / 438 completion token |
| 远程草稿定位（双图行内框） | 0 框，失败回退 |
| 远程框列表坐标 | 伪造等差网格，不可用 |
| 远程 HSR v1 每轮 | 约 20s，completion 常顶满 2048 |
| 远程单字核验（关思考） | 约 2.2s/字 |
| SDPA Flash vs Math（4096 Flow） | 1.58ms vs 20.37ms |
| pinned 内存搬运 | 双向约 22GiB/s（分页 D2H 仅 1.2GiB/s） |

复现命令：

```bash
# 本地专家驻留（生产路径）
UNIHIR_TIMING=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. python infer.py \
  --img_path examples/FS_12_159_2.jpg --model_path ./UniHIR \
  --save_path ./results --ref_count 6 --residency expert

# 远程 HSR（实验，带守卫）
UNIHIR_REMOTE_VLM=1 ...（其余同上）
```
