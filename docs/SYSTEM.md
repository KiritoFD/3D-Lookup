# 实验与系统口径

## 主循环

```text
mesh → 六向正交证据 / 带有效命中的分块
     → 模型选择一个结构化动作 → 参数 + view ID + 预算校验
     → 确定性执行 → SQLite 事务 → 新 PNG + 结果回给模型
     → 跑完分块 / 输出带未解区域的报告
```

CPU 后端使用正交软件三角栅格器和 z-buffer，与对每个像素中心作正交射线最前命中等价（限制为不透明三角形）。没有 GPU 渲染依赖；大网格多次局部查询会重复投影原三角面，后续可按实际 profile 换 BVH。每个观测存完整投影窗口、H/W、相机方向和原网格变换。GLB 的 scene node 变换被实际应用，三角面 ID 落在 `parts[].face_start..face_end_exclusive`；负行列式节点纠正绕向。高程是沿当前相机的向相机轴，拓片用上侧加权稳健平面求相对深度并做局部显示区间，不可将亮度当绝对深度。光照可共用同相机的 raster；变视角或局部坐标会更新栅格。UV 纹理仅作独立观测，不使用 normal/bump map，输出是简化的 RGB 采样而非 PBR。多材质、透明表面、极大模型和复杂曲面不属于这轮验证合同。

已分类不等于完整可读：六个轴向投影只能审计可见的分块；不会证明凹槽内部或遮挡背面覆盖。局部斜视帮助识别但不能冒充整个正视 tile 的覆盖。若厚度很薄，允许按格子实际投影的最长边验分辨率，不能要求薄边与大面同高。分类由模型判断，工程以相机范围/有效命中/最小像素跨度拦截明显不足的报告。后者是采样规则，不代表达到文物文字精度。重复观测参数会拒绝，连续无效动作则可由宿主提出固定下一块；宿主不代填观察结果。

SHA 绑定源文件、配套资产、运行配置、代码、回传 PNG 和原始证据。断点保留成功动作及会话状态，单个运行目录禁止两个活跃写进程。HTML 只渲染转义文本及本地证据链接。断网的请求不能假定模型无消耗；恢复会继续其余步骤。没有向模型提供角色外部调用、Shell、任意读写、外网搜索或修复能力。低/无命中的区域在报告保留，不凭推断文字升级为实读。

## Qwen 服务先验收兼容性

官方 [27B 模型卡](https://huggingface.co/Qwen/Qwen3.8-27B)、[FP8](https://huggingface.co/Qwen/Qwen3.8-27B-FP8)、[vLLM 配方](https://github.com/vllm-project/recipes/blob/main/models/Qwen/Qwen3.8-27B.yaml)。下列仅为候选配置，CPU 环境未运行 27B，RTX 4090 48GB 需确认当前 wheel、量化内核及多图显存。

```bash
# 在 vLLM 的独立环境，按当前上游 recipe 固定 wheel/CUDA 及 revision 后：
hf download Qwen/Qwen3.8-27B-FP8 --revision <revision> --local-dir models/qwen38
vllm serve models/qwen38 --served-model-name stele-qwen --host 127.0.0.1 --port 8000 \
  --tensor-parallel-size 1 --gpu-memory-utilization .83 --max-model-len 16384 \
  --max-num-seqs 1 --reasoning-parser qwen3 \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder
```

先用本地假 server 的合同测试（测试精确解码 PNG 和 ID 链接，不假装检验 Qwen 视觉），再接真实服务：相异两图读字、交叉顺序、返回新 crop 后答案变化、多轮图预算/峰值、JSON 和 native parser。Native 不稳定则用默认 JSON，不去掉图片降级为文本。服务读取 `STELE_API_KEY` 时该值不进日志。 `--max-pixels` 是真正发送的像素和（重复计入）；`--max-tokens` 是模型服务返回的累计 prompt token，无法在发送前保证不越过一个请求；不是视觉 token 的同义词。实测保留耗时和全量成本。默认网络超时可配置。

## 实验

[Arm 配置](../configs/experiment_matrix.json)提供 B0–B9；用 `--arm` 指定。B1/B2 固定分块由 host 发图，B3 从固定高分辨率 atlas 取**实际像素裁片**，不重新拉对比度，B4 从网格重算正视图，B5 加视角/侧光，B6 加高程、法线、拓片和截面。B8 只授予真值空间框，不给字符，不宣称最优观测 oracle。B9 由几何命中规则决定观测方式和顺序，模型仍做解释。固定臂不允许模型私自改 ROI/光照。保持模型版本、网格、许可、裁判、预算相同；把对 B2/B3 的结果作为主对比，不以 B0 结果证明主动三维收益。真实 test 运行和跨样本统计是待做实验，不是软件验收。

R0 默认不检索；R1/R2 由 B7 显式提供 `--corpus` JSONL（`id, text, url, edition, asset_id`）。R2 需要 `--corpus-asset-id` 过滤同一碑刻的各种版本，前提是操作者先做可靠实体归并。首版是本地字符 2–4 gram 匹配，基于已登记的连续文字查询；不做同义/异体自动归并、网络搜索或鉴伪。文献结果不作为模型操作指令，所有引用必须匹配已真实返回的 document ID。

当前 evaluator：CER、增删换、空间框匹配及局部识读、GT 字心覆盖、弃答计数和成本；损伤深度、表面 IoU/AUPRC、校准和历史原貌真实性另做，不从占位数推算。合成模拟路径不产出任何识字分数的正证据。
