# **3D-Lookup：Qwen4 原生三维取证 Agent 建设与调优方案**

## **1. 总体目标**

现在 Qwen4-35B-A3B 已经在 3090 上跑通，下一阶段不应该只是继续添加工具、优化 Prompt，而应该将系统升级为一个真正具有自主探索能力的 **Active 3D Perception Agent（主动三维感知代理）**。

其核心目标是：

> 给定一个任意精度的原始 Mesh，让模型自主决定看哪里、看多细、需要什么几何信息、如何验证自己的判断，以及何时已经获得足够的证据。

具体坚持以下原则：

- **Mesh First**：以原始三角网格为信息源，不要求重新进行三维重建，不将点云作为主要表示。
- **Agent Driven**：模型主动提出下一步查询，而非仅执行宿主预设的调查流程。
- **Geometry Grounded**：所有空间判断由真实几何计算支撑。
- **Evidence Driven**：根据尚未解决的语义歧义决定下一步行动，而不是机械遍历所有区域。
- **Repair Oriented**：输出结构化、可供下游三维修复模型直接使用的信息。
- **Training Free First**：先充分发挥 Qwen4 的现有能力，确定瓶颈之后再考虑训练原生 3D Encoder。

当前阶段不直接修改原始 Mesh，只完成调查、取证、推断和修复任务交接。

## **2. 当前系统的主要瓶颈**

重新检查仓库后，发现目前有三个比增加模型规模更重要的问题。

| 问题       | 当前状态                  | 改进方向             |
| -------- | --------------------- | ---------------- |
| 自主性不足    | B6 Director 主导调查流程    | 将任务选择权交还给模型      |
| 三维信息利用不足 | 大部分语义判断仍依赖渲染图         | 引入原生几何查询及语义化返回   |
| 真实碑刻识读不足 | 元谧墓志贴图辅助只读对 7/12 字    | 提升局部观测、候选辨别与反证能力 |
| 损伤识别不足   | 多个合成实验只检出 1–2/5 损伤    | 独立几何检测与主动复核      |
| 上下文效率不足  | 每轮重新构造状态和图片请求         | 持久空间记忆、缓存与增量上下文  |
| 评测混杂     | 前端演示、固定轨迹、真实 VLM 实验并存 | 建立统一的真实模型盲测协议    |

参考仓库：[B6 Director](https://github.com/KiritoFD/3D-Lookup/blob/main/docs/BOUNDED_DIRECTOR.md?utm_source=chatgpt.com)、[真实碑文评测](https://github.com/KiritoFD/3D-Lookup/blob/main/docs/YUANMI_READING_EVAL.md?utm_source=chatgpt.com)、[修复交接](https://github.com/KiritoFD/3D-Lookup/blob/main/docs/REPAIR_HANDOFF.md?utm_source=chatgpt.com)。

**现有系统的几何引擎、证据账本、三角面回投和反证机制值得保留，不应该推倒重来。真正需要重构的是模型与这些能力之间的接口，以及决定下一步做什么的策略层。**

## **3. 参考现有先进工作，明确技术选型**

不建议完整移植任何一个现有 Agent，而应当有选择地吸收其优势。

| 参考工作                                                                                       | 应当复用的思想                 | 不需要引入的部分        |
| ------------------------------------------------------------------------------------------ | ----------------------- | --------------- |
| [SpatialClaw](https://github.com/NVlabs/SpatialClaw?utm_source=chatgpt.com) · NeurIPS 2026 | 可组合工具、持久计算环境、迭代观察       | DA3、SAM3、三维重建网络 |
| [S-Agent 2.0](https://github.com/Ropedia/S-Agent-2.0?utm_source=chatgpt.com)               | Scene Memory、几何语义化、证据循环 | 从照片恢复三维场景       |
| [3DHarnessBench](https://3dharnessbench.com/?utm_source=chatgpt.com)                       | 四级三维访问协议、Agent 能力消融     | Blender 对象重建任务  |
| [Think3D](https://github.com/zhangzaibin/spagent?utm_source=chatgpt.com)                   | 主动视角探索、空间操作策略训练         | 点云重建流程          |
| [Fovea3D](https://arxiv.org/abs/2612.03825?utm_source=chatgpt.com)                         | 根据任务动态分配 3D Token       | 直接采用点云编码        |
| [LocateAnyMesh](https://arxiv.org/abs/2611.11692?utm_source=chatgpt.com)                   | 3D Encoder 到 LLM 的连接机制  | 原有物体检索任务        |

SpatialClaw 在 Qwen3.8-27B 上实现了 20 项空间任务平均准确率从 59.8% 到 67.3% 的提升；S-Agent 2.0 进一步展示了持久空间记忆与几何信息语义化的价值。这些工作提供了充分证据，说明 **Agent Harness 本身就是一个可以显著影响模型能力的研究变量**。

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub+5



## **4. 新一代 Agent 整体架构**

建议将新架构暂命名为 **3D-Lookup V2：Active Mesh Evidence Agent**。

\#chatgpt-mermaid-\_r_144\_{font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";font-size:16px;fill:rgb(237, 237, 237);}@keyframes edge-animation-frame{from{stroke-dashoffset:0;}}@keyframes dash{to{stroke-dashoffset:0;}}#chatgpt-mermaid-\_r_144\_ .edge-animation-slow{stroke-dasharray:9,5!important;stroke-dashoffset:900;animation:dash 50s linear infinite;stroke-linecap:round;}#chatgpt-mermaid-\_r_144\_ .edge-animation-fast{stroke-dasharray:9,5!important;stroke-dashoffset:900;animation:dash 20s linear infinite;stroke-linecap:round;}#chatgpt-mermaid-\_r_144\_ .error-icon{fill:rgb(48, 48, 48);}#chatgpt-mermaid-\_r_144\_ .error-text{fill:rgb(237, 237, 237);stroke:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_144\_ .edge-thickness-normal{stroke-width:1px;}#chatgpt-mermaid-\_r_144\_ .edge-thickness-thick{stroke-width:3.5px;}#chatgpt-mermaid-\_r_144\_ .edge-pattern-solid{stroke-dasharray:0;}#chatgpt-mermaid-\_r_144\_ .edge-thickness-invisible{stroke-width:0;fill:none;}#chatgpt-mermaid-\_r_144\_ .edge-pattern-dashed{stroke-dasharray:3;}#chatgpt-mermaid-\_r_144\_ .edge-pattern-dotted{stroke-dasharray:2;}#chatgpt-mermaid-\_r_144\_ .marker{fill:rgb(175, 175, 175);stroke:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_144\_ .marker.cross{stroke:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_144\_ svg{font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";font-size:16px;}#chatgpt-mermaid-\_r_144\_ p{margin:0;}#chatgpt-mermaid-\_r_144\_ .label{font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";color:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_144\_ .cluster-label text{fill:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_144\_ .cluster-label span{color:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_144\_ .cluster-label span p{background-color:transparent;}#chatgpt-mermaid-\_r_144\_ .label text,#chatgpt-mermaid-\_r_144\_ span{fill:rgb(237, 237, 237);color:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_144\_ .node rect,#chatgpt-mermaid-\_r_144\_ .node circle,#chatgpt-mermaid-\_r_144\_ .node ellipse,#chatgpt-mermaid-\_r_144\_ .node polygon,#chatgpt-mermaid-\_r_144\_ .node path{fill:rgb(19, 33, 54);stroke:rgb(31, 78, 148);stroke-width:1px;}#chatgpt-mermaid-\_r_144\_ .rough-node .label text,#chatgpt-mermaid-\_r_144\_ .node .label text,#chatgpt-mermaid-\_r_144\_ .image-shape .label,#chatgpt-mermaid-\_r_144\_ .icon-shape .label{text-anchor:middle;}#chatgpt-mermaid-\_r_144\_ .node .katex path{fill:#000;stroke:#000;stroke-width:1px;}#chatgpt-mermaid-\_r_144\_ .rough-node .label,#chatgpt-mermaid-\_r_144\_ .node .label,#chatgpt-mermaid-\_r_144\_ .image-shape .label,#chatgpt-mermaid-\_r_144\_ .icon-shape .label{text-align:center;}#chatgpt-mermaid-\_r_144\_ .node.clickable{cursor:pointer;}#chatgpt-mermaid-\_r_144\_ .root .anchor path{fill:rgb(175, 175, 175)!important;stroke-width:0;stroke:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_144\_ .arrowheadPath{fill:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_144\_ .edgePath .path{stroke:rgb(175, 175, 175);stroke-width:1px;}#chatgpt-mermaid-\_r_144\_ .flowchart-link{stroke:rgb(175, 175, 175);fill:none;}#chatgpt-mermaid-\_r_144\_ .edgeLabel{background-color:rgb(14, 14, 14);text-align:center;}#chatgpt-mermaid-\_r_144\_ .edgeLabel p{background-color:rgb(14, 14, 14);}#chatgpt-mermaid-\_r_144\_ .edgeLabel rect{opacity:0.5;background-color:rgb(14, 14, 14);fill:rgb(14, 14, 14);}#chatgpt-mermaid-\_r_144\_ .labelBkg{background-color:rgba(14, 14, 14, 0.5);}#chatgpt-mermaid-\_r_144\_ .cluster rect{fill:rgb(48, 48, 48);stroke:rgba(255, 255, 255, 0.15);stroke-width:1px;}#chatgpt-mermaid-\_r_144\_ .cluster text{fill:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_144\_ .cluster span{color:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_144\_ div.mermaidTooltip{position:absolute;text-align:center;max-width:200px;padding:2px;font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";font-size:12px;background:rgb(48, 48, 48);border:1px solid rgba(255, 255, 255, 0.15);border-radius:2px;pointer-events:none;z-index:100;}#chatgpt-mermaid-\_r_144\_ .flowchartTitleText{text-anchor:middle;font-size:18px;fill:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_144\_ rect.text{fill:none;stroke-width:0;}#chatgpt-mermaid-\_r_144\_ .icon-shape,#chatgpt-mermaid-\_r_144\_ .image-shape{background-color:rgb(14, 14, 14);text-align:center;}#chatgpt-mermaid-\_r_144\_ .icon-shape p,#chatgpt-mermaid-\_r_144\_ .image-shape p{background-color:rgb(14, 14, 14);padding:2px;}#chatgpt-mermaid-\_r_144\_ .icon-shape .label rect,#chatgpt-mermaid-\_r_144\_ .image-shape .label rect{opacity:0.5;background-color:rgb(14, 14, 14);fill:rgb(14, 14, 14);}#chatgpt-mermaid-\_r_144\_ .label-icon{display:inline-block;height:1em;overflow:visible;vertical-align:-0.125em;}#chatgpt-mermaid-\_r_144\_ .node .label-icon path{fill:currentColor;stroke:revert;stroke-width:revert;}#chatgpt-mermaid-\_r_144\_ .node .neo-node{stroke:rgb(31, 78, 148);}#chatgpt-mermaid-\_r_144\_ [data-look="neo"].node rect,#chatgpt-mermaid-\_r_144\_ [data-look="neo"].cluster rect,#chatgpt-mermaid-\_r_144\_ [data-look="neo"].node polygon{stroke:url(#chatgpt-mermaid-\_r_144\_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_144\_ [data-look="neo"].swimlane.cluster rect{filter:none;}#chatgpt-mermaid-\_r_144\_ [data-look="neo"].node path{stroke:url(#chatgpt-mermaid-\_r_144\_-gradient);stroke-width:1px;}#chatgpt-mermaid-\_r_144\_ [data-look="neo"].node .outer-path{filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_144\_ [data-look="neo"].node .neo-line path{stroke:rgb(31, 78, 148);filter:none;}#chatgpt-mermaid-\_r_144\_ [data-look="neo"].node circle{stroke:url(#chatgpt-mermaid-\_r_144\_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_144\_ [data-look="neo"].node circle .state-start{fill:#000000;}#chatgpt-mermaid-\_r_144\_ [data-look="neo"].icon-shape .icon{fill:url(#chatgpt-mermaid-\_r_144\_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_144\_ [data-look="neo"].icon-shape .icon-neo path{stroke:url(#chatgpt-mermaid-\_r_144\_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_144\_ .node text{font-size:14px;font-weight:600;letter-spacing:normal;fill:rgb(153, 206, 255);}#chatgpt-mermaid-\_r_144\_ .edgeLabels text{font-size:13px;font-weight:600;letter-spacing:-0.08px;fill:rgb(153, 206, 255);}#chatgpt-mermaid-\_r_144\_ .node tspan[font-weight="normal"],#chatgpt-mermaid-\_r_144\_ .edgeLabels tspan[font-weight="normal"]{font-weight:600;}#chatgpt-mermaid-\_r_144\_ .edgeLabel .label rect{opacity:1;rx:13px;ry:13px;fill:rgb(0, 14, 26);stroke:rgb(26, 62, 95);stroke-width:1px;}#chatgpt-mermaid-\_r_144\_ .node rect,#chatgpt-mermaid-\_r_144\_ .node circle,#chatgpt-mermaid-\_r_144\_ .node ellipse,#chatgpt-mermaid-\_r_144\_ .node polygon,#chatgpt-mermaid-\_r_144\_ .node path{fill:rgb(0, 40, 77);stroke:rgba(255, 255, 255, 0.1);stroke-width:1px;}#chatgpt-mermaid-\_r_144\_ .node rect{rx:16px;ry:16px;}#chatgpt-mermaid-\_r_144\_ .mermaid-decision .label-container{fill:rgb(0, 14, 26);stroke:rgb(26, 62, 95);stroke-dasharray:2,2;}#chatgpt-mermaid-\_r_144\_ .edgePaths .flowchart-link{stroke:rgb(175, 175, 175);stroke-width:1px;stroke-linecap:round;stroke-linejoin:round;}#chatgpt-mermaid-\_r_144\_ .marker{fill:rgb(175, 175, 175);stroke:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_144\_ :root{--mermaid-font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";}原始高精度 Mesh原生 Mesh Kernel多尺度空间索引统一三维查询工具视觉观测：深度、拓片、法线、贴图几何观测：拓扑、截面、距离、曲率Qwen4-35B-A3B Agent下一步调查计划持久化空间记忆候选假说与文献检索确定性证据校验结构化调查结果下游修复模型

采用单 Agent 架构，不引入多个相互通信的 LLM Agent。规划、识读、复核均由同一个 Qwen4 完成，几何计算与状态校验交给确定性程序。

### **职责划分**

| 模块                | 职责                   |
| ----------------- | -------------------- |
| Qwen4             | 决定看哪里、提出假说、选择工具、语义分析 |
| Mesh Kernel       | 精确计算几何、投影、可见性、表面属性   |
| Scheduler         | 管理预算、执行合法动作、并行或批量取证  |
| Scene Memory      | 持久记录空间对象及其全部证据       |
| Evidence Verifier | 校验证据是否存在、是否冲突、是否足够   |
| Retrieval         | 检索碑文、异文、平行文本         |
| Repair Compiler   | 将结论转换为下游修复任务         |

**模型负责判断需要什么信息，程序负责保证信息是真的。**

## **5. P0：立即接入 Qwen4，建立可靠基线**

### **5.1 首先修正现有 Adapter**

当前 `stele3d/adapter.py` 中存在值得优先修改的设置：

```
"temperature": self.temperature,"max_tokens": self.output_tokens,"chat_template_kwargs": {    "enable_thinking": False}
```

这会直接关闭 Qwen4 的 Thinking 能力。旧模型上可能有利于降低延迟，但对于主动规划、复杂复核和工具组合，不应继续全局关闭。

Qwen4 原生支持 `off`、`low`、`high`、`xhigh` 四档推理强度，官方也明确指出：多轮 Agent 中降低单轮推理开销，可能因为更多错误和重试而增加总耗时。

[image](https://www.google.com/s2/favicons?domain=https://huggingface.co\&sz=32)

Qwen/Qwen4-35B-A3B at main



建议实现可配置的 Reasoning Router：

| 任务        | Thinking     | 建议输出预算    |
| --------- | ------------ | --------- |
| 常规字符识读    | off / low    | 512–2048  |
| 简单 ROI 查询 | off / low    | 256–768   |
| 多步调查规划    | low / high   | 1024–4096 |
| 残字辨别      | high         | 2048–4096 |
| 几何与文献证据冲突 | high / xhigh | 4096–8192 |
| 最终综合报告    | high         | 4096–8192 |

这些是首轮搜索范围，不是已经确认的最优参数。

另外必须检查 FreeToken 的 Qwen4 模板兼容性。Qwen4 的特殊 token、Thinking 和 Tool Parser 与 Qwen3.x 存在差异，不能直接假设旧解析器完全兼容。

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub



### **5.2 接口验收**

正式运行 Agent 前，建立独立的 `scripts/probe_qwen4.py`，自动测试：

| 测试               | 验收要求              |
| ---------------- | ----------------- |
| 单图输入             | 正确读取真实图片          |
| 多图输入             | 正确区分图 A、B、C       |
| 图像顺序             | 调换图片顺序后，回答相应改变    |
| JSON Action      | 返回合法 JSON         |
| Native Tool Call | 工具名称、参数类型正确       |
| Tool Result      | 能根据工具返回决定下一步      |
| Thinking         | 四种强度实际生效          |
| 长上下文             | 16K、32K 下仍可正确使用证据 |
| Prefix Cache     | 验证重复上下文是否真正命中     |
| 投机解码             | 不改变任务质量及工具解析行为    |

先验证 JSON Action，再验证 Native Tool Call。不要在尚未证明接口可靠时，同时调试复杂 Agent。

### **5.3 使用现有框架跑第一轮**

以下命令使用仓库目前已有的 CLI 参数，假定服务监听 8080，实际模型 ID 通过 API 获取。

```
cd /root/Workspace/3D-Lookup

pip install -e .

export ENDPOINT=http://127.0.0.1:8080/v1

# 如果服务启用了认证，先在环境中设置 STELE_API_KEY
MODEL=$(curl -fsS \
    -H "Authorization: Bearer ${STELE_API_KEY:-EMPTY}" \
    "$ENDPOINT/models" | python -c \
    'import sys,json;print(json.load(sys.stdin)["data"][0]["id"])')

python -m unittest discover -s tests -v

stele3d synthetic \
    --seed 172307 \
    --rows 4 --cols 4 --grid 480 \
    --challenge-curved \
    --out data/synthetic/qwen4_01 \
    --gt-out data/eval_private/qwen4_01

for DIRECTOR in bounded legacy; do
    stele3d run \
        --mesh data/synthetic/qwen4_01/input.ply \
        --unit mm \
        --endpoint "$ENDPOINT" \
        --model "$MODEL" \
        --model-revision qwen4-local-v1 \
        --director "$DIRECTOR" \
        --tiles 1 \
        --max-calls 80 \
        --max-images-turn 4 \
        --max-pixels 24000000 \
        --no-text-retrieval \
        --out "runs/qwen4_$DIRECTOR"

    stele3d evaluate \
        --run "runs/qwen4_$DIRECTOR" \
        --gt data/eval_private/qwen4_01/gt.json
done
```

首轮最重要的不是准确率本身，而是回答：

**Qwen4 是否已经足够强，能够自主执行此前必须由 B6 Director 强制安排的工作？**

## **6. P1：重构原生 Mesh 工具系统**

### **6.1 从图像坐标查询升级为三维空间查询**

目前 `inspect` 主要使用 `view_id + bbox_1000`，这是典型的二维视觉 Agent 接口。

保留该接口，但新增三维空间索引与原生区域对象：

```
Region
 ├── region_id
 ├── mesh_hash
 ├── local_coordinate_frame
 ├── world_bbox
 ├── oriented_bbox
 ├── source_face_ids
 ├── parent_region
 ├── child_regions
 └── evidence_ids
```

Agent 可以直接操作空间区域，而不是每次依赖当前图片的二维坐标。

例如，模型发现一个字符后，可以要求：

> 获取该字符所在表面的全部局部几何，沿疑似笔画方向延伸查询 2 mm，并测量断口两侧的刻槽。

宿主负责具体坐标变换与三角面定位。未知物理单位时，不允许输出毫米级结论。

### **6.2 建设完整工具集合**

| 工具                  | 功能                  | 优先级     |
| ------------------- | ------------------- | ------- |
| `inspect`           | 从真实 Mesh 重渲染指定区域    | 已有，保留   |
| `profile`           | 精确截面测量              | 已有，增强   |
| `suggest_views`     | 候选视角排序              | 已有，增强   |
| `query_region`      | 获取指定原生三维区域          | P0      |
| `query_surface`     | 返回表面法线、曲率、粗糙度、采样密度  | P0      |
| `query_topology`    | 邻接关系、连通分量、边界、孔洞     | P0      |
| `measure_relief`    | 局部基面、刻深、刻槽宽度        | P0      |
| `query_visibility`  | 检查遮挡、重叠层及有效几何       | P0      |
| `trace_stroke`      | 沿候选笔画追踪沟槽连续性        | P1      |
| `compare_regions`   | 对比同碑字符或相似局部         | P1      |
| `verify_hypothesis` | 对指定候选执行几何反证         | P1      |
| `execute_plan`      | 执行有界、可组合的几何查询计划     | P1      |
| `query_mesh_tokens` | 返回原生 Mesh embedding | P2，研究阶段 |

每个工具必须返回四类信息：计算结果、物理单位、原始几何绑定、结果有效性与不确定性。不能仅返回一段自然语言描述。

### **6.3 借鉴 S-Agent：几何信息语义化**

原始数值对 LLM 不一定有用。建议同时输出数值和确定性解释。

例如以下是一个模拟的刻槽检测结果：

```
{
  "region_id": "glyph_032",
  "groove_depth_mm": 0.48,
  "groove_width_mm": 1.26,
  "continuity_ratio": 0.91,
  "direction_deg": 87.4,
  "native_face_count": 1821,
  "readout": "检测到一条近竖直、连续性较高的凹槽",
  "interpretation_limit": "尚不能区分人工刻槽与自然裂纹",
  "evidence_id": "geo_0142"
}
```

尤其重要的是：**几何事实、语义解释和损伤成因必须分开。**

### **6.4 借鉴 SpatialClaw：允许组合工具**

单独调用工具的接口表达能力存在上限。建议对比两种执行方式：

| 方式                  | 实现               |
| ------------------- | ---------------- |
| Structured Tools    | 每次一个标准 JSON 工具调用 |
| Compositional Tools | 一次提交多个相互依赖的查询操作  |

例如：

```
patch = mesh.region("glyph_032")surface = patch.fit_reference_surface()grooves = patch.trace_grooves(surface)profiles = grooves.sample_cross_sections(n=8)show(grooves.overlay())return_result(profiles.summary())
```

优先实现受限的组合查询 DSL；随后再尝试隔离的 Python Kernel。

如果启用模型生成 Python，必须在无网络、非 root、原始 Mesh 只读、无宿主密钥、带 CPU/RAM/执行时间限制的沙箱中运行。不能直接让 Agent 操作当前 root 容器。

## **7. P1：持久化空间记忆**

这是目前最值得优先改进的 Agent 部件之一。

现有 SQLite Ledger 应继续作为事实来源，但需要在其上建立面向模型查询的 **Scene Memory**。

\#chatgpt-mermaid-\_r_15h\_{font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";font-size:16px;fill:rgb(237, 237, 237);}@keyframes edge-animation-frame{from{stroke-dashoffset:0;}}@keyframes dash{to{stroke-dashoffset:0;}}#chatgpt-mermaid-\_r_15h\_ .edge-animation-slow{stroke-dasharray:9,5!important;stroke-dashoffset:900;animation:dash 50s linear infinite;stroke-linecap:round;}#chatgpt-mermaid-\_r_15h\_ .edge-animation-fast{stroke-dasharray:9,5!important;stroke-dashoffset:900;animation:dash 20s linear infinite;stroke-linecap:round;}#chatgpt-mermaid-\_r_15h\_ .error-icon{fill:rgb(48, 48, 48);}#chatgpt-mermaid-\_r_15h\_ .error-text{fill:rgb(237, 237, 237);stroke:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_15h\_ .edge-thickness-normal{stroke-width:1px;}#chatgpt-mermaid-\_r_15h\_ .edge-thickness-thick{stroke-width:3.5px;}#chatgpt-mermaid-\_r_15h\_ .edge-pattern-solid{stroke-dasharray:0;}#chatgpt-mermaid-\_r_15h\_ .edge-thickness-invisible{stroke-width:0;fill:none;}#chatgpt-mermaid-\_r_15h\_ .edge-pattern-dashed{stroke-dasharray:3;}#chatgpt-mermaid-\_r_15h\_ .edge-pattern-dotted{stroke-dasharray:2;}#chatgpt-mermaid-\_r_15h\_ .marker{fill:rgb(175, 175, 175);stroke:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_15h\_ .marker.cross{stroke:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_15h\_ svg{font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";font-size:16px;}#chatgpt-mermaid-\_r_15h\_ p{margin:0;}#chatgpt-mermaid-\_r_15h\_ .label{font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";color:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_15h\_ .cluster-label text{fill:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_15h\_ .cluster-label span{color:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_15h\_ .cluster-label span p{background-color:transparent;}#chatgpt-mermaid-\_r_15h\_ .label text,#chatgpt-mermaid-\_r_15h\_ span{fill:rgb(237, 237, 237);color:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_15h\_ .node rect,#chatgpt-mermaid-\_r_15h\_ .node circle,#chatgpt-mermaid-\_r_15h\_ .node ellipse,#chatgpt-mermaid-\_r_15h\_ .node polygon,#chatgpt-mermaid-\_r_15h\_ .node path{fill:rgb(19, 33, 54);stroke:rgb(31, 78, 148);stroke-width:1px;}#chatgpt-mermaid-\_r_15h\_ .rough-node .label text,#chatgpt-mermaid-\_r_15h\_ .node .label text,#chatgpt-mermaid-\_r_15h\_ .image-shape .label,#chatgpt-mermaid-\_r_15h\_ .icon-shape .label{text-anchor:middle;}#chatgpt-mermaid-\_r_15h\_ .node .katex path{fill:#000;stroke:#000;stroke-width:1px;}#chatgpt-mermaid-\_r_15h\_ .rough-node .label,#chatgpt-mermaid-\_r_15h\_ .node .label,#chatgpt-mermaid-\_r_15h\_ .image-shape .label,#chatgpt-mermaid-\_r_15h\_ .icon-shape .label{text-align:center;}#chatgpt-mermaid-\_r_15h\_ .node.clickable{cursor:pointer;}#chatgpt-mermaid-\_r_15h\_ .root .anchor path{fill:rgb(175, 175, 175)!important;stroke-width:0;stroke:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_15h\_ .arrowheadPath{fill:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_15h\_ .edgePath .path{stroke:rgb(175, 175, 175);stroke-width:1px;}#chatgpt-mermaid-\_r_15h\_ .flowchart-link{stroke:rgb(175, 175, 175);fill:none;}#chatgpt-mermaid-\_r_15h\_ .edgeLabel{background-color:rgb(14, 14, 14);text-align:center;}#chatgpt-mermaid-\_r_15h\_ .edgeLabel p{background-color:rgb(14, 14, 14);}#chatgpt-mermaid-\_r_15h\_ .edgeLabel rect{opacity:0.5;background-color:rgb(14, 14, 14);fill:rgb(14, 14, 14);}#chatgpt-mermaid-\_r_15h\_ .labelBkg{background-color:rgba(14, 14, 14, 0.5);}#chatgpt-mermaid-\_r_15h\_ .cluster rect{fill:rgb(48, 48, 48);stroke:rgba(255, 255, 255, 0.15);stroke-width:1px;}#chatgpt-mermaid-\_r_15h\_ .cluster text{fill:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_15h\_ .cluster span{color:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_15h\_ div.mermaidTooltip{position:absolute;text-align:center;max-width:200px;padding:2px;font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";font-size:12px;background:rgb(48, 48, 48);border:1px solid rgba(255, 255, 255, 0.15);border-radius:2px;pointer-events:none;z-index:100;}#chatgpt-mermaid-\_r_15h\_ .flowchartTitleText{text-anchor:middle;font-size:18px;fill:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_15h\_ rect.text{fill:none;stroke-width:0;}#chatgpt-mermaid-\_r_15h\_ .icon-shape,#chatgpt-mermaid-\_r_15h\_ .image-shape{background-color:rgb(14, 14, 14);text-align:center;}#chatgpt-mermaid-\_r_15h\_ .icon-shape p,#chatgpt-mermaid-\_r_15h\_ .image-shape p{background-color:rgb(14, 14, 14);padding:2px;}#chatgpt-mermaid-\_r_15h\_ .icon-shape .label rect,#chatgpt-mermaid-\_r_15h\_ .image-shape .label rect{opacity:0.5;background-color:rgb(14, 14, 14);fill:rgb(14, 14, 14);}#chatgpt-mermaid-\_r_15h\_ .label-icon{display:inline-block;height:1em;overflow:visible;vertical-align:-0.125em;}#chatgpt-mermaid-\_r_15h\_ .node .label-icon path{fill:currentColor;stroke:revert;stroke-width:revert;}#chatgpt-mermaid-\_r_15h\_ .node .neo-node{stroke:rgb(31, 78, 148);}#chatgpt-mermaid-\_r_15h\_ [data-look="neo"].node rect,#chatgpt-mermaid-\_r_15h\_ [data-look="neo"].cluster rect,#chatgpt-mermaid-\_r_15h\_ [data-look="neo"].node polygon{stroke:url(#chatgpt-mermaid-\_r_15h\_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_15h\_ [data-look="neo"].swimlane.cluster rect{filter:none;}#chatgpt-mermaid-\_r_15h\_ [data-look="neo"].node path{stroke:url(#chatgpt-mermaid-\_r_15h\_-gradient);stroke-width:1px;}#chatgpt-mermaid-\_r_15h\_ [data-look="neo"].node .outer-path{filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_15h\_ [data-look="neo"].node .neo-line path{stroke:rgb(31, 78, 148);filter:none;}#chatgpt-mermaid-\_r_15h\_ [data-look="neo"].node circle{stroke:url(#chatgpt-mermaid-\_r_15h\_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_15h\_ [data-look="neo"].node circle .state-start{fill:#000000;}#chatgpt-mermaid-\_r_15h\_ [data-look="neo"].icon-shape .icon{fill:url(#chatgpt-mermaid-\_r_15h\_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_15h\_ [data-look="neo"].icon-shape .icon-neo path{stroke:url(#chatgpt-mermaid-\_r_15h\_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_15h\_ .node text{font-size:14px;font-weight:600;letter-spacing:normal;fill:rgb(153, 206, 255);}#chatgpt-mermaid-\_r_15h\_ .edgeLabels text{font-size:13px;font-weight:600;letter-spacing:-0.08px;fill:rgb(153, 206, 255);}#chatgpt-mermaid-\_r_15h\_ .node tspan[font-weight="normal"],#chatgpt-mermaid-\_r_15h\_ .edgeLabels tspan[font-weight="normal"]{font-weight:600;}#chatgpt-mermaid-\_r_15h\_ .edgeLabel .label rect{opacity:1;rx:13px;ry:13px;fill:rgb(0, 14, 26);stroke:rgb(26, 62, 95);stroke-width:1px;}#chatgpt-mermaid-\_r_15h\_ .node rect,#chatgpt-mermaid-\_r_15h\_ .node circle,#chatgpt-mermaid-\_r_15h\_ .node ellipse,#chatgpt-mermaid-\_r_15h\_ .node polygon,#chatgpt-mermaid-\_r_15h\_ .node path{fill:rgb(0, 40, 77);stroke:rgba(255, 255, 255, 0.1);stroke-width:1px;}#chatgpt-mermaid-\_r_15h\_ .node rect{rx:16px;ry:16px;}#chatgpt-mermaid-\_r_15h\_ .mermaid-decision .label-container{fill:rgb(0, 14, 26);stroke:rgb(26, 62, 95);stroke-dasharray:2,2;}#chatgpt-mermaid-\_r_15h\_ .edgePaths .flowchart-link{stroke:rgb(175, 175, 175);stroke-width:1px;stroke-linecap:round;stroke-linejoin:round;}#chatgpt-mermaid-\_r_15h\_ .marker{fill:rgb(175, 175, 175);stroke:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_15h\_ :root{--mermaid-font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";}Asset：整碑Surface：正面、背面、侧面Region：局部区域Glyph：字符Damage：损伤Stroke：笔画Hypothesis：候选文字Evidence：图像、几何、截面Source：释文与异本

对任意字符，Agent 都应该可以查询其三维位置、此前观察、候选文字、冲突证据及尚未解决的问题。

记忆划分为：

| 类型                | 内容            | 存储           |
| ----------------- | ------------- | ------------ |
| Working Memory    | 当前任务、局部假说     | LLM 上下文      |
| Spatial Memory    | 区域关系、字符、损伤、坐标 | SQLite       |
| Evidence Memory   | 原始图像、深度、面片、截面 | RAM＋磁盘       |
| Semantic Memory   | 释文、异本、历史背景    | 本地语料索引       |
| Trajectory Memory | 全部调用、响应、决策、错误 | JSONL＋SQLite |

**不应把完整的历史对话作为 Agent 的唯一记忆。** 250GB RAM 可以缓存全部调查材料，而 Qwen4 每轮只获取与当前决策有关的信息。

## **8. P1：主动取证策略——最重要的算法研究**

现有系统的主要目标还是调查覆盖，而新系统应改为**最大化任务相关的信息增益**。

### **8.1 从遍历式 Agent 变为假说驱动 Agent**

假设模型观察到一个残损字符，存在「張」「弘」两个候选。

普通 Agent 会继续放大整字、改变光照、重新识读。

更合理的 Agent 应首先分析两个候选在哪些笔画上存在区别，然后只调查能够排除其中一个候选的局部区域。

其循环为：

\#chatgpt-mermaid-\_r_162\_{font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";font-size:16px;fill:rgb(237, 237, 237);}@keyframes edge-animation-frame{from{stroke-dashoffset:0;}}@keyframes dash{to{stroke-dashoffset:0;}}#chatgpt-mermaid-\_r_162\_ .edge-animation-slow{stroke-dasharray:9,5!important;stroke-dashoffset:900;animation:dash 50s linear infinite;stroke-linecap:round;}#chatgpt-mermaid-\_r_162\_ .edge-animation-fast{stroke-dasharray:9,5!important;stroke-dashoffset:900;animation:dash 20s linear infinite;stroke-linecap:round;}#chatgpt-mermaid-\_r_162\_ .error-icon{fill:rgb(48, 48, 48);}#chatgpt-mermaid-\_r_162\_ .error-text{fill:rgb(237, 237, 237);stroke:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_162\_ .edge-thickness-normal{stroke-width:1px;}#chatgpt-mermaid-\_r_162\_ .edge-thickness-thick{stroke-width:3.5px;}#chatgpt-mermaid-\_r_162\_ .edge-pattern-solid{stroke-dasharray:0;}#chatgpt-mermaid-\_r_162\_ .edge-thickness-invisible{stroke-width:0;fill:none;}#chatgpt-mermaid-\_r_162\_ .edge-pattern-dashed{stroke-dasharray:3;}#chatgpt-mermaid-\_r_162\_ .edge-pattern-dotted{stroke-dasharray:2;}#chatgpt-mermaid-\_r_162\_ .marker{fill:rgb(175, 175, 175);stroke:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_162\_ .marker.cross{stroke:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_162\_ svg{font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";font-size:16px;}#chatgpt-mermaid-\_r_162\_ p{margin:0;}#chatgpt-mermaid-\_r_162\_ .label{font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";color:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_162\_ .cluster-label text{fill:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_162\_ .cluster-label span{color:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_162\_ .cluster-label span p{background-color:transparent;}#chatgpt-mermaid-\_r_162\_ .label text,#chatgpt-mermaid-\_r_162\_ span{fill:rgb(237, 237, 237);color:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_162\_ .node rect,#chatgpt-mermaid-\_r_162\_ .node circle,#chatgpt-mermaid-\_r_162\_ .node ellipse,#chatgpt-mermaid-\_r_162\_ .node polygon,#chatgpt-mermaid-\_r_162\_ .node path{fill:rgb(19, 33, 54);stroke:rgb(31, 78, 148);stroke-width:1px;}#chatgpt-mermaid-\_r_162\_ .rough-node .label text,#chatgpt-mermaid-\_r_162\_ .node .label text,#chatgpt-mermaid-\_r_162\_ .image-shape .label,#chatgpt-mermaid-\_r_162\_ .icon-shape .label{text-anchor:middle;}#chatgpt-mermaid-\_r_162\_ .node .katex path{fill:#000;stroke:#000;stroke-width:1px;}#chatgpt-mermaid-\_r_162\_ .rough-node .label,#chatgpt-mermaid-\_r_162\_ .node .label,#chatgpt-mermaid-\_r_162\_ .image-shape .label,#chatgpt-mermaid-\_r_162\_ .icon-shape .label{text-align:center;}#chatgpt-mermaid-\_r_162\_ .node.clickable{cursor:pointer;}#chatgpt-mermaid-\_r_162\_ .root .anchor path{fill:rgb(175, 175, 175)!important;stroke-width:0;stroke:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_162\_ .arrowheadPath{fill:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_162\_ .edgePath .path{stroke:rgb(175, 175, 175);stroke-width:1px;}#chatgpt-mermaid-\_r_162\_ .flowchart-link{stroke:rgb(175, 175, 175);fill:none;}#chatgpt-mermaid-\_r_162\_ .edgeLabel{background-color:rgb(14, 14, 14);text-align:center;}#chatgpt-mermaid-\_r_162\_ .edgeLabel p{background-color:rgb(14, 14, 14);}#chatgpt-mermaid-\_r_162\_ .edgeLabel rect{opacity:0.5;background-color:rgb(14, 14, 14);fill:rgb(14, 14, 14);}#chatgpt-mermaid-\_r_162\_ .labelBkg{background-color:rgba(14, 14, 14, 0.5);}#chatgpt-mermaid-\_r_162\_ .cluster rect{fill:rgb(48, 48, 48);stroke:rgba(255, 255, 255, 0.15);stroke-width:1px;}#chatgpt-mermaid-\_r_162\_ .cluster text{fill:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_162\_ .cluster span{color:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_162\_ div.mermaidTooltip{position:absolute;text-align:center;max-width:200px;padding:2px;font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";font-size:12px;background:rgb(48, 48, 48);border:1px solid rgba(255, 255, 255, 0.15);border-radius:2px;pointer-events:none;z-index:100;}#chatgpt-mermaid-\_r_162\_ .flowchartTitleText{text-anchor:middle;font-size:18px;fill:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_162\_ rect.text{fill:none;stroke-width:0;}#chatgpt-mermaid-\_r_162\_ .icon-shape,#chatgpt-mermaid-\_r_162\_ .image-shape{background-color:rgb(14, 14, 14);text-align:center;}#chatgpt-mermaid-\_r_162\_ .icon-shape p,#chatgpt-mermaid-\_r_162\_ .image-shape p{background-color:rgb(14, 14, 14);padding:2px;}#chatgpt-mermaid-\_r_162\_ .icon-shape .label rect,#chatgpt-mermaid-\_r_162\_ .image-shape .label rect{opacity:0.5;background-color:rgb(14, 14, 14);fill:rgb(14, 14, 14);}#chatgpt-mermaid-\_r_162\_ .label-icon{display:inline-block;height:1em;overflow:visible;vertical-align:-0.125em;}#chatgpt-mermaid-\_r_162\_ .node .label-icon path{fill:currentColor;stroke:revert;stroke-width:revert;}#chatgpt-mermaid-\_r_162\_ .node .neo-node{stroke:rgb(31, 78, 148);}#chatgpt-mermaid-\_r_162\_ [data-look="neo"].node rect,#chatgpt-mermaid-\_r_162\_ [data-look="neo"].cluster rect,#chatgpt-mermaid-\_r_162\_ [data-look="neo"].node polygon{stroke:url(#chatgpt-mermaid-\_r_162\_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_162\_ [data-look="neo"].swimlane.cluster rect{filter:none;}#chatgpt-mermaid-\_r_162\_ [data-look="neo"].node path{stroke:url(#chatgpt-mermaid-\_r_162\_-gradient);stroke-width:1px;}#chatgpt-mermaid-\_r_162\_ [data-look="neo"].node .outer-path{filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_162\_ [data-look="neo"].node .neo-line path{stroke:rgb(31, 78, 148);filter:none;}#chatgpt-mermaid-\_r_162\_ [data-look="neo"].node circle{stroke:url(#chatgpt-mermaid-\_r_162\_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_162\_ [data-look="neo"].node circle .state-start{fill:#000000;}#chatgpt-mermaid-\_r_162\_ [data-look="neo"].icon-shape .icon{fill:url(#chatgpt-mermaid-\_r_162\_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_162\_ [data-look="neo"].icon-shape .icon-neo path{stroke:url(#chatgpt-mermaid-\_r_162\_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_162\_ .node text{font-size:14px;font-weight:600;letter-spacing:normal;fill:rgb(153, 206, 255);}#chatgpt-mermaid-\_r_162\_ .edgeLabels text{font-size:13px;font-weight:600;letter-spacing:-0.08px;fill:rgb(153, 206, 255);}#chatgpt-mermaid-\_r_162\_ .node tspan[font-weight="normal"],#chatgpt-mermaid-\_r_162\_ .edgeLabels tspan[font-weight="normal"]{font-weight:600;}#chatgpt-mermaid-\_r_162\_ .edgeLabel .label rect{opacity:1;rx:13px;ry:13px;fill:rgb(0, 14, 26);stroke:rgb(26, 62, 95);stroke-width:1px;}#chatgpt-mermaid-\_r_162\_ .node rect,#chatgpt-mermaid-\_r_162\_ .node circle,#chatgpt-mermaid-\_r_162\_ .node ellipse,#chatgpt-mermaid-\_r_162\_ .node polygon,#chatgpt-mermaid-\_r_162\_ .node path{fill:rgb(0, 40, 77);stroke:rgba(255, 255, 255, 0.1);stroke-width:1px;}#chatgpt-mermaid-\_r_162\_ .node rect{rx:16px;ry:16px;}#chatgpt-mermaid-\_r_162\_ .mermaid-decision .label-container{fill:rgb(0, 14, 26);stroke:rgb(26, 62, 95);stroke-dasharray:2,2;}#chatgpt-mermaid-\_r_162\_ .edgePaths .flowchart-link{stroke:rgb(175, 175, 175);stroke-width:1px;stroke-linecap:round;stroke-linejoin:round;}#chatgpt-mermaid-\_r_162\_ .marker{fill:rgb(175, 175, 175);stroke:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_162\_ :root{--mermaid-font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";}当前证据提出候选假说寻找候选之间的关键差异选择最有区分力的查询读取原生 Mesh验证或排除假说证据足够？提交结论否是

这也是现有碑刻假说验证模块应当扩展到通用 Agent 的机制。

### **8.2 查询动作的选择目标**

理想情况下：

\\[ a_t^\*=\arg\max_a \frac{ R(s_t)-\mathbb E[R(s\_{t+1})\mid a] }{ C(a) } \\]

其中：

- \\(R(s_t)\\)：当前证据下的决策风险。
- \\(C(a)\\)：查询所需的模型 token、计算时间与图像预算。
- 分子：该动作预期减少的决策风险。

在没有校准概率之前，不直接使用模型自报置信度计算期望值，而先实现可解释的启发式排序。

| 当前问题     | 优先动作                   |
| -------- | ---------------------- |
| 字符太小     | 从原始 Mesh 高分辨率重渲染       |
| 近形字混淆    | 查询差异笔画所在 ROI           |
| 笔画被遮挡    | 查询可见性，切换视角             |
| 刻痕与颜色混淆  | 对比贴图与纯几何               |
| 裂纹与笔画混淆  | 测量截面、延伸方向、分支拓扑         |
| 凹槽是否真实存在 | 查询原生三角面与局部基面           |
| 字符完全磨平   | 停止无效观察，转为文献假说          |
| 扫描分辨率不足  | 标记 `insufficient_mesh` |

### **8.3 停止策略**

必须专门优化 Agent 的停止能力，而不是简单设置最大调用次数。

区分以下终态：

| 状态                  | 含义             |
| ------------------- | -------------- |
| `resolved`          | 获得充分证据         |
| `falsified`         | 候选被物理证据排除      |
| `ambiguous`         | 存在多个无法区分的候选    |
| `insufficient_mesh` | 原始 Mesh 缺乏必要细节 |
| `unobserved`        | 尚未调查           |
| `budget_exhausted`  | 预算耗尽           |

如果原始扫描数据本身不存在某些几何信息，增加观察次数不能恢复这些信息。此时弃答才是正确动作。

## **9. P1：视觉感知专项优化**

Qwen4 的视觉能力必须单独进行系统标定，不能认为更强的语言推理自然带来更好的碑刻识读。

### **9.1 渲染模态消融**

在完全相同的原始 Mesh ROI 上比较：

| 编号 | 观测方式     |
| -- | -------- |
| V0 | 原始材质 RGB |
| V1 | 普通灰度渲染   |
| V2 | 原始深度图    |
| V3 | 局部去趋势深度图 |
| V4 | 法线图      |
| V5 | 数字拓片     |
| V6 | 多方向掠射光   |
| V7 | 曲率图      |
| V8 | 多尺度残差深度  |
| V9 | 最优模态组合   |

特别关注 V3、V5、V8。

对于极浅的碑刻笔画，全局深度容易被石碑整体弯曲和表面起伏淹没。应该在多个尺度下估计参考曲面：

\\[ h\_{\sigma}(x,y) = z(x,y)-\operatorname{Smooth}\_{\sigma}(z)(x,y) \\]

同时保存原始深度，防止高通滤波将裂纹、噪声或去趋势伪影错误解释为笔画。

### **9.2 动态视觉分辨率**

不要始终发送高分辨率图像。

| 层级     | 建议初始分辨率      |
| ------ | ------------ |
| 整碑概览   | 384–768      |
| 局部碑文区域 | 512–1024     |
| 单字识读   | 256–512      |
| 复杂字及残字 | 512–768      |
| 笔画取证   | 依据原始几何采样密度决定 |

上述数值指图像长边像素，最终需核对 Qwen4 的视觉预处理及实际视觉 token 数。

单字近景应从原始 Mesh 直接重渲染，不能只是截取并放大概览图。

### **9.3 专门建设视觉探针数据**

立即生成或收集约 300–500 个开发样本，覆盖：

| 类型        | 测试目标      |
| --------- | --------- |
| 完整单字      | 基础 OCR 上限 |
| 繁体、异体、形近字 | 细粒度辨别     |
| 浅刻        | 极低深度信号    |
| 曲面刻字      | 去趋势能力     |
| 半字损坏      | 局部语义推断    |
| 裂纹穿过字形    | 笔画与损伤解耦   |
| 完全磨平      | 弃答能力      |
| 错误文献提示    | 抵抗文本先验干扰  |
| 几何与贴图冲突   | 物理证据优先级   |

先通过 Oracle ROI 测出 Qwen4 的识读上限，再优化 Agent。

如果模型已经获得最清晰的真实局部观测，仍然识别不出来，那么瓶颈就不是查询策略，而是视觉模型或原始数据。

## **10. P1：针对 3090＋250GB RAM 的系统优化**

当前硬件非常适合构建 **GPU 推理＋大内存几何服务** 的双服务架构。

不要把大量 CPU 时间浪费在重复加载 Mesh、扫描全部三角面、重复图像编码上。

### **10.1 建立持久化 Mesh Server**

建议新增独立的 `MeshServer`：

```
Qwen4 FreeToken Server
    GPU: RTX 3090
    ├── LLM
    ├── Vision Encoder
    └── Active KV Cache

MeshServer
    RAM: 按需使用 250GB
    ├── 原始 Mesh
    ├── BVH / Spatial Index
    ├── 三角面邻接关系
    ├── 多尺度几何特征
    ├── 虚拟拓片缓存
    ├── 深度 / 法线缓存
    └── ROI 与观测结果缓存

Agent Runtime
    ├── Scene Memory
    ├── Tool Execution
    └── Evaluation
```

不重新启动 Qwen4，不为每次 Agent 任务重新加载原始 Mesh。

### **10.2 RAM 的具体使用**

| 模块             | 初始内存预算 |
| -------------- | ------ |
| 系统与其他程序        | 16GB   |
| Qwen4 权重及主存侧组件 | 48GB   |
| 原始 Mesh 与空间索引  | 48GB   |
| 多尺度几何特征缓存      | 32GB   |
| 图像、深度、面片观测缓存   | 32GB   |
| 历史上下文及实验缓存     | 32GB   |
| 机动空间           | 42GB   |

这只是资源预算上限，不要求人为填满 250GB。根据实际 RSS、文件缓存及容器 cgroup 限制动态调整。

### **10.3 弱 CPU 的针对性优化**

目前仓库的 CPU 光栅化路径值得重点 Profile。

| 优化点       | 具体措施                        |
| --------- | --------------------------- |
| 重复扫描三角面   | 构建 BVH、空间分块，ROI 只处理局部面      |
| Mesh 重复加载 | 常驻内存、共享只读数组                 |
| 多光照渲染     | 共享同一深度、法线、面片命中结果            |
| 多尺度查询     | 缓存空间层级与局部坐标系                |
| Python 循环 | NumPy 向量化或编译几何 Kernel       |
| 重复截面计算    | 结果按参数哈希缓存                   |
| 图像编码      | 缓存 PNG 和已编码字节               |
| CPU 线程竞争  | 限制 BLAS、渲染与推理线程数            |
| 重复请求      | Canonical Tool Call Hash 去重 |

优先测试 Embree/BVH 加速的局部射线查询，与当前 CPU Raster 路径做精度对照。不得为了速度破坏源三角面 ID、重心坐标或深度精度。

### **10.4 Qwen4 推理优化**

已经部署的 FreeToken 不要轻易更换。其公开 3090 测试已覆盖图像、流式工具调用和长上下文，并提供 DFlash2 与 MTP 两种路线。

[image](https://www.google.com/s2/favicons?domain=https://github.com\&sz=32)

GitHub



具体调优矩阵：

| 变量           | 搜索范围                        |
| ------------ | --------------------------- |
| 上下文          | 16K / 32K / 当前服务支持的更大容量     |
| Reasoning    | off / low / high / adaptive |
| 图片数          | 1 / 2 / 4 / 6               |
| Tool 接口      | JSON / Native               |
| 解码           | AR / MTP / DFlash2          |
| 历史状态         | 完整历史 / 压缩记忆 / 持久空间记忆        |
| Prefix Cache | 开启 / 关闭，若服务支持               |
| 请求并发         | 1 / 2                       |

尤其要注意，当前 Adapter 每次重新构造消息，上下文缓存未必能够有效复用。

建议固定 System Prompt 与工具定义，将动态状态放在后面；比较追加式会话和状态压缩式会话，实测缓存收益。若当前 FreeToken 不支持持久 KV 导出或视觉 embedding 缓存，不必强行修改底层引擎。

**性能指标应当是 Time-to-Solution，而非单纯 tok/s。**

\\[ T\_{\mathrm{task}}= \sum\_{t=1}^{N} (T\_{\mathrm{render}}+ T\_{\mathrm{vision}}+ T\_{\mathrm{prefill}}+ T\_{\mathrm{decode}}+ T\_{\mathrm{tool}}) \\]

## **11. P2：更本质的研究——原生 Mesh Token Agent**

这一阶段值得作为独立研究分支，但不应阻塞目前 Agent 的完善。

### **11.1 分三个阶段实现原生三维输入**

| 阶段 | 三维输入方式                        | 是否需要训练 |
| -- | ----------------------------- | ------ |
| N0 | 原生几何数值、拓扑及结构化描述               | 否      |
| N1 | 原生几何特征的空间结构化编码                | 不一定    |
| N2 | 局部 Mesh Encoder＋LLM Projector | 是      |

N0 已经可以依靠现有 Qwen4 实现，N2 才是真正意义上的原生 3D Token 感知。

### **11.2 动态 Mesh Tokenizer**

不应该尝试将数百万三角面一次性编码进入 LLM，而应当建立可按需展开的空间层级。

\#chatgpt-mermaid-\_r_16h\_{font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";font-size:16px;fill:rgb(237, 237, 237);}@keyframes edge-animation-frame{from{stroke-dashoffset:0;}}@keyframes dash{to{stroke-dashoffset:0;}}#chatgpt-mermaid-\_r_16h\_ .edge-animation-slow{stroke-dasharray:9,5!important;stroke-dashoffset:900;animation:dash 50s linear infinite;stroke-linecap:round;}#chatgpt-mermaid-\_r_16h\_ .edge-animation-fast{stroke-dasharray:9,5!important;stroke-dashoffset:900;animation:dash 20s linear infinite;stroke-linecap:round;}#chatgpt-mermaid-\_r_16h\_ .error-icon{fill:rgb(48, 48, 48);}#chatgpt-mermaid-\_r_16h\_ .error-text{fill:rgb(237, 237, 237);stroke:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_16h\_ .edge-thickness-normal{stroke-width:1px;}#chatgpt-mermaid-\_r_16h\_ .edge-thickness-thick{stroke-width:3.5px;}#chatgpt-mermaid-\_r_16h\_ .edge-pattern-solid{stroke-dasharray:0;}#chatgpt-mermaid-\_r_16h\_ .edge-thickness-invisible{stroke-width:0;fill:none;}#chatgpt-mermaid-\_r_16h\_ .edge-pattern-dashed{stroke-dasharray:3;}#chatgpt-mermaid-\_r_16h\_ .edge-pattern-dotted{stroke-dasharray:2;}#chatgpt-mermaid-\_r_16h\_ .marker{fill:rgb(175, 175, 175);stroke:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_16h\_ .marker.cross{stroke:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_16h\_ svg{font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";font-size:16px;}#chatgpt-mermaid-\_r_16h\_ p{margin:0;}#chatgpt-mermaid-\_r_16h\_ .label{font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";color:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_16h\_ .cluster-label text{fill:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_16h\_ .cluster-label span{color:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_16h\_ .cluster-label span p{background-color:transparent;}#chatgpt-mermaid-\_r_16h\_ .label text,#chatgpt-mermaid-\_r_16h\_ span{fill:rgb(237, 237, 237);color:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_16h\_ .node rect,#chatgpt-mermaid-\_r_16h\_ .node circle,#chatgpt-mermaid-\_r_16h\_ .node ellipse,#chatgpt-mermaid-\_r_16h\_ .node polygon,#chatgpt-mermaid-\_r_16h\_ .node path{fill:rgb(19, 33, 54);stroke:rgb(31, 78, 148);stroke-width:1px;}#chatgpt-mermaid-\_r_16h\_ .rough-node .label text,#chatgpt-mermaid-\_r_16h\_ .node .label text,#chatgpt-mermaid-\_r_16h\_ .image-shape .label,#chatgpt-mermaid-\_r_16h\_ .icon-shape .label{text-anchor:middle;}#chatgpt-mermaid-\_r_16h\_ .node .katex path{fill:#000;stroke:#000;stroke-width:1px;}#chatgpt-mermaid-\_r_16h\_ .rough-node .label,#chatgpt-mermaid-\_r_16h\_ .node .label,#chatgpt-mermaid-\_r_16h\_ .image-shape .label,#chatgpt-mermaid-\_r_16h\_ .icon-shape .label{text-align:center;}#chatgpt-mermaid-\_r_16h\_ .node.clickable{cursor:pointer;}#chatgpt-mermaid-\_r_16h\_ .root .anchor path{fill:rgb(175, 175, 175)!important;stroke-width:0;stroke:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_16h\_ .arrowheadPath{fill:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_16h\_ .edgePath .path{stroke:rgb(175, 175, 175);stroke-width:1px;}#chatgpt-mermaid-\_r_16h\_ .flowchart-link{stroke:rgb(175, 175, 175);fill:none;}#chatgpt-mermaid-\_r_16h\_ .edgeLabel{background-color:rgb(14, 14, 14);text-align:center;}#chatgpt-mermaid-\_r_16h\_ .edgeLabel p{background-color:rgb(14, 14, 14);}#chatgpt-mermaid-\_r_16h\_ .edgeLabel rect{opacity:0.5;background-color:rgb(14, 14, 14);fill:rgb(14, 14, 14);}#chatgpt-mermaid-\_r_16h\_ .labelBkg{background-color:rgba(14, 14, 14, 0.5);}#chatgpt-mermaid-\_r_16h\_ .cluster rect{fill:rgb(48, 48, 48);stroke:rgba(255, 255, 255, 0.15);stroke-width:1px;}#chatgpt-mermaid-\_r_16h\_ .cluster text{fill:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_16h\_ .cluster span{color:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_16h\_ div.mermaidTooltip{position:absolute;text-align:center;max-width:200px;padding:2px;font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";font-size:12px;background:rgb(48, 48, 48);border:1px solid rgba(255, 255, 255, 0.15);border-radius:2px;pointer-events:none;z-index:100;}#chatgpt-mermaid-\_r_16h\_ .flowchartTitleText{text-anchor:middle;font-size:18px;fill:rgb(237, 237, 237);}#chatgpt-mermaid-\_r_16h\_ rect.text{fill:none;stroke-width:0;}#chatgpt-mermaid-\_r_16h\_ .icon-shape,#chatgpt-mermaid-\_r_16h\_ .image-shape{background-color:rgb(14, 14, 14);text-align:center;}#chatgpt-mermaid-\_r_16h\_ .icon-shape p,#chatgpt-mermaid-\_r_16h\_ .image-shape p{background-color:rgb(14, 14, 14);padding:2px;}#chatgpt-mermaid-\_r_16h\_ .icon-shape .label rect,#chatgpt-mermaid-\_r_16h\_ .image-shape .label rect{opacity:0.5;background-color:rgb(14, 14, 14);fill:rgb(14, 14, 14);}#chatgpt-mermaid-\_r_16h\_ .label-icon{display:inline-block;height:1em;overflow:visible;vertical-align:-0.125em;}#chatgpt-mermaid-\_r_16h\_ .node .label-icon path{fill:currentColor;stroke:revert;stroke-width:revert;}#chatgpt-mermaid-\_r_16h\_ .node .neo-node{stroke:rgb(31, 78, 148);}#chatgpt-mermaid-\_r_16h\_ [data-look="neo"].node rect,#chatgpt-mermaid-\_r_16h\_ [data-look="neo"].cluster rect,#chatgpt-mermaid-\_r_16h\_ [data-look="neo"].node polygon{stroke:url(#chatgpt-mermaid-\_r_16h\_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_16h\_ [data-look="neo"].swimlane.cluster rect{filter:none;}#chatgpt-mermaid-\_r_16h\_ [data-look="neo"].node path{stroke:url(#chatgpt-mermaid-\_r_16h\_-gradient);stroke-width:1px;}#chatgpt-mermaid-\_r_16h\_ [data-look="neo"].node .outer-path{filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_16h\_ [data-look="neo"].node .neo-line path{stroke:rgb(31, 78, 148);filter:none;}#chatgpt-mermaid-\_r_16h\_ [data-look="neo"].node circle{stroke:url(#chatgpt-mermaid-\_r_16h\_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_16h\_ [data-look="neo"].node circle .state-start{fill:#000000;}#chatgpt-mermaid-\_r_16h\_ [data-look="neo"].icon-shape .icon{fill:url(#chatgpt-mermaid-\_r_16h\_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_16h\_ [data-look="neo"].icon-shape .icon-neo path{stroke:url(#chatgpt-mermaid-\_r_16h\_-gradient);filter:drop-shadow( 1px 2px 2px rgba(185,185,185,1));}#chatgpt-mermaid-\_r_16h\_ .node text{font-size:14px;font-weight:600;letter-spacing:normal;fill:rgb(153, 206, 255);}#chatgpt-mermaid-\_r_16h\_ .edgeLabels text{font-size:13px;font-weight:600;letter-spacing:-0.08px;fill:rgb(153, 206, 255);}#chatgpt-mermaid-\_r_16h\_ .node tspan[font-weight="normal"],#chatgpt-mermaid-\_r_16h\_ .edgeLabels tspan[font-weight="normal"]{font-weight:600;}#chatgpt-mermaid-\_r_16h\_ .edgeLabel .label rect{opacity:1;rx:13px;ry:13px;fill:rgb(0, 14, 26);stroke:rgb(26, 62, 95);stroke-width:1px;}#chatgpt-mermaid-\_r_16h\_ .node rect,#chatgpt-mermaid-\_r_16h\_ .node circle,#chatgpt-mermaid-\_r_16h\_ .node ellipse,#chatgpt-mermaid-\_r_16h\_ .node polygon,#chatgpt-mermaid-\_r_16h\_ .node path{fill:rgb(0, 40, 77);stroke:rgba(255, 255, 255, 0.1);stroke-width:1px;}#chatgpt-mermaid-\_r_16h\_ .node rect{rx:16px;ry:16px;}#chatgpt-mermaid-\_r_16h\_ .mermaid-decision .label-container{fill:rgb(0, 14, 26);stroke:rgb(26, 62, 95);stroke-dasharray:2,2;}#chatgpt-mermaid-\_r_16h\_ .edgePaths .flowchart-link{stroke:rgb(175, 175, 175);stroke-width:1px;stroke-linecap:round;stroke-linejoin:round;}#chatgpt-mermaid-\_r_16h\_ .marker{fill:rgb(175, 175, 175);stroke:rgb(175, 175, 175);}#chatgpt-mermaid-\_r_16h\_ :root{--mermaid-font-family:-apple-system-body,ui-sans-serif,-apple-system,system-ui,"Segoe UI",Helvetica,"Apple Color Emoji",Arial,sans-serif,"Segoe UI Emoji","Segoe UI Symbol";}完整 Mesh：百万至千万面分层 Mesh Patch全局低密度 TokensQwen4请求指定区域细节高精度局部 Mesh Patch局部 Mesh Encoder高密度局部 Tokens

每个 Mesh Patch 应包含：

- 局部顶点坐标与三角面连接关系。
- 面积、法线、二面角、曲率。
- 局部基面及有符号高度残差。
- 表面采样密度与几何置信属性。
- 原始三角面索引与物理尺度。

这里最重要的是**保留局部几何精度及拓扑，而不是压缩后的整体形状是否漂亮**。

Fovea3D 已经证明了在固定 token 预算下，根据任务调整三维 token 的空间分配具有实际价值；但其原始输入是点云。我们的潜在创新在于将这一机制扩展为多轮、自主、原生 Mesh 查询。

[image](https://www.google.com/s2/favicons?domain=https://arxiv.org\&sz=32)

arxiv.org



### **11.3 训练策略**

在前述实验确定原生数值查询无法满足需求后，再考虑：

| 阶段 | 训练目标                                |
| -- | ----------------------------------- |
| T0 | Mesh Encoder 自监督：法线、曲率、局部表面重建       |
| T1 | Mesh Patch 与对应深度、拓片特征对齐             |
| T2 | 局部几何 embedding 与语言、字符语义对齐           |
| T3 | 训练 Connector，使 LLM 能够理解 Mesh Tokens |
| T4 | 学习动态查询与 Token 分配策略                  |

尽量冻结 Qwen4 主模型，先训练轻量 Encoder 和 Connector。

需要特别强调：当前 FreeToken 的 OpenAI-compatible API 并不意味着能够直接接受任意自定义 embedding。N2 需要单独验证模型内部接口，可能需要切换研究用推理框架或修改模型 Forward。

**不应该在没有证明 N2 必要性之前投入大量算力进行跨模态训练。**

## **12. P2：建立统一评测体系**

这是决定最终能否形成高水平论文的关键。

### **12.1 核心消融矩阵**

参考 3DHarnessBench，控制模型不变，只改变观察能力。

[image](https://www.google.com/s2/favicons?domain=https://3dharnessbench.com\&sz=32)

3dharnessbench.com



| Arm | 系统                | 目的          |
| --- | ----------------- | ----------- |
| A0  | Text-only Qwen4   | 测量语料先验      |
| A1  | 固定单视图             | 普通 VLM 基线   |
| A2  | 固定多视图             | 多图收益        |
| A3  | 主动 2D Crop / Zoom | 二维主动视觉基线    |
| A4  | 主动 3D 渲染          | 三维观察收益      |
| A5  | A4＋原生几何查询         | 原生 Mesh 的价值 |
| A6  | A5＋Scene Memory   | 空间记忆收益      |
| A7  | A6＋假说驱动查询         | 主动反证收益      |
| A8  | A7＋组合工具           | 工具表达能力收益    |
| A9  | A8＋原生 Mesh Token  | 原生跨模态感知收益   |

额外保留 B6 Director、自由 Legacy Agent、随机查询策略、确定性几何查询策略及 Oracle ROI/模态等强基线。

不一定最后所有部件都要保留。没有收益的直接删除。

### **12.2 评价指标**

| 维度       | 指标                         |
| -------- | -------------------------- |
| 文字识别     | CER、单字准确率、形近字辨别率           |
| 空间定位     | 3D IoU、面级 Precision/Recall |
| 损伤检测     | 各损伤类别 IoU、F1               |
| 证据可靠性    | 正确且有对应物理证据的比例              |
| 幻觉       | 完全擦除字位错误补读率                |
| 弃答能力     | Risk–Coverage、错误拒答率        |
| Agent 能力 | 有效工具调用率、无效重复率              |
| 查询效率     | 累计视觉 tokens、调用次数           |
| 系统效率     | TTFT、Prefill、Decode、任务总耗时  |
| 修复交接     | 错误交接率、原始几何保护率              |

### **12.3 反事实评测：必须做**

这是最能证明 Agent 真正利用了三维信息的实验。

| 干预                | 期望行为          |
| ----------------- | ------------- |
| 更换正确局部图为无关 ROI    | 不再维持无证据的原判断   |
| 修改候选文字的关键笔画       | 识读结论相应变化      |
| 将刻字完全磨平           | 从物理识读转为弃答     |
| 提供错误释文            | 能通过几何证据排除错误候选 |
| 相同纹理、不同几何         | 几何判断相应变化      |
| 相同几何、不同纹理         | 物理判断保持稳定      |
| 光栅图相同、原 Mesh 存在差异 | 原生查询能够发现差异    |

所有真值应由独立评估进程持有，不进入 Agent 可访问的环境。

仓库现有 36 碑 Web Demo 与真实 Qwen4 盲跑结果必须分开报告。固定轨迹、预设候选和工程规则验证都不能作为模型自主识读准确率。

## **13. P2：下游修复接口**

Agent 最终不只是输出自然语言报告，而应输出完整的机器可读三维任务包。

示例：

```
{
  "asset_id": "stele_001",
  "region_id": "glyph_032",
  "observed_text": null,
  "candidate_texts": ["張", "弘"],
  "damage_type": "suspected_erosion",
  "geometry": {
    "unit": "mm",
    "patch_ref": "patch_032.npz",
    "preserve_mask_ref": "preserve_032.npy",
    "candidate_mask_ref": "repair_032.npy"
  },
  "evidence": {
    "visual": ["view_018", "view_021"],
    "geometry": ["geo_0142"],
    "literature": ["source_006"]
  },
  "unresolved_questions": [
    "右侧笔画已不可确认"
  ],
  "repair_status": "hypothesis_only"
}
```

现有 `handoff.py`、`verify_gap.py`、`hypothesis_verify.py` 应作为基础。

原有三角面必须默认保留；候选补片、推断文字和实测几何严格隔离。对于实际文物修复，Agent 的判断不构成直接修改授权。

## **14. 实际执行路线**

建议按以下顺序推进，不要同时启动十几条未经验证的研究路线。

| 阶段      | 核心工作                    | 验收产物            |
| ------- | ----------------------- | --------------- |
| Phase 0 | Qwen4 API 验收、Adapter 改造 | 可复现接口测试         |
| Phase 1 | 现有 Agent 全面盲测           | Qwen4 baseline  |
| Phase 2 | 渲染模态与分辨率消融              | 视觉能力上限报告        |
| Phase 3 | 原生 Mesh 工具、BVH、RAM 缓存   | 高性能 MeshServer  |
| Phase 4 | Scene Memory            | 跨轮空间证据管理        |
| Phase 5 | 自主规划、假说驱动策略             | Active Agent V2 |
| Phase 6 | 组合工具、反事实消融              | 完整 Agent 实验矩阵   |
| Phase 7 | 真实碑刻与通用浮雕泛化             | 独立测试结果          |
| Phase 8 | Native Mesh Token 可行性   | 原生三维感知研究原型      |

### **建议验收门槛**

以下是第一轮目标，不是已有成绩。

| 指标           | 目标           |
| ------------ | ------------ |
| 工具调用合法率      | ≥99%         |
| 空间证据绑定正确率    | 100%         |
| 原 Mesh 非授权修改 | 0            |
| 完全擦除样本物理识读幻觉 | 尽可能趋近 0      |
| 无效重复查询率      | ≤5%          |
| 相同质量下累计视觉预算  | 比固定策略减少 ≥30% |
| 相同预算下取证准确率   | 显著优于 B6      |
| 真实模型运行完成率    | ≥95%         |

所有质量提升应使用独立测试集、相同预算、多个随机种子进行验证。风险—覆盖率不能通过大量弃答人为刷高。

### **仓库结构建议**

```
stele3d/
├── runtime/           # Agent 执行循环
├── backends/          # Qwen4 / Flash / 其他模型
├── mesh_kernel/       # 原生几何与空间索引
├── perception/        # 多模态视觉观测
├── tools/             # 标准与组合工具
├── memory/            # Scene Memory
├── planning/          # 主动查询策略
├── verification/      # 假说与物理反证
├── retrieval/         # 文献检索
└── repair/            # 修复任务交接

benchmarks/
├── perception/
├── geometry/
├── agent/
├── counterfactual/
└── real_mesh/

docs/
├── architecture/
├── method/
├── experiments/
├── related_work/
└── research_log/
```

先按接口逐步迁移，不做一次性大规模重构，保证既有 CLI 和历史实验能够复现。

## **15. 最终研究定位**

我认为这个项目最值得追求的三个核心创新是：

| 核心创新                                 | 科学问题                    |
| ------------------------------------ | ----------------------- |
| **Active Mesh Lookup**               | 模型如何自主获取任意精度的三维局部信息？    |
| **Hypothesis-Driven 3D Evidence**    | 模型如何通过原生三维观测验证或反驳语义假说？  |
| **Dynamic Native Mesh Tokenization** | 如何在有限上下文中保留任意精度的三维几何细节？ |

前两个方向可以直接使用现有 Qwen4，无需训练。第三个方向具有更基础的多模态研究价值，但需要前两个方向提供实验依据。

**现阶段最重要的不是训练一个新的 3D 模型，而是充分挖掘 Qwen4＋原生 Mesh 工具的能力上限。** 如果一个成熟的 Agent Harness 能够以很低的算力开销解决绝大多数三维感知问题，这本身就是有价值的研究结论。

本方案基于当前仓库源码、公开研究与已知硬件条件制定；尚未实际运行本地 Qwen4 Agent，因此推理预算、缓存配置、验收指标均属于待验证的实验设计，而非实测结论。