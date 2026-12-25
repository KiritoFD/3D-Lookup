# 3D-Lookup · Stele3D

> **📚 全新树状自举文档中心**：请从 [docs/README.md](docs/README.md) 进入（含 `/agents`、`/vlm`、`/deploy`、`/exp` 与自举配图 `/assets`）。
> **🏆 2026-12-25 端到端阶段总览**：零 `UniHIR` 全链 `Stage3-v3 + Qwen2.1 256² NoViT` 达 `HSR50` 受损 **`89.16%` / 全页 `93.05%`**（快 `4.1×–5.2×`）并已双卡上线，见 [docs/exp/README.md](docs/exp/README.md) 与专项分析 [docs/exp/1225.md](docs/exp/1225.md)。
> **🚀 实时流式修复 Demo**：见 [demo/restore_demo/README.md](demo/restore_demo/README.md)（`4094` GPU3 常驻 UniHIR + `3090` `Qwen4-35B-A3B` 4 并发）。

用三角网格调查碑面。先给六向概览，再由模型决定查哪里、是否放大、换光或换视角、量哪条截面。局部图在原网格上重采样，不是把概览插值放大。结果会绑定到 `view_id`、相机和原三角面；实读、候选推断与损伤分开记录。不修改输入模型，不做修复生成。

## 1. CPU 快速验收

Linux / WSL，Python 3.10+。合成示例需要中文字体（Ubuntu: `sudo apt install fonts-noto-cjk`，或传 `--font /path/to/font.ttc`）。原网格渲染不需要 GPU、OpenGL 或模型下载。

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .

stele3d synthetic --seed 42 --rows 8 --cols 8 --grid 256 \
  --out data/synthetic/demo01 --gt-out data/eval_private/demo01

# 先跑 7 步，然后用原命令（去掉 --stop-after）恢复。
stele3d run --mesh data/synthetic/demo01/input.ply --unit mm \
  --mock --max-calls 80 --out runs/demo01 --stop-after 7
stele3d run --mesh data/synthetic/demo01/input.ply --unit mm \
  --mock --max-calls 80 --out runs/demo01
stele3d evaluate --run runs/demo01 --gt data/eval_private/demo01/gt.json
python -m unittest discover -s tests -v
```

打开 `runs/demo01/report.html`。输出还包括 `survey.json`、`trace.jsonl`、SQLite、每次观测的 PNG 和浮点深度/三角面/重心坐标 NPZ。**模拟模型故意不读真值或假装识字成功**：它触发提前结束、未知视图、重复、斜视回投和测截面，再把实际查过的区域标成「未判读」。`surveyed` 是调查覆盖完成，不等于识字或修复完成。可用 `--mock --actions your_actions.jsonl` 手写查图轨迹，逐轮看图再追加动作时，使用一个新运行目录或事先准备完整脚本；动作文件哈希属于断点合同。

## 2. 下真实网格并跑

```bash
stele3d fetch aux01 --out data/raw/aux01
stele3d inspect --mesh data/raw/aux01/ChineseWoodPiece.glb \
  --asset-source data/raw/aux01/asset_source.json --texture --resolution 512 --out runs/wood_audit
stele3d run --mesh data/raw/aux01/ChineseWoodPiece.glb \
  --mock --actions configs/wood_visual_probe.jsonl --stop-after 6 --out runs/wood_probe
```

这是汉堡大学 CC0 中文木刻，不是石碑。已校验并跑通 45,000 面 GLB，也在 CPU 上从未简化的 12,102,722 面 PLY 渲染了六向观测。材质能看出文字痕迹，公开低模的无纹理观测未确认有足以读字的几何；不要把纹理线索当深度。详见 [下载、授权与验收](docs/DATA.md)。

## 3. Qwen4-35B-A3B Agent（3090 服务器）

按 `docs/qwen/README.md` 的方案从 ModelScope 官方 BF16 快照直接下载，只对路由 MoE 专家做无校准 RTN W4A16（INT4 对称、group 128、compressed-tensors pack-quantized），其余包括 attention、共享专家、视觉塔、router 和 PLE 保持 BF16。vLLM 将专家留在 RTX 3090、把 PLE 固定驻留 Host RAM；不把任何 MoE 专家 CPU offload。远端模型、Agent 数据与运行记录都存服务器，本机用 SSH 隧道访问远端 API。


请先启动运行视觉权重的 OpenAI-compatible 服务，然后用同一客户端跑。默认 JSON action，若服务器支持原生函数调用再启用 `--native-tools`。模型接到的是实际多图 PNG，不是文件路径。原生函数结果用文本 tool message 回填同一 ID，图片作为下一条多模态消息传入。

```bash
curl -fsS http://127.0.0.1:8000/v1/models
stele3d run --mesh data/synthetic/demo01/input.ply --unit mm \
  --endpoint http://127.0.0.1:8000/v1 --model qwen4-35b-a3b \
  --model-revision <固定权重revision> --max-calls 80 --max-images-turn 6 \
  --out runs/qwen-demo01
```

[部署配置、工具与消融协议](docs/SYSTEM.md)有同卡显存、上下文、调用限制和评测边界。本地 CPU 回归不代表模型识读能力；模型实验与局限见 [有界取证循环](docs/BOUNDED_DIRECTOR.md)。外部端点默认拒绝，必须由操作者显式允许 HTTPS 图片上传；仅本地运行时不要设置该选项。

标准 B6 Qwen 运行默认先由宿主取得几何证据、锁定任务阶段，再让模型登记或复核；旧的自由工具循环用 `--director legacy`。现有手工回放 / `--interactive` 默认仍走旧循环。3090 远程开发/测试环境以及本机 SSH 隧道步骤见 [docs/env/README.md](docs/env/README.md)；模型选型、权重校验和运行记录见 [docs/qwen/README.md](docs/qwen/README.md)。

## 4. 稳定接口

- `inspect`：通过已有视图和左上原点的 0–1000 bbox，或已登记 region ID 定位。若是斜视框，先用真实命中回到面板坐标，再重渲染。
- `profile`：对原三角网格精确截取 1D 正交射线样本；单位未知就保持 `model_unit`。
- `register_findings`：用已发送给模型的近景证据登记区域/逐字框。面片掩码带重心采样及像素命中次数，不是可直接改网格的损伤真值。
- `finish`：强制校验可见区域账本；预算耗尽、网络中断、证据缺失分别记录，不伪造结果。
- `compare`：返回两件可回放的视觉证据与同面板区域重叠；`search_text` 默认关闭，只查显式加载的授权本地材料。

入口也可用 `python scripts/inspect_asset.py`、`make_synthetic.py`、`run_agent.py`、`evaluate.py`、`replay.py`。生成五方开发/测试合成碑：`python scripts/make_suite.py`。

## 5. 人工扮演模型，用图像调循环

```bash
stele3d run --interactive --mesh data/synthetic/demo01/input.ply --unit mm \
  --tiles 1 --out runs/live
# 每轮列出 observation 和图片文件；看过图才输入一行工具 JSON。
# 例：{"tool":"inspect","args":{"region_id":"front_1_1","resolution":768,"modes":["relief_local","validity","raking_light"]}}
```

查看[三轮实操与可复现结果](docs/ROLEPLAY_TUNING.md)。`relief_local` 和 `validity` 分开显示局部凹痕和无命中；`trace_groove` 由模型指一条可疑中心线，宿主根据截面提议窄多边形，先送图复核，再由模型决定是否 `register_damage`。损伤可单独登记，不挤进字符框；字形、损伤均可追加关联的局部证据。默认只发当前需要的图，旧图通过 `recall` 精确召回。

## 6. 评估，不给猜对的字加分

```bash
python scripts/benchmark_roleplay.py --out runs/eval_v2
```

这是三组人工轨迹的工程回归，不是 VLM 盲测。对新模型/真人的盲跑，单独运行 Agent 后再调用 `stele3d evaluate --run … --gt … --damage-gt …`。评估区分送达覆盖、字位识读、擦除字位弃答、独立损伤实例和证据绑定，详见[评估协议](docs/EVALUATION.md)。

## 7. 有遮挡时换相机，而不是继续放大

- `suggest_views(region_id)` 用低分辨率几何预览给复核区域排序；建议不是证据，须实际 `inspect`。
- `glyph_view_id` 可为字框指定实际送达的斜视图；整区覆盖仍须用正射图。盲跑和同尺寸对照见[主动视角实验](docs/ACTIVE_VIEW.md)。
- 相关工作与可迁移机制集中在[多模态 Agent 研究附录](docs/MULTIMODAL_EVIDENCE_RESEARCH.md)。

## 交给下游修复

[Repair Handoff](docs/REPAIR_HANDOFF.md)：导出局部几何、实测保留区、修复候选、原网格接缝和文字假说。自带 CPU 预览与几何检查，不修改原始 Mesh。[取证 Agent 实验](docs/EVIDENCE_AGENT.md)提供原生 Mesh 反证、复查预算对照和近期工作分析。[正反面去重](docs/OPPOSITE_SURFACE.md)说明开放 Mesh 的原生面判别和真实元谧墓志试验。[真实碑文逐字评分](docs/YUANMI_READING_EVAL.md)区分字位定位、确切识读和留空。

[亚毫米刻槽标定](docs/RELIEF_CALIBRATION.md)：区分原始网格未采到的几何与渲染漏采；含真实激光扫描 CPU 测试，不作为修复授权。

## 8. Active Mesh Evidence Agent V2（主动三维取证）

`--agent active` 启用按 [agent_arch.md](agent_arch.md) 落地的单 Agent：模型自主决定看哪里、看多细、要什么几何信息、何时停止；宿主保证每个数值、每张图、每个 ID 都来自原始三角网格。新增只读工具 `query_region` / `query_surface` / `query_topology` / `measure_relief` / `query_visibility` / `compare_regions` / `propose_hypothesis` / `verify_hypothesis` / `execute_plan`，并配套持久 Scene Memory、可解释的信息增益排序、`LOOP_DETECTED` 与宿主升级护栏。

```bash
python -m stele3d run --mesh data/synthetic/demo01/input.ply --unit mm \
  --endpoint http://127.0.0.1:8000/v1 --model qwen4-35b-a3b \
  --agent active --arm B6 --max-calls 20 \
  --active-goal "先量测原生几何，再判断哪些字位真实存在刻字" --out runs/active-demo

# 把 run 录成 React demo 的「主动取证」页数据，然后重新打包单文件 HTML
python scripts/export_active_trajectories.py --runs runs/active-demo \
  --out src/engine/activeTrajectories.ts
npm run build:standalone
```

**文献出处闭环**：`search_text` 在 Active 模式下可用，查询必须来自已登记实读文本或开放假说的候选字；每次检索把 `query / doc_ids / provider / endpoint / retrieved_at` 写进 `state["retrievals"]`，`verify_hypothesis` 的 `source_ids` 只接受真实返回过的 id（否则 `UNRETURNED_SOURCE`）。本地语料是 `configs/corpus/stele_corpus.jsonl`（37 条碑刻/典籍）；外网检索通过 `--retrieval-endpoint https://…` 显式启用，同样逐次记录端点与时间戳。

服务器实测：Qwen4-35B-A3B（UD-IQ4_XS + DFlash2）20 步自主完成六面调查并登记 16 字位（`resolved`，92 s，1.44 M 视觉像素）；另一条轨迹自主执行 `measure_relief → propose_hypothesis → verify_hypothesis ×2`，两次打分都是 `weak_partial_match`，于是停在 `ambiguous` 而不是把候选当实读。多工具长链规划仍是瓶颈，重复调用会被 `LOOP_DETECTED` 与宿主升级打断。完整数据、改进项与局限见 [Active Mesh Evidence Agent](docs/agent/ACTIVE_MESH_AGENT.md)；回放入口是 `demo/stele3d-demo.html` 的 **主动取证** 页。

## 9. 交互式 Web Demo 与单文件离线 HTML 部署

仓库已内置独立打包的单文件交互演示页（包含全部 **36 方历代馆藏碑刻 S01–S36**、WebGL 三维查验、**Loop v4 半字闭环与整段来源重归因**、**Stele3D-Bench v4** 实时评测及内置离线文献语料库，无需后端即可运行）：

- **直接本地打开**：双击或在浏览器中打开 `demo/stele3d-demo.html`（或 `demo/index.html`）。
- **静态托管 / GitHub Pages / 局域网拉起**：将 `demo/` 目录直接部署到任意静态站点，或在仓库根目录执行：
  ```bash
  python3 -m http.server 8080 --directory demo
  ```
- **修改前端后重新打包单文件 HTML**：
  ```bash
  npm install
  npm run build:standalone
  ```
  标准动态版（含后端 Express + Gemini 联网检索引擎）仍可通过 `npm run dev` 或 `npm run build` 启动。

## 10. 书法单字去污与修复研究

`tools/calligraphy_denoise/` 提供真实书法数据脏污统计、传统方法对照、缺陷门控 RestoreNet 训练与单图推理。实验只读使用 3090 上现有 DiT 资产，不修改训练清单或原图；完整方法、指标与边界见[研究报告](docs/CALLIGRAPHY_DENOISING_RESEARCH.md)与[复现说明](tools/calligraphy_denoise/README.md)。

```bash
# 3090 完整复现
cd /root/Workspace/3D-Lookup/research_runs/calligraphy_denoise_20261215/tools
bash run_3090.sh
```

