# Qwen4-35B-A3B · RTX 3090 部署

## 架构前提：A3B 不是全部权重驻 GPU

`Qwen4-35B-A3B` 每 token 激活约 3B 参数，但仍要储存所有路由专家。按本机实际拉取的官方配置：40 层、每层 256 个路由专家、top-8；官方 BF16 ModelScope 快照共 113,646,523,896 bytes（约 105.9 GiB）。不是把这整套 BF16 权重全塞进 24 GiB 显存：只将算力敏感的 **路由专家** RTN W4A16，其他注意力、线性注意力、视觉/路由、共享专家和 PLE 保持 BF16；PLE 表根据模型设计驻留 pinned Host RAM。任何 MoE 专家都不能 offload 给双路 CPU。

本机探测到 RTX 3090 24 GiB / sm_86、Xeon Silver 4210R 双路 20 核、两个 NUMA 节点、Host RAM 251 GiB。这个节点型号和有效 NUMA 内存与“单路/双路老 Xeon + 250G RAM”的假设要以运行时实测为准；不能因物理 RAM 总量足够就认为 GPU 所在 NUMA 节点有同等可用 RAM。初次测得 NUMA node 1 仍有大量文件页缓存；若启动时 pinned PLE 表分配失败，应先确认可回收 page cache 和 node-local `MemAvailable`，**不可**把专家转交 CPU。

## Step 1：ModelScope 官方快照

在本机执行 `deploy/3090/deploy.sh` 会把当前 Git commit bundle 导入 3090、准备 Agent 和 vLLM 环境、跑 CPU 测试，然后从 ModelScope 固定 commit 下载官方完整快照：

- 仓库：[`Qwen/Qwen4-35B-A3B`](https://modelscope.cn/models/Qwen/Qwen4-35B-A3B)
- 固定仓库 commit：`04cbdb17f3178938b2528c7056c7115056fa285c`
- 下载路径：`/root/Workspace/3D-Lookup/models/Qwen4-35B-A3B-BF16`
- 下载命令采用 ModelScope CLI 原生形式：
  `modelscope download --model Qwen/Qwen4-35B-A3B --revision <sha> --local_dir <path> --max-workers 8`
- 下载文件约 105.9 GiB；此快照已经下载在旧临时目录 `/root/Workspace/3D-Lookup/models/Qwen4-35B-A3B`，**先完成 checksum/config/index 验收，再在同一文件系统 rename 为上方路径**，不要再重下。

ModelScope 每个文件的 SHA-256 可从该 revision 的 `/repo/files?Revision=<sha>&Recursive=true&root=` 返回值取出。上游模型快照实际含 33 个 weight shards；官方分片大，按总 bytes/hash 清单验收而非只检查进程退出码。

## Step 2：只量化路由专家，输出硬链接友好的模型副本

`deploy/3090/quantize_qwen4_w4a16.py` 用安装 vLLM 的 PyTorch/CUDA、`safetensors` 与 `compressed-tensors.pack_quantized.pack_to_int32`，对 `model.language_model.layers.*.mlp.experts` 的 `gate_up_proj` 与 `down_proj` 执行 **RTN symmetric INT4 W4A16、group_size=128**。不校准、不读训练数据，不量化 router、GDN/QSA attention、shared expert、vision、embedding、LM head 或 PLE。默认 **不量化 MTP**，与 phase 1 无 MTP 起服一致。

量化产物在 `models/Qwen4-35B-A3B-W4A16`；未修改的官方 shard 以硬链接复用，专家所在 shard 将 BF16 非专家权重写入一个新 preserved shard，量化专家写入一个新 W4A16 shard。源快照保留；预计额外物理空间约 20–21 GiB（按产物实测为准）。目标目录必须为空。

```bash
ssh 3090 'bash /root/Workspace/3D-Lookup/project/deploy/3090/quantize-qwen4.sh'
```

脚本开始完整量化前先用独立小型 fake checkpoint 跑 CUDA pack/unpack 与 safetensors round-trip，检查 Marlin 的 N-first 形状、scale/shape 参数键、ignored mask、reference 权重反量化误差、index 对每个 key 的覆盖与硬链接 count；通过后再处理 40 层 checkpoint。若任何一个量化/loader合同失败，保留 BF16 源，不启动模型。

## Step 3：纯宿主 vLLM，Qwen4 config compatibility patch

3090 已安装并验证 vLLM 0.34.0 / PyTorch 2.14 CUDA 13 wheel，包内含完整 `Qwen4Exp` 核心/Marlin/PLE 代码，但该 checkpoint 用 `Qwen4MoeForConditionalGeneration` / `model_type=qwen4_moe`。部署脚本对当前 vLLM/Transformers 的两个注册表做**小范围兼容 alias patch**，将官方 `qwen4_moe` config 转为 vLLM 已实现的 `qwen4_exp` 等价 config，并把架构 alias 映射到其多模态 ConditionalGeneration 实现。每次启动前做 `AutoConfig`、vLLM `get_config`、registry、quantization Config 单测；不是把 BF16 误当作兼容版本。

不装 Docker，不升级 CUDA 驱动，也不 `pip install -U` 重建整套 torch/vLLM CUDA 栈。保留当前可用环境，锁定输出至 `logs/`。权重 patch 只放在专属 venv 的注册文件，不改全局 Python 或其他模型项目。

## Step 4：phase 1 起服

3090 的 GPU NUMA node 是 1；脚本自动读取 PCI bus → NUMA、仅挑同 node 六个**物理** CPU core 并在可用时通过 `numactl --physcpubind/--membind` 绑定。若本机缺 `numactl`，先提示安装或用 `taskset` CPU affinity；不伪装 `taskset` 也绑定了内存。

此 Agent 会给 Qwen 发多张真实图像，必须保留视觉 tower（不能用纯文本 `--language-model-only`）。首轮显存/并发保守参数：BF16 compute、FP8 KV、1.5 GB GPU KV pool、最多 32K context、6 images/request、每图 `max_pixels=1048576`、4 request slots。Native Engram/Ple `cpu_offload=true,disk_offload=false`，所有 BF16 PLE 全量 pin 到 RAM；KV native prefix offload 先用 32 GiB（确认 node-local 空闲后可测 64 GiB）。不启用 SSD/lazy PLE。关闭 expandable CUDA segments 与 native KV-offload 的已知冲突。

```bash
ssh 3090 'bash /root/Workspace/3D-Lookup/project/deploy/3090/serve-model.sh'
# 应保持远端服务监听 127.0.0.1:8000；本机另一个终端：
bash deploy/3090/connect-tunnel.sh
curl -fsS http://127.0.0.1:8000/v1/models
```

LLM Agent 在服务器本地经 `http://127.0.0.1:8000/v1` 请求 API，并在服务器本地 mesh 上执行。web UI 的模型状态经本机工作站的 SSH 隧道/API 检查。默认 native tool parser 只有在一轮 tool call/result 往返通过验收后才启用。

## Phase 2：有余量时再启 MTP=1

先完成 phase 1 中文、多图、Agent tool-call 和并发验收再碰 MTP。MTP 使用此 checkpoint 独立 `mtp.layers.0` BF16 权重或后续单独量化；只在日志证明显存剩余和预测格式正确后启动。用户提供的 `meta` 初始化 patch 不预先套用到不匹配的类路径；先在 vLLM 0.34.0 实测对应 Qwen4Exp MTP 代码的额外分配。

## 验收与记录

当前数字配额（19.4 GiB 模型权重、150K tokens、175–180 tok/s、>5K prefill）来自用户方案的估算/预期，**不是这台机器实测**。各个阶段记录启动日志、实际 `nvidia-smi`/各 NUMA `MemAvailable`、`/metrics` queue/running requests、TTFT、tokens/s、并发、视觉与显存峰值，再从 4 request slots 向上渐增；若模型 loader 不选 `CompressedTensorsWNA16MoEMethod` / Marlin，立刻停止，不接受 CPU MoE fallback。

- [ ] ModelScope revision 与文件 hash 清单正确；输出 hardlink/新 shard map 完整。
- [ ] fake checkpoint 的 pack/unpack round-trip、量化误差和 index/reference loader 检查通过。
- [ ] 模型 startup 的 Marlin/WNA16 kernel 路径已确认；GPU 上有 0 CPU offloaded experts。
- [ ] PLE 驻留 Host RAM，`cpu_offload=true`、`disk_offload=false`，NUMA local RAM 足够。
- [ ] 本机 SSH tunnel `/v1/models`；多图问答与严格 JSON 工具调用通过。
- [ ] 逐步测 1/2/4/8 并发，不把 `max-num-seqs` 设定值等于真实吞吐能力。
- [ ] MTP 作为 phase 2 独立实验。

参考：[ModelScope 官方快照](https://modelscope.cn/models/Qwen/Qwen4-35B-A3B) · [vLLM Qwen4 recipe](https://recipes.vllm.ai/Qwen/Qwen4-35B-A3B)。
