# SenseNova-U1.6 / UniGlyph 4090 部署与冒烟记录

日期：2026-12-15  
主机：RTX 4090 24GB（4090，`/root/Workspace` 剩余约 1.6T）  
状态：**单字 Q6 full 端到端 smoke 已跑通；GPU 已释放，无残留计算进程。**

## 1. 资产与环境

| 项目 | 路径 / 版本 |
|---|---|
| 官方代码 | `/root/Workspace/SenseNova-U1`（OpenSenseNova/SenseNova-U1，main） |
| BF16 权重 | `/root/Workspace/models/SenseNova-U1.6-8B-MoT`（8 shards，33GiB / 35.07GB） |
| GGUF 权重 | `/root/Workspace/models/SenseNova-U1.6-GGUF`：`Q6_K` 16.62GB、`Q4_0` 12.28GB，含 config/tokenizer |
| Python 环境 | `/root/Workspace/SenseNova-U1/.venv_cu121`（Python 3.10.18，继承 `/opt/conda/envs/cu121` site-packages） |
| 关键版本 | torch 2.5.1+cu121、transformers 4.57.1、diffusers 0.37.1、accelerate 1.12.0、gguf 0.19.0、modelscope 1.40.1 |
| 原型代码 | `/root/Workspace/3D-Lookup/project/tools/calligraphy_denoise/uniglyph/` |
| Smoke 输出 | `/root/Workspace/3D-Lookup/research_runs/uniglyph_sensenova_4090/smoke_q6_full/` |

### 环境安装踩坑

1. 官方 `uv sync --locked` 要求 `torch 2.8.0+cu128` wheel（manylinux_2_28），4090 容器是 Ubuntu glibc 2.27，直接失败。改为基于已有 torch 2.5.1+cu121 创建 venv，通过清华源补装 transformers 4.57.1 / tokenizers 0.22.1 / accelerate 1.12.0 / sentencepiece，再 editable 安装官方包。
2. ModelScope 的 BF16 文件列表共 20 个，除 8 个 safetensors 外还必须包含 `merges.txt`；缺它会触发 Qwen2 tokenizer `TypeError: expected str... not NoneType`。
3. 官方 GGUF loader 需要 `diffusers>=0.37`；旧版 0.32.2 的 `load_model_dict_into_meta` 不接受 `device_map`，会报 `unexpected keyword argument 'device_map'`。升级到 0.37.1 后正常，加载 1116 tensors / 589 GGUFLinear modules。
4. GGUF 单连接下载约 10–20MB/s，改为 8 段并发 range 下载后拼接并校验精确字节数；临时 chunk 已删除。

## 2. 显存/速度实测

| 配置 | 显存 | 速度 / 功率 | 结果 |
|---|---:|---|---|
| BF16 `balanced` | ~7.8GB | 理解 5+ 分钟未返回（512 宽四视图、160 token 上限） | 太慢，已放弃 |
| BF16 `fast` + prefetch 8 | ~10GB | 同样过慢 | 已放弃 |
| GGUF Q6 `full` | 加载后 14.46GB；峰值约 20.7GB | 加载 26.8s；chat 53.3s（160 token 上限）；5 步 512 编辑 3.8s；70–79% util，287–323W | **跑通** |

Q6 full smoke 结果（identity_000，`歡`）：
- 候选 12 个；生成 512、5 步；总耗时 57.4s。
- direct IoU 0.9307，composite IoU 0.9451；composite 改动 345 像素。
- 说明：`chat` 输出带 `<think>` 且 160 token 被截断，未解析出 JSON（`understanding_error`）；生成分支正常。后续需要把理解输出预算提到 256–384，或在 prompt/stop token 上约束 `<think>` 后再跑控制集。

## 3. UniGlyph 原型

文件：
- `uniglyph_sensenova_poc.py`：单模型实例，`chat()` 理解、`it2i_generate()` 编辑、`interleave_gen()` 交错生成；支持 `direct/assisted/oracle/interleave` 与 `--gguf`、`--model-format gguf`、`--vram-mode full`。
- `cv_candidates.py`：CPU 提取孤立组件、薄附着突出、端点短缺口候选；四视图板与红/蓝引导图。
- `make_pilot.py`：从 Round3 exact-aligned 缓存生成 24 个控制样本（identity/poll_detached/poll_contact/bin_fade/bin_gap/phys_gap，各 4 个）+ 4 张真实图。
- `tests/test_uniglyph.py`：4 个 CPU 单测通过。

Q6 full 复现命令（4090）：

```bash
PY=/root/Workspace/SenseNova-U1/.venv_cu121/bin/python
ROOT=/root/Workspace/3D-Lookup/project/tools/calligraphy_denoise/uniglyph
RUN=/root/Workspace/3D-Lookup/research_runs/uniglyph_sensenova_4090
export PYTHONPATH=$ROOT:/root/Workspace/3D-Lookup/project/tools/calligraphy_denoise/v2:/root/Workspace/3D-Lookup/project/tools/calligraphy_denoise/v3
$PY $ROOT/uniglyph_sensenova_poc.py \
  --model /root/Workspace/models/SenseNova-U1.6-GGUF \
  --gguf /root/Workspace/models/SenseNova-U1.6-GGUF/SenseNova-U1.6-8B-MoT-Q6_K.gguf \
  --model-format gguf \
  --manifest $RUN/pilot_24/pilot.jsonl \
  --out $RUN/smoke_q6_full \
  --mode assisted --limit 1 --size 512 --steps 5 \
  --vram-mode full --max-new-tokens 160 --attn-backend sdpa
```

Q4 切换只需把 `--gguf` 换成 `SenseNova-U1.6-8B-MoT-Q4_0.gguf`，其余参数一致。

## 4. 清理与后续

- 已确认 GPU：`nvidia-smi --query-compute-apps` 为空，显存 15 MiB、利用率 0%、约 33W。
- 未进行全量 24–32 控制样本、S0–S3 消融、Q4/Q6 对比、FP8/分专家驻留；这些是下一步。
- 未修改 3090 服务、DiT 数据母版或任何正式训练权重。
- 保留资产：BF16 33GiB、GGUF 27GiB、SenseNova 代码 1.0GiB、uv 缓存 4.6GiB；如需回收磁盘可删除 `/root/Workspace/.cache/uv`（不影响推理环境）。
