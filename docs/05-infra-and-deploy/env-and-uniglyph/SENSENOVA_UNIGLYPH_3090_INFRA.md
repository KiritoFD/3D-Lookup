# SenseNova-U1.6 / UniGlyph 3090 部署与单字冒烟记录

日期：2026-12-15  
主机：RTX 3090 24GB（3090）。结论：**可以部署并完成单字清洗冒烟；推荐 Q6 full（有余量顾虑时用 Q4）。**

## 1. 3090 环境核验

| 项目 | 状态 |
|---|---|
| GPU | RTX 3090，24576 MiB，功耗上限 350W |
| 磁盘 | `/root/Workspace` 剩余约 3.8T |
| 内存 | 251GB（`balanced` 卸载的系统内存门槛无问题） |
| glibc | 2.31（manylinux_2_28 wheel 可用） |
| 既有服务 | Qwen4 VLM（freetoken，约 13.4GB）已按要求关闭；pred50k Gradio（约 1.1GB）未动、仍在运行 |
| 基础环境 | `/root/miniconda3/envs/s4_cpu_eval`：torch 2.7.1+cu126、transformers 4.57.6、diffusers 0.39.0、accelerate 1.16.0、sentencepiece 已有 |

## 2. 部署方式（与 4090 的差异）

* 代码与权重从 4090 经既有 SSH 别名直连 tar 传输：`SenseNova-U1/{src,pyproject.toml,LICENSE}`、GGUF 目录（Q6 16.62GB + Q4 12.28GB，字节数校验与 4090 一致）。
* 隔离 venv：`/root/Workspace/SenseNova-U1/.venv_cu126`（`--system-site-packages` 复用 s4_cpu_eval 的 torch），仅补装 `gguf`，再 editable 安装官方 `sensenova_u1`。
* 模型目录：`/root/Workspace/models/SenseNova-U1.6-GGUF`（含 config/tokenizer）。
* Pilot 数据：用 3090 本地 Round2 exact cache 在 `/root/Workspace/3D-Lookup/research_runs/uniglyph_sensenova_3090/pilot_24` 生成。

## 3. 显存、功率与速度实测（Q6 full，Gradio 共存）

| 指标 | 值 |
|---|---|
| 加载 | 17.1s，allocated 14.46GiB |
| 峰值 allocated / reserved | 17.66 / 19.76 GiB |
| 整卡占用（含 Gradio 1.1GB） | 约 21.7 / 24.5 GB，余量约 2.8GB |
| 功率 | 342–349W（上限 350W，利用率 72–89%） |
| chat（384 token 上限） | 180–196s/字 |
| 编辑（512，20 步） | 约 20.5s/字 |

判断：`chat` 的 `<think>` 长输出是主要瓶颈，且 384 token 仍被截断、结构化 JSON 未能解析（两字均记录 `understanding_error`）；编辑分支本身快且稳定。编辑质量：identity 字 composite IoU .938（误改 391px），poll_contact 字 composite IoU .917（direct .895）。本轮 `assisted` 实际等于“引导图 + 通用修复提示”，逐候选决定未生效。

## 4. 复现命令（3090）

```bash
PY=/root/Workspace/SenseNova-U1/.venv_cu126/bin/python
ROOT=/root/Workspace/3D-Lookup/project/tools/calligraphy_denoise/uniglyph
RUN=/root/Workspace/3D-Lookup/research_runs/uniglyph_sensenova_3090
export PYTHONPATH=$ROOT:/root/Workspace/3D-Lookup/project/tools/calligraphy_denoise/v2:/root/Workspace/3D-Lookup/project/tools/calligraphy_denoise/v3
$PY $ROOT/uniglyph_sensenova_poc.py \
  --model /root/Workspace/models/SenseNova-U1.6-GGUF \
  --gguf /root/Workspace/models/SenseNova-U1.6-GGUF/SenseNova-U1.6-8B-MoT-Q6_K.gguf \
  --model-format gguf \
  --manifest $RUN/smoke2.jsonl \
  --out $RUN/smoke_q6_full --mode assisted \
  --size 512 --steps 20 --vram-mode full \
  --max-new-tokens 384 --attn-backend sdpa
```

## 5. 结论与建议

1. 3090 可部署：Q6 full 与 Gradio 共存成立；若后续提高生成尺寸（1024/2048）或步数，建议改 Q4 以保留显存余量。
2. 先修理解分支输出：关闭/缩短 think、限制 128–192 token 并强制 JSON，再测 S1 vs S2；当前 3 分钟/字的 chat 不适合批量。
3. 编辑分支（20 步、512）已具备可用的单字清洗能力，composite 恒等区保护有效（direct→composite IoU 均上升）。
4. 3090 的 Qwen VLM 当前保持关闭（Gradio 未动）；恢复命令：
   `setsid nohup bash /root/Workspace/qwen4-freetoken-mtp/runtime/serve-3d-lookup.sh > /root/Workspace/qwen4-freetoken-mtp/runtime/serve-unihir.log 2>&1 &`
