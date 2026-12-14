# UniHIR Demo 前端

静态页面，无需构建。展示官方参数完整运行的输入/输出对比、样例图、管线分工说明与服务启动命令。

## 启动本页面

```bash
# 在仓库根目录执行
python -m http.server 8000 --directory demo/unihir
# 浏览器打开 http://localhost:8000/
```

也可直接用浏览器打开 `demo/unihir/index.html`（图片为相对路径）。

## 样例素材

| 文件 | 说明 |
|---|---|
| `assets/input_fs159.jpg` | 输入样例 FS_12_159_2 原图 |
| `assets/input_fs138.jpg` | 第二个输入样例 FS_12_138_2（待推理） |
| `assets/validation/4090_official50/` | 官方 50-step 输出、输入输出拼图、三联对比图（图已缩放至宽 1600） |
| `assets/validation/4090_expert10/` | 10-step 快速档输出 |
| `assets/validation/4090_smoke_hsr1/` 等 | 冒烟档输出 |

## 服务启动命令（与页面同步）

权重目录需包含 `model.safetensors`、`ae.safetensors`、`llm_config.json`、`vit_config.json` 及 tokenizer 文件（约 28 GiB，未入仓，放置到任意本地路径后用 `--model_path` 指向）。

4090 专家驻留推理（推荐，官方参数全程约 498 秒）：

```bash
cd UniHIR
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. \
python infer.py \
  --img_path examples/FS_12_159_2.jpg \
  --model_path /root/Workspace/UniHIR/UniHIR \
  --save_path ./results \
  --residency expert --ref_count 6
```

3090 远程 VLM（Qwen4-35B-A3B，OpenAI 兼容接口，32K 上下文）：

```bash
# 3090 上启动
setsid nohup bash /root/Workspace/qwen4-freetoken-mtp/runtime/serve-3d-lookup.sh \
  > /root/Workspace/qwen4-freetoken-mtp/runtime/serve-unihir.log 2>&1 &

# 4090 上经 SSH 隧道启用（仅 HSR 解码外包，草稿定位保持本地）
UNIHIR_REMOTE_VLM=1 CUDA_VISIBLE_DEVICES=0 PYTHONPATH=. \
python infer.py --img_path examples/FS_12_159_2.jpg \
  --model_path /root/Workspace/UniHIR/UniHIR \
  --save_path ./results_remote --residency expert --ref_count 6
```

多卡 legacy、快速冒烟等命令见 `UniHIR/README_CN.md` 的“服务启动命令”一节。
