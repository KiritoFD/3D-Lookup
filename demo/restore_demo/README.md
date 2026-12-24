# 碑刻实时流式修复 Demo（`restore_demo`）

零外部 Web 依赖（Python 标准库 `ThreadingHTTPServer` + SSE），实时并行调度 **`4094` GPU3 UniHIR** 与 **`3090` `Qwen4-35B-A3B`（4 并发）**，每识别出一列立即通过 SSE 叠字渲染到原图上。

- **当前线上访问地址**：`http://10.176.54.16:40302`（容器内 `5000` 端口）
- **默认样张**：`FS159`（《觀佛三昧海經》卷九叶二），另内置 `FS138`（卷六叶二）与 `S5_00`（合成样例）

## 文件构成
- [server.py](server.py)：**CPU-only** 编排后端（HTTP/SSE、弹性网格、并行 OCR、调用远程 `6006` UniHIR 与双 VLM 路由）
- [unihir_service.py](unihir_service.py)：**GPU3 常驻** `UniHIR` HTTP 推理服务（`port 6006`，外网 `40303→6006`；`/health`、`/api/dgl`、`/api/pipeline_ar`）
- [index.html](index.html)：单页交互前端（`fitCanvas()` 等比锁定、交互式 `3×` 放大镜、实时叠字、门控/后端切换）

## 快速启动（解耦三服务，`4094`）

```bash
# 1. GPU3 常驻 UniHIR（改 Agent/前端时绝不重启！）
CUDA_VISIBLE_DEVICES=3 PYTHONPATH=/root/Test:/root/Test/UniHIR \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
nohup python3 -u /root/Test/demo/restore_demo/unihir_service.py \
  --host 0.0.0.0 --port 6006 --residency expert \
  > /root/Test/demo/restore_demo/unihir_service.log 2>&1 < /dev/null &

# 2. CPU-only Demo 编排服务（0 MiB GPU，可随时热重启）
CUDA_VISIBLE_DEVICES="" PYTHONPATH=/root/Test:/root/Test/UniHIR \
nohup python3 -u /root/Test/demo/restore_demo/server.py \
  --host 0.0.0.0 --port 5000 --unihir-endpoint http://127.0.0.1:6006 \
  > /root/Test/demo/restore_demo/server.log 2>&1 < /dev/null &
```

## 关键默认配方
- VLM 后端：`qwen4_35b_3090`（`workers=4`, `plain_column`, 失配回退半列）
- 网格定位使用 `locate_grid_v8`。台账定稿后，单字优先用 DGL 蓝块外接框，连片按字距切分，再做一对一匹配。点击字格可查看白色虚线标出的回填范围。
- 默认采用 `gate_mode="dgl_smart"`。视觉完整且读字与文献一致时，蓝色覆盖率至少达到 `min_blue=0.35` 且匹配到独立蓝框才提交。仍可选 `dgl_assisted`、`col_or_local_erased` 或 `dgl_and_col`。
- 单字上下校框默认开启。蓝框匹配后，逐字检查上沿、下沿和邻字，VLM 对可行候选交换左右位置复核。点击字格可查看最终纵向位移。请求传入 `glyph_y=false` 可保留校框前的结果。
- Qwen 的损伤分档只使用最终单字框内的原图亮像素比例，旧台账的 VLM 评分不参与生成。重度字按单字框宽高各 1.2 倍回填，轻中度使用约两字宽的渐变窗口。
- 边缘 OOC：`_gutter_tick_strip()` 左栏无压字行号刻度 + OCR 优先 `start_row..end_row`
- 后段生成：`Full AR 2048×50`（端到端 `FS138` **`216.4s`** / `FS159` **`214.9s`**）

## 详细文档
- [蓝框定位、图像损伤分档与 Qwen 2.1 回填](../../docs/exp/dgl-joint-repair.md)
- 双机部署与端口/GPU 红线：[../../docs/deploy/README.md](../../docs/deploy/README.md)
- `3090` FreeToken 4 并发调优：[../../docs/deploy/qwen4-3090.md](../../docs/deploy/qwen4-3090.md)
- `4094` 接口协议、前端 CSS `fitCanvas()` 坑位与排障：[../../docs/deploy/demo-server-4094.md](../../docs/deploy/demo-server-4094.md)
- 实验结果图集：[../../docs/exp/fs138-showdown.md](../../docs/exp/fs138-showdown.md) · [../../docs/exp/fs159-grid-and-c29.md](../../docs/exp/fs159-grid-and-c29.md)
