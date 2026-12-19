# 碑刻实时流式修复 Demo（`restore_demo`）

零外部 Web 依赖（Python 标准库 `ThreadingHTTPServer` + SSE），实时并行调度 **`4094` GPU3 UniHIR** 与 **`3090` `Qwen4-35B-A3B`（4 并发）**，每识别出一列立即通过 SSE 叠字渲染到原图上。

- **当前线上访问地址**：`http://10.176.54.16:40302`（容器内 `5000` 端口）
- **默认样张**：`FS159`（《觀佛三昧海經》卷九叶二），另内置 `FS138`（卷六叶二）与 `S5_00`（合成样例）

## 文件构成
- [server.py](server.py)：后端 HTTP/SSE 服务、弹性网格、并行 OCR + DGL、门控与 `Full AR` 渲染
- [index.html](index.html)：单页交互前端（`fitCanvas()` 等比锁定、实时叠字、门控/后端切换、原图/condition/`M4_stele` 对照）

## 快速启动（`4094` GPU3）

```bash
cd /root/Test
CUDA_VISIBLE_DEVICES=3 \
PYTHONPATH=/root/Test:/root/Test/UniHIR \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
nohup python3 -u /root/Test/demo/restore_demo/server.py \
  --host 0.0.0.0 --port 5000 --residency expert \
  > /root/Test/demo/restore_demo/server.log 2>&1 < /dev/null &
```

## 关键默认配方
- VLM 后端：`qwen4_35b_3090`（`workers=4`, `plain_column`, 失配回退半列）
- 网格定位：`locate_grid(..., elastic_snap=True)` + `audit_grid_columns()`
- 提交门控：`gate_mode="dgl_assisted"`（可选 `dgl_smart` / `col_or_local_erased` / `dgl_and_col`）
- 字框裁切：`use_tight_glyph_bbox=False`（避免边缘迷你残缺框）
- 边缘 OOC：`_gutter_tick_strip()` 左栏无压字行号刻度 + OCR 优先 `start_row..end_row`
- 后段生成：`Full AR 2048×50`（端到端 `FS138` **`216.4s`** / `FS159` **`214.9s`**）

## 详细文档
- 双机部署与端口/GPU 红线：[../../docs/deploy/README.md](../../docs/deploy/README.md)
- `3090` FreeToken 4 并发调优：[../../docs/deploy/qwen4-3090.md](../../docs/deploy/qwen4-3090.md)
- `4094` 接口协议、前端 CSS `fitCanvas()` 坑位与排障：[../../docs/deploy/demo-server-4094.md](../../docs/deploy/demo-server-4094.md)
- 实验结果图集：[../../docs/exp/fs138-showdown.md](../../docs/exp/fs138-showdown.md) · [../../docs/exp/fs159-grid-and-c29.md](../../docs/exp/fs159-grid-and-c29.md)
