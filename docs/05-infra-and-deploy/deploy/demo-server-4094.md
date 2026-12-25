# 4094 · 解耦三服务运维、接口与排障

当前服务拆分为三个独立进程：**改 Agent 工具、Prompt 或前端 HTML 时只需重启 CPU `server.py`，绝不重启 GPU3 `unihir_service.py` 或 GPU2 `Qwen3.8-27B`！**

---

## 1. 三个常驻服务启动命令

### A. GPU3 常驻 `UniHIR` 后端（`6006`，外网 `40303 → 6006`）
```bash
cd /root/Test
CUDA_VISIBLE_DEVICES=3 \
PYTHONPATH=/root/Test:/root/Test/UniHIR \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
nohup python3 -u /root/Test/demo/restore_demo/unihir_service.py \
  --host 0.0.0.0 --port 6006 --residency expert \
  > /root/Test/demo/restore_demo/unihir_service.log 2>&1 < /dev/null &
```
接口：
- `GET /health`：返回 `ready / load_s / uptime_s / jobs_completed`
- `POST /api/dgl`：执行 DGL Draft，返回 `draft_mask_b64`、`draft_image_b64`、`boxes`、`pixels`
- `POST /api/pipeline_ar`：渲染 `condition` + `Full AR` + `M0/M2/M4/M4_stele` + 自适应纸边掩膜

### B. GPU2 常驻 `Qwen3.8-27B`（`127.0.0.1:8004`，空间复核裁判 + 备选 VLM）
```bash
CUDA_VISIBLE_DEVICES=2 nohup /root/eval_work/llama.cpp/build/bin/llama-server \
  -m /root/eval_work/models/qwen38/Qwen3.8-27B-UD-Q4_K_S.gguf \
  --mmproj /root/eval_work/models/qwen38/mmproj-F16.gguf \
  --host 127.0.0.1 --port 8004 -ngl 99 -np 4 -c 32768 --flash-attn on --jinja --no-warmup \
  > /root/eval_work/qwen27.log 2>&1 < /dev/null &
```

### C. CPU-only Demo 编排服务（`5000`，外网 `40302 → 5000`）
```bash
cd /root/Test
CUDA_VISIBLE_DEVICES="" \
PYTHONPATH=/root/Test:/root/Test/UniHIR \
nohup python3 -u /root/Test/demo/restore_demo/server.py \
  --host 0.0.0.0 --port 5000 --unihir-endpoint http://127.0.0.1:6006 \
  > /root/Test/demo/restore_demo/server.log 2>&1 < /dev/null &
```

> 宿主机已映射 `40302 → 5000`（Demo 网页：`http://10.176.54.16:40302`）与 `40303 → 6006`（UniHIR 健康检查）。不传 `--unihir-endpoint` 时保留本机 GPU 直连回退模式。

### 默认内置样张（`self.samples`）
1. **`FS159`（默认首页）**：`觀佛三昧海經卷九叶二`（`1836×1033`，石纹较重，含 `C01` 标题「器」与 `C29` 同施主落款）
2. **`FS138`**：`觀佛三昧海經卷六叶二`（经典 2×2 对比页）
3. **`S5_00`**：合成拓片样例

### 关键默认参数
- **VLM 后端**：`qwen4_35b_3090`（`workers=4`, `plain_column`，失败自动退回半列）
- **网格定位**：`locate_grid(..., elastic_snap=True)` + `audit_grid_columns()`
- **提交门控**：`gate_mode="dgl_assisted"`（与 2×2 原版 `true_restore` 对齐；前端下拉可切换 `dgl_smart` / `col_or_local_erased` / `dgl_and_col`）
- **框裁切策略**：`use_tight_glyph_bbox=False`（统一字格框，根治 `21×54` 等残缺迷你字）
- **后段生成**：`Full AR 2048 × 50` steps，输出 `M0 / M2 / M4 / M4_stele`

---

## 2. 接口与 SSE 事件协议

- `GET /`：单页前端 `demo/restore_demo/index.html`
- `GET /api/status`：返回服务就绪状态、默认样张、后端列表与 GPU 状态
- `POST /api/jobs`：创建修复任务（支持内置 sample 或上传图片、切换 VLM / `gate_mode` / 步数）
- `GET /api/jobs/<job_id>/stream`：**SSE 实时流**（**显式发送 `Connection: close` 并设置 `self.close_connection = True`**，防止 `ThreadingHTTPServer` 长连接阻塞）。主要事件：
  - `stage`：阶段切换（`grid` / `col_read` / `dgl` / `align` / `local_verify` / `ooc_edge` / `full_ar`）
  - `grid`：网格与弹性吸附纠偏量（`shifts`）
  - `column` / `cell`：每读完一列立即推送字符与坐标，前端实时叠加在原图上
  - `ledger`：对齐后门控与提交框更新
  - `done`：输出 `condition.png`、`M4.png`、`M4_stele.png` 与 `ledger.json` 指标

---

## 3. 前端经典 Bug 复盘：底部裁切导致 SVG `R17` 错位

早期宽屏下前端出现“下面系统性错位、仿佛框全偏移”的假象（实际是 CSS 渲染 Bug，而非后端坐标错误）：
- **根因**：`.canvas-box` 设了 `max-height: 100%; overflow: hidden;`，在较矮视口下图片被底部裁掉 **`44 px`**，而 SVG 叠层仍按 100% 高度压缩，导致最底行 `R17` 向上漂移整整 1 行！
- **修复**（`demo/restore_demo/index.html`）：
  - 新增 JS `fitCanvas()`，按原图真实宽高比精确锁定容器像素宽高；
  - 容器加 `flex-shrink: 0`；
  - SVG 叠加层设置 `preserveAspectRatio="xMidYMid meet"`。
- 验证：修复后 `FS159` 与 `FS138` 全页 17 行网格像素级重合，无拉伸或裁切。

![早期合成图双计数与边界网格示意](../assets/demo/s5_grid_old.png)

---

## 4. 运维与排障速查表

| 现象 / 坑位 | 根因 | 正确处置 |
| --- | --- | --- |
| **`pkill -f server.py` 导致 SSH 命令自杀** | `pkill -f` 匹配到远程 `bash -c` 命令行自身 | 先 `ps -ef \| grep "[p]ython3 -u /root/Test/demo/restore_demo/server.py"` 拿到精确 PID，再 `kill -9 <pid>` |
| 重启时报 `Address already in use` | `cd && nohup ... &` 产生父 shell 与子 python 双 PID，旧子进程尚未退出或 GPU3 显存未释放 | 循环 socket `bind(("0.0.0.0", 5000))` 确认端口空闲 + `nvidia-smi` 确认 GPU3 归零后再启 |
| 报 `ModuleNotFoundError: benchmarks` 或 `UniHIR` | 缺失 `PYTHONPATH` | 启动必带 `PYTHONPATH=/root/Test:/root/Test/UniHIR` |
| `AttributeError: 'ExternalRepairRecord' has no attribute 'cell_bbox_px'` | `ExternalRepairRecord` 只有 `glyph_bbox_px` 与 `cell_bbox_1000` | `_render_condition()` 统一走 `attach_dgl_draft(..., use_tight_glyph_bbox=False)` |
| 边缘白块出现“只有字没有位置 / 迷你小字” | 旧版启用了 `use_tight_glyph_bbox=True`，把边缘局部墨迹紧裁成 `21×54` | 保持 `use_tight_glyph_bbox=False`，统一使用 `r.glyph_bbox_px` |
| SSE 流断连或浏览器挂起 | HTTP/1.1 keep-alive 复用阻塞 | 确保 SSE 响应头含 `Connection: close` 且 handler 设 `self.close_connection = True` |
| Windows PowerShell 跑 SSH Python heredoc 报错 | PowerShell 不支持 `<< 'PY'` 且 f-string 内 `\"` 会触发 `SyntaxError` | 本地用 `python -c` 或临时脚本；远端内联 Python 避免在 f-string 中写转义双引号 |
| 误把 `FS159` `C29` 压到白粉笔区 | 未带行号刻度，VLM 行号漂移 | 已内置 `_gutter_tick_strip()` 左栏无压字刻度 + OCR 优先 `start_row..end_row` |
