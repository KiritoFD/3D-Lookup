# 双机三服务解耦部署总览（`4094` + `3090`）

当前线上流式修复 Demo 采用**完全解耦的服务化架构**，迭代 Agent 工具、Prompt、检索或前端页面时只需重启轻量的 **CPU `server.py`（约 2 秒切进程）**，**绝不重启或重载 `GPU3` 常驻 `UniHIR` 服务**。

---

## 1. 系统拓扑

```mermaid
flowchart LR
    U["浏览器\nhttp://10.176.54.16:40302"] -->|"40302 → 5000\nHTTP + SSE"| S["4094 CPU Demo Server\nserver.py (CUDA_VISIBLE_DEVICES='')\nAgent + 检索 + 弹性网格 + 调框"]
    S -->|"127.0.0.1:6006 (40303→6006)\nPOST /api/dgl & /api/pipeline_ar"| G3["4094 GPU3 UniHIR Service\nunihir_service.py (常驻免重启)"]
    S -->|"127.0.0.1:8004\nL/R 交换不变空间复核 / 可选主 VLM"| G2["4094 GPU2 llama-server\nQwen3.8-27B (8/8 空间一致)"]
    S -->|"127.0.0.1:18000\nSSH 隧道"| T["SSH Tunnel (PID 64243)"]
    T -->|"→ 3090:127.0.0.1:8000"| Q["3090 FreeToken\nQwen4-35B-A3B (DFlash2, 4 并发)"]
    S -->|"CPU 只读"| C["158,201 文献库\n_merged_chunks.jsonl (201M)"]
```

---

## 2. 端口映射与资源红线

### 对外端口映射（`4094`）
| 宿主机端口 | 容器内端口 | 用途 | 状态 |
| ---: | ---: | --- | --- |
| **`40302`** | **`5000`** | **CPU Demo / Agent 编排前端与 SSE（`server.py`）** | 运行中 |
| **`40303`** | **`6006`** | **常驻 `UniHIR` 推理服务（`unihir_service.py`，GPU3）** | 运行中 |
| `40304` | `10000` | 预留（备用服务） | 空闲 |

> - Demo 网页：`http://10.176.54.16:40302`
> - UniHIR 健康检查：`http://10.176.54.16:40303/health`

### GPU 资源分配红线

| 主机 / 卡号 | 显存占用 | 归属与用途 | 运维规则 |
| --- | ---: | --- | --- |
| **`4094` GPU0** | 外部占用 | 外部任务 | **严禁触碰** |
| **`4094` GPU1** | 外部占用 | 外部任务 | **严禁触碰** |
| **`4094` GPU2** | `~18,613 MiB` | **`llama-server` `Qwen3.8-27B`（`127.0.0.1:8004`）** | 常驻（空间复核裁判 + `title` 重识 + 备选主 VLM） |
| **`4094` GPU3** | `~16,411 MiB` 初始 / `~22,631 MiB` 稳态（24 轮作业后） | **`unihir_service.py`（`--residency expert`, `6006`）** | **常驻服务，改 Agent/前端时禁止重启** |
| **`3090` RTX 3090** | `21.6–21.8 / 24 GiB` | `FreeToken Qwen4-35B-A3B` + 原有 `DiT-serving-S4` | **保留 `~2.3 GiB` 余量，勿动 DiT** |

---

## 3. 标准启动顺序

1. **在 `3090` 启动 `Qwen4-35B-A3B` FreeToken 服务**：见 [qwen4-3090.md](qwen4-3090.md)。
2. **确认 `4094 → 3090` SSH 隧道存活**（`127.0.0.1:18000 → 3090:8000`）：
   ```bash
   curl -fsS http://127.0.0.1:18000/v1/models
   ```
3. **启动 GPU3 常驻 `UniHIR` 服务（仅首次或改后段模型时启动）**：
   ```bash
   cd /root/Test
   CUDA_VISIBLE_DEVICES=3 PYTHONPATH=/root/Test:/root/Test/UniHIR \
   PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
   nohup python3 -u /root/Test/demo/restore_demo/unihir_service.py \
     --host 0.0.0.0 --port 6006 --residency expert \
     > /root/Test/demo/restore_demo/unihir_service.log 2>&1 < /dev/null &
   ```
4. **启动 GPU2 常驻 `Qwen3.8-27B`**：见 [demo-server-4094.md](demo-server-4094.md)。
5. **启动 CPU-only Demo 编排服务（随时可热重启，零 GPU 占用）**：
   ```bash
   cd /root/Test
   CUDA_VISIBLE_DEVICES="" PYTHONPATH=/root/Test:/root/Test/UniHIR \
   nohup python3 -u /root/Test/demo/restore_demo/server.py \
     --host 0.0.0.0 --port 5000 --unihir-endpoint http://127.0.0.1:6006 \
     > /root/Test/demo/restore_demo/server.log 2>&1 < /dev/null &
   ```

## 专题手册
- [qwen4-3090.md](qwen4-3090.md)：3090 FreeToken 并发与显存调优详情
- [demo-server-4094.md](demo-server-4094.md)：三服务启动命令、HTTP/SSE 接口与排障清单
- [../exp/agent-tools-tuning.md](../exp/agent-tools-tuning.md)：Agent 工具看图调优与双模型分工依据
