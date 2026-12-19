# 双机部署总览（`4094` + `3090`）

当前线上流式修复 Demo 采用**双机分工**架构：`4094` 负责编排 Agent、文献检索、DGL/UniHIR 后段生成与 Web 前端；`3090` 仅通过 OpenAI-compatible HTTP 接口提供高速并发 `Qwen4-35B-A3B` VLM 推理。

---

## 1. 系统拓扑

```mermaid
flowchart LR
    U["浏览器\nhttp://10.176.54.16:40302"] -->|"40302 → 5000\nHTTP + SSE"| S["4094 Demo Server\nserver.py (PID 76532)\nCPU: Agent + 检索 + 弹性网格"]
    S -->|"CUDA_VISIBLE_DEVICES=3\n专家驻留"| G3["4094 GPU3\nUniHIR (DGL Draft + Full AR)"]
    S -->|"127.0.0.1:18000\nSSH 反向/本地隧道"| T["SSH Tunnel\n(PID 64243)"]
    T -->|"→ 3090:127.0.0.1:8000"| Q["3090 FreeToken\nQwen4-35B-A3B (DFlash2, bs=4)"]
    S -->|"CPU 只读"| C["158,201 文献库\n_merged_chunks.jsonl (201M)"]
```

---

## 2. 端口映射与资源红线

### 对外端口映射（`4094`）
| 宿主机端口 | 容器内端口 | 用途 | 状态 |
| ---: | ---: | --- | --- |
| **`40302`** | **`5000`** | **实时流式修复 Demo（`server.py`）** | 运行中 |
| `40303` | `6006` | 预留（TensorBoard / 备用服务） | 空闲 |
| `40304` | `10000` | 预留（备用服务） | 空闲 |

> 访问地址：`http://10.176.54.16:40302`

### GPU 资源分配红线

| 主机 / 卡号 | 显存占用 | 归属与用途 | 运维规则 |
| --- | ---: | --- | --- |
| **`4094` GPU0** | `~5,371 MiB` | 外部任务 | **严禁触碰** |
| **`4094` GPU1** | `~16,529 MiB` | 外部任务 | **严禁触碰** |
| **`4094` GPU2** | **`15 MiB`** | **保持空闲**（仅在临时复现 `Qwen3.8-27B` 时使用） | 用完即停 |
| **`4094` GPU3** | `~21,471 MiB` | `UniHIR`（`--residency expert`）常驻（DGL + Full AR） | **唯一允许 Demo 占用** |
| **`3090` RTX 3090** | `21,637–21,811 / 24,576 MiB` | `FreeToken Qwen4-35B-A3B` + 原有 `DiT-serving-S4`（`~2,330 MiB`） | **保留 `~2.3 GiB` 安全余量，勿动 DiT** |

---

## 3. 标准启动顺序

1. **在 `3090` 启动 `Qwen4-35B-A3B` FreeToken 服务**（默认已调优至 `12GiB MoE + GPU vision + bs=4`）：见 [qwen4-3090.md](qwen4-3090.md)。
2. **确认 `4094` → `3090` SSH 隧道存活**：
   ```bash
   # 在 4094 上检查 18000 是否转发到 3090:8000
   ss -tlnp | grep 18000
   curl -fsS http://127.0.0.1:18000/v1/models
   ```
3. **确认文献语料在两机就绪**（已同步，无需重复传输）：
   - `4094`: `/root/eval_work/results/qwen38_27b/_merged_chunks.jsonl`（`201M`，`158,201` docs）
   - `3090`: `/root/Workspace/stele_corpus/_merged_chunks.jsonl`（`201M` 备份）
4. **在 `4094` 启动 Demo Server（GPU3 独占）**：见 [demo-server-4094.md](demo-server-4094.md)。

---

## 4. 启动与推理耗时基线

| 阶段 | 耗时 | 说明 |
| --- | ---: | --- |
| 加载 `JointRetriever`（`158,201` docs） | `123–129 s` | 一次性常驻内存 |
| 加载 `UniHIR`（`--residency expert`, GPU3） | `163–181 s` | 一次性常驻 GPU3 |
| 单张拓片端到端（`2048×50`, `4并发`） | **`204–216 s`** | VLM 逐列（`34–40s`）与 DGL（`75–87s`）并行；`Full AR` 约 `104.5s` |
| 前端 `fitCanvas()` 实时叠字延迟 | 毫秒级 | 每读完一列立即 SSE 推到原图对应网格位置 |

## 专题手册
- [qwen4-3090.md](qwen4-3090.md)：3090 FreeToken 并发与显存调优详情
- [demo-server-4094.md](demo-server-4094.md)：4094 服务命令、SSE/API 接口、CSS 裁切坑位与排障清单
