# GPU 显存无进程可见的专项诊断（4094 / b6242cc0ca4d）

日期：2026-12-18
节点：4094 SSH 容器 `b6242cc0ca4d`（NVIDIA driver 580.119.02 / CUDA 13.0，4× RTX 4090）

## 1. 现象

`nvidia-smi` 显示 GPU1/GPU2 显存被大量占用，但利用率 0%、功耗约 22–28W，`Processes: None`：

| GPU | 显存占用 | 0% 时功率 | 本容器可见进程 |
|---|---:|---:|---|
| 0 | 18725 MiB（其中 5371 MiB 外部/既有，13314 MiB 我们 FreeToken） | 24W | PID 41855 Freetoken worker |
| 1 | 16529 MiB | 22W | 无 |
| 2 | 20129 MiB | 26–28W | 无 |
| 3 | 18947 MiB（18924 MiB 我们 27B llama-server） | 29W | PID 39057 llama-server |

## 2. 已执行的只读诊断

1. NVML 进程表与容器进程表一致，只列出我们两个服务：
   - `nvidia-smi --query-compute-apps=pid,process_name,used_memory,gpu_uuid --format=csv,noheader`
   - 结果只有 41855 → GPU0、39057 → GPU3。
2. 容器内 `ps -eo pid,ppid,stat,args` 共 17 个进程，无 `Z`（zombie）进程；不存在其它 llama-server / python CUDA 进程。
3. 遍历 `/proc/[0-9]*/fd` 查找 `/dev/nvidia*`：
   - 只有 39057（llama-server）、41855（FreeToken worker）、41061（我们的 nvidia-smi 循环）打开 nvidia 设备节点；没有隐藏的 GPU1/2 占用者。
   - 注意：容器内 `/dev/nvidia2` 是设备 minor 映射，不代表物理 GPU2。`/proc/39057/fd` 下大量 `/dev/nvidia2` 对应的是 `nvidia-smi` 表中的物理 **GPU3**（39057 在 GPU3 行下，占 18924 MiB）。
4. `nvidia-smi -q -i 1` 与 `-i 2` 的 `Processes` 均为 `None`。
5. 尝试标准清理：
   - `nvidia-smi --gpu-reset -i 2` → `Resetting GPU 00000000:A1:00.0 is not supported.`（rc=3）
   - `nvidia-smi --gpu-reset -i 1` → `is not supported.`（rc=3）
6. 容器边界：
   - `/proc/1` 是容器 `sshd`，`/proc` 只有本 PID namespace 的 17 个进程；无 `/var/run/docker.sock`、无 containerd socket、无宿主 `/proc` 挂载。
   - 因此本容器不能通过 PID 或 `docker kill` 触及 sibling 容器/其它 PID namespace 进程。
7. 可用显存实测（2026-12-18）：
   - GPU2 `torch.cuda.mem_get_info(2)` ≈ **3.73 GiB free** / ~23.5 GiB total；不能容纳 27B（约 18.9 GiB）或 FreeToken 35B offload（GPU 侧约 13–18 GiB）。
   - GPU3 被 27B 服务占用；GPU0 由 35B FreeToken offload 使用（5.37 GiB 外部占用 + 13.3 GiB 我们的 worker）。

## 3. 结论与根因

- **不是本容器内的僵尸进程**：zombie 进程已释放所有资源，且本容器 `ps` 无 zombie；显存计数器来自 NVIDIA 驱动的设备全局计数，`nvidia-smi` 进程表只能看到/映射当前 PID namespace（或当前 container cgroup）中的进程。
- GPU1/GPU2 的 16.5/20.1 GiB 属于**其它 PID namespace / sibling container 的活跃或残留 CUDA context**（也可能是驱动侧未回收的 context）。本容器看不到其 PID，不能 `kill`；GPU reset 在该容器/驱动配置下不支持。
- 因此：
  - **不要 kill PID 39057**：它是 GPU3 上的 27B llama-server，杀掉只释放 GPU3 并中断 27B rollout，不会释放 GPU2。
  - GPU1/GPU2 无法在本容器内安全清理；若这些任务属于我们自己的其它容器，请到对应容器/宿主 PID namespace 中处理。

## 4. 宿主侧清理流程（需要宿主/对应容器权限）

在能够看到宿主 PID 的节点或目标容器内执行：

```bash
# 1) 找设备级占用（宿主 PID namespace）
nvidia-smi
sudo lsof /dev/nvidia* 2>/dev/null | head -50
sudo fuser -v /dev/nvidia[0-3] 2>&1 | head -50

# 2) 若确认是某个遗留 llama-server/python 容器进程
sudo kill -9 <host_pid>
# 或 docker exec <container> kill -9 <pid>
# 然后确认显存释放
nvidia-smi --query-gpu=index,memory.used --format=csv,noheader

# 3) 若所有 client 已退出但显存仍被驱动占用，且宿主支持 reset（容器内已确认 not supported）：
sudo nvidia-smi --gpu-reset -i <gpu_index>
# 仍无法回收时需重启对应容器/节点，或在宿主解绑/重绑 PCI 设备
```

## 5. 本节点运行约定

- GPU1 不是我们的资源，不调度。
- GPU2 目前仅剩 ~3.7 GiB，不可用于 27B/35B rollout；待宿主侧释放后才能利用。
- 当前长 rollout 仅使用：
  - GPU3（`127.0.0.1:8002`，Qwen3.8-27B，4 slots）
  - GPU0（`127.0.0.1:8003`，Qwen4-35B-A3B FreeToken offload，host RAM 专家库 16.2 GiB）

## 6. 关键命令记录

```bash
nvidia-smi --query-compute-apps=pid,process_name,used_memory,gpu_uuid --format=csv,noheader
nvidia-smi -q -i 1 | grep -A12 Processes
nvidia-smi -q -i 2 | grep -A12 Processes
nvidia-smi --gpu-reset -i 2
ps -eo pid,ppid,stat,args
for p in /proc/[0-9]*; do for f in $p/fd/*; do readlink $f 2>/dev/null; done; done | grep /dev/nvidia
python3 -c "import torch; print(torch.cuda.mem_get_info(2))"
```
