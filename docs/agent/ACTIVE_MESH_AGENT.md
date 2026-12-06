# Active Mesh Evidence Agent V2

按 [agent_arch.md](../../agent_arch.md) 落地的单 Agent 实现：模型决定看哪里、看多细、要什么几何信息、何时停止；程序保证每个数值、每张图、每个 ID 都来自真实网格。

## 1. 已实现的部分

| 架构要素 | 实现位置 | 说明 |
|---|---|---|
| Agent 执行循环 | `stele3d/active/runtime.py` | 单 Agent；预算、停止条件、终端状态、主机升级（连续失败后由宿主执行一条只读查询） |
| 原生几何查询 | `stele3d/active/geometry.py` | `query_region` / `query_surface` / `query_topology` / `measure_relief` / `query_visibility` / `compare_regions` |
| 假说与反证 | `geometry.propose_hypothesis` / `geometry.verify_hypothesis` | 候选字由宿主字体渲染成掩膜，再用**原生浮雕**打分；只做诊断，不改 `observed_text` |
| 组合查询 | `geometry.execute_plan` | 1–8 条只读几何查询，无任意代码、无网络 |
| 持久空间记忆 | `stele3d/active/memory.py` | 由 SQLite 状态投影：surface/region/glyph/damage/hypothesis/evidence，含宿主分配的 ID |
| 假说驱动排序 | `stele3d/active/planner.py` | 可解释启发式（缺口、未读字位、开放假说、损伤量测），输出 `expected_information_gain` 与 `relative_cost` |
| 轨迹导出 | `stele3d/active/trajectory.py` | `active_trajectory.json`（含每一步动作、结果、图像、推荐动作） |
| 单文件演示 | `stele3d/active/demo.py` | `scripts/build_active_demo.py` 生成内嵌 JPEG 的离线 HTML |
| 推理强度 | `stele3d/adapter.py` | `--reasoning-effort off/low/high/xhigh`，不再无条件关闭 Thinking |

保留原有确定性能力：三角面回投、`view_id` 证据绑定、`validity` 无命中图、证据哈希、`ledger.sqlite` 事实源、原网格只读校验。新增工具**不**写入网格。

## 2. 命令

```bash
# 服务器上（模型与网格都在 3090）
export STELE_API_KEY=$(head -n1 /root/Workspace/qwen4-freetoken-mtp/runtime/qwen4-api.key)

python -m stele3d run \
  --mesh data/active/curve01/input.ply --unit mm \
  --endpoint http://127.0.0.1:8000/v1 --model qwen4-35b-a3b \
  --model-revision qwen4-ft-0.2.3 \
  --agent active --arm B6 --tiles 1 \
  --max-calls 20 --max-images-turn 4 --max-pixels 80000000 \
  --output-tokens 1400 --timeout 300 \
  --active-goal "先量测原生几何，再判断哪些字位真实存在刻字" \
  --out runs/active-curve01

# 轨迹 → 单文件演示
python scripts/build_active_demo.py --runs runs/active-curve01 runs/active-geometry-demo \
  --out demo/active-agent.html
```

`--agent classic`（默认）保留原有 B0–B9 与 B6 Director 路径，历史实验可复现。

## 3. 本轮实测（RTX 3090，Qwen4-35B-A3B UD-IQ4_XS + DFlash2）

| 轨迹 | 模型 | 状态 | 步数 | 图像 | 视觉像素 | 耗时 | 无效/重复 | 登记字位 | 假说/反证 |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `active-curve01` | qwen4-35b-a3b | resolved | 20 | 40 | 1.44 M | 92.4 s | 5 | 16 | 0 / 0 |
| `active-plain01` | qwen4-35b-a3b | budget_exhausted | 16 | 31 | 4.40 M | 57.0 s | 4 | 0 | 0 / 0 |
| `active-geometry-demo` | 脚本动作（几何真实） | ambiguous | 9 | 20 | 7.10 M | 5.1 s | 0 | 1 | 1 / 2 |

`active-geometry-demo` 的原生几何结果（真实计算，非模型自述）：区域 178,085 个原三角面、495,799 条边界边、`measure_relief` 凹深 0.209 mm、连续性 0.112，随后对候选「天」「夫」各做一次宿主浮雕反证，最后以 `ambiguous` 结束而不是编字。

模型推理：DFlash2 单卡暖机后实测约 135 tok/s 解码；服务显存约 22.2 / 24.6 GiB；PLE 常驻主机内存。

## 4. 诚实结论与局限

1. **4-bit Qwen4 能完成整碑六面调查**：`active-curve01` 自主走完 6 个面、登记 16 个字位并正常 `finish`，无幻觉补字（未读一律 null）。
2. **但它不擅长多工具几何规划**：`active-plain01` 反复调用同一个 `query_surface`，被 `LOOP_DETECTED` 与宿主升级打断后仍未转向，最终预算耗尽。这正是方案里「Phase 1 先测模型上限」要暴露的问题，而不是 harness 失败。
3. **因此新增三道主机护栏**：同一查询重复三次 → `LOOP_DETECTED`；连续三次失败 → 宿主代为执行一条**只读**查询；相同幂等查询命中缓存并显式标注 `cached`。宿主从不代填文字或分类。
4. **未做**：真实碑刻盲测、渲染模态消融、反事实替换、Scene Memory 跨会话复用、原生 Mesh Token。这些仍属方案里的后续阶段。

## 5. 复现与校验

```bash
python -m unittest discover -s tests -p 'test_active_agent.py' -v   # 3 项：策略/几何/轨迹
python -m unittest discover -s tests -v                             # 全量 70 项
```

`tests/test_active_agent.py` 用脚本化 adapter 覆盖：策略接受哪些只读工具、六类几何查询的返回契约、轨迹 JSON 结构、以及 `finish resolved` 在有未观测必需区域时被拒绝。

## 6. 演示页

`demo/active-agent.html` 为单文件离线页（2.4 MB，内嵌 120 张 JPEG），三条轨迹可切换，逐步显示「决策时可见的证据」与动作/结果 JSON；绿色标签是真实模型调用，橙色标签是脚本动作配真实几何计算。
