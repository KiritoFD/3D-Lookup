# 02 · 物理仿真、3D 计量与实扫基准

本分支统合项目的**物理数据生成模型**、**真实 3D 网格计量前验**与**实扫评测基准**。

## 核心综合报告
- **[物理模拟问题深度思考与演进方案](./PHYSICS_SIMULATION_ANALYSIS.md)** — 深度剖析 6 大物理模拟瓶颈（盲去噪捷径、`P1-A` 不可辨识、`P2` 饱和、`eta` 边界、`W3Dge`/Nyquist 计量红线、2D/3D 观测同构）与 Physics V4 演进设计。

## 子目录索引
- **`simulator/`（4 篇 + `stele_sim_stats/` 4 JSON）**：`Fracture-Floor` V3 物理模拟器、V6.1 CPU/GPU 预实验与 128K `simkai sw=1` 构建详情。
- **`relief-metrology/`（8 篇）**：`DATA.md` 数据来源、`PHYSICAL_WEDGE_PREFLIGHT.md` 楔槽包络诊断、`RELIEF_CALIBRATION.md` Nyquist 采样与标定、以及尺度/歧义/残差/背面/视角前验。
- **`benchmarks-3d/`（5 篇）**：`BENCHMARK_STELE3D_V1.md`、`CPU_VERIFICATION.md`、`EVALUATION.md`、北魏元谧墓志前瞻协议与双臂盲测评测。
