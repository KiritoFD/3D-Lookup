# 06 · 实验锁定件（JSON）与分层可视化图表库

本分支存放全部机器可读实验锁定/回放 JSON 与历次实验的高清对比图，严格遵守每目录 ≤ 10 文件的分层纪律。

## 子目录索引
- **`experiment-json/`**：
  - `yuanmi/`（10 文件）：元谧墓志盲测输入清单、SHA-256 锁定件（`yuanmi_holdout_lock_v1.json`，供 `scripts/run_yuanmi_verifier.py` 与 `scripts/score_yuanmi_review.py` 调用）、双臂回放与逐槽评分。
  - `relief-physics/`（8 文件）：`W3Dge` 物理楔槽、Tanum 实扫、浮雕歧义/尺度/采样/残差归因 JSON。
- **`figures/`**：
  - `sim-and-demo/`：`demo/`、`stele-sim/`、`ggl/`
  - `generation/`：`gen-qwen21/`、`gen-internvlu/`、`gen-stdunet/`
  - `stele-cases/`：`fs138/`、`fs159-cond/`、`fs159-grid/`
  - `agent-and-eval/`：`exp-audits/`、`exp-bagel-hsr/`、`exp-roi-tools/`、`exp-edge-v8/`、`exp-edge-v92-v93/`、`exp-edge-v94/`
