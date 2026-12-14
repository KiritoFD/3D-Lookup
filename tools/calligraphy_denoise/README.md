# 书法单字去污 / 修复实验

本目录是 3D-Lookup 下的独立研究工具，不修改 DiT 训练清单、原图或 latent。输入统一为 256×256 白底黑墨灰度图；输出保留灰度，只有高置信缺陷区域会被改动。

## 文件

- `defects.py`：外来异物候选统计、可控合成退化、传统方法、IoU / 墨迹损伤 / 2px 容差骨架指标。
- `analyze.py`：全量 raw-binary 与 clean7 统计、原扫描抽样、合成对照、真实参考诊断、clean7 恒等安全测试。
- `train.py`：缺陷门控 + 有界残差 U-Net 的训练、验证、阈值扫描和真实脏图推理。
- `restore.py`：对单图或目录应用已训练 checkpoint，输出逐图改动报告。
- `evaluate.py`：在真实参考对与 clean7 恒等集上比较模型阈值和传统安全版。
- `test_defects.py` / `test_train.py`：标准库 unittest，无需 pytest。
- `configs/3090_pilot.json`：3090  pilot 配置。
- `run_3090.sh`：完整复现入口。

## 3090 运行

```bash
cd /root/Workspace/3D-Lookup/research_runs/calligraphy_denoise_20261215/tools
bash run_3090.sh
```

默认读取 `/root/Workspace/DiT` 的现有资产，所有结果写入：

```text
/root/Workspace/3D-Lookup/research_runs/calligraphy_denoise_20261215/
├── analysis/       # 分布、指标、审计样本、方法对照图
└── restore_net/    # 训练日志、checkpoint、验证指标、真实输出
```

环境需要 `numpy`、`opencv-python-headless`、`scikit-image`、`Pillow`、`torch`。3090 已验证环境：

```bash
/root/miniconda3/envs/s4_cpu_eval/bin/python
```

若训练中断，把 `configs/3090_pilot.json` 的 `resume` 设为已有的 `checkpoints/last.pt`；恢复时会从该 step 之后继续，并使用新的确定性样本索引。

单独运行某一阶段：

```bash
# 只跑分布与传统方法
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  /root/miniconda3/envs/s4_cpu_eval/bin/python analyze.py \
  --data-root /root/Workspace/DiT --out "$RUN_ROOT/analysis" --workers 48

# 只训练
/root/miniconda3/envs/s4_cpu_eval/bin/python train.py --config configs/3090_pilot.json

# 单元测试
/root/miniconda3/envs/s4_cpu_eval/bin/python -m unittest discover -q -p "test_*.py"

# 用训练结果批量修复单字
/root/miniconda3/envs/s4_cpu_eval/bin/python restore.py \
  --checkpoint "$RUN_ROOT/restore_net/checkpoints/best.pt" \
  --input /path/to/characters --output "$RUN_ROOT/inference" --threshold 0.7

# 真实参考 / clean7 恒等安全评估
/root/miniconda3/envs/s4_cpu_eval/bin/python evaluate.py \
  --checkpoint "$RUN_ROOT/restore_net/checkpoints/best.pt" \
  --features "$RUN_ROOT/analysis/raw_binary_features.csv.gz" \
  --output "$RUN_ROOT/restore_net/checkpoint_eval"
```

## 判定边界

1. `speck/fiber/blot/border` 是形态学候选，不是人工真值；合法顿笔、飞白、偏旁和草书连笔可能满足同一特征。
2. `fade` 单独建模为墨迹损失，不能靠删连通域修复。
3. 合成 benchmark 的目标图已知，适合比较算法，不代表真实脏图准确率。
4. raw→restoration_v2 只作为诊断参考，因为 restoration_v2 也是算法产物，不是独立真值。
5. clean7 恒等测试衡量“ presumed-clean 图被误改多少”；任何骨架召回下降都必须先解释再上线。
6. 当前模型是研究 pilot：合成退化上有效，但真实二值脏图上门控激活极低，尚不能自动回写训练集，也不替代 UniHIR 的页级定位。完整数据与结论见 `docs/CALLIGRAPHY_DENOISING_RESEARCH.md`。
