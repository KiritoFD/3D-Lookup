# VLM v5 输出经适配器接入 UniHIR 下游 50-step 生成对照（4094 / GPU3）

日期：2026-12-18  
机器：4094（`b6242cc0ca4d`），GPU3；按用户要求停掉 GPU0/GPU3 的两个 Qwen 27B llama-server，只保留 UniHIR 实验使用 GPU3（GPU0 仍有 ~5.4 GiB 外部占用与外部利用率，未使用）。  
样例：`examples/FS_12_159_2.jpg`，1836×1033，SHA-256 `2cee1c950c2c608e5be76a390cabcfadfd7c60445f8e0a643612cdd6efa8f7a4`。

## 1. 上游 VLM 输出与适配器

- 选用人工 GT 上综合最好的 v5 arm：`g0_adaptive_tight`（本地 27B 列读 + adaptive/edge 局部工具、tight crop；manual GT 子集 23 提交 19 正确，precision/coverage = .826/.826）。
- 重新用生产 gate `col_or_local_erased` 导出，并对齐原语料 `guanfo287` 恢复繁体/异体原字形（`釋`、`說`、`難`、`眾`、`爾`、`華` 等）。导出 39 个 `submit` 槽位（全页 493 格，98 个 hold/blank 槽位）。
- 适配器严格检查 `disposition=submit` + 单字 `recovered_character` + 坐标范围/包含关系；旧账本无 disposition 不会进入 `text_merge`。
- 生成的 39 个字符（阅读顺序）：`雨尼中釋佛愚佛阿難慎汝說此色身爾眾從空而下殊佛子等華子坐竟白世尊欲說於生因緣唯`

## 2. 同图同 seed 生成结果

公共设置：seed 42，50 Flow steps/次生成，`residency=expert`，PyTorch SDPA `efficient,math`（未安装 `flash_attn`），`UNIHIR_SDPA_QUERY_CHUNK=128`，`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`。原 pipeline 结果来自同仓库 `docs/validation/paired_original_20261216/`（同一损毁原图，冻结原生 HSR `examples/FS_12_159_2.txt` 128 框）。

| 臂 | 框数 | 生成调用 | 聚合 Flow steps | Wall | 生成 token 估算 | 相对原图改动像素 | mask 外改动 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 原 Pipeline Full AR | 128 | 1 | 50 | 760.4s | 9,216 | 1,850,181 | — |
| 原 Pipeline Local AR（Phase A，512/48） | 128 | 20 | 1,000 | 1,100.8s | 24,832 | 481,177 | — |
| **VLM v5 Full AR** | 39 | 1 | 50 | 784.9s | 9,216 | 1,837,635 | — |
| **VLM v5 Local Phase A**（512/48，无 latent inpaint） | 39 | 12 | 600 | 459.8s | 12,288 | 164,126 | **0** |
| **VLM v5 Local Phase B**（768/96，latent inpaint + tone align） | 39 | 7 | 350 | 650.0s | 16,128 | 161,951 | **0** |

说明：

- wall 为模型加载之后的每个 mode 生成时间，不含模型加载和一次性的 ledger 构建。
- Phase A/B 的 mask 外改动由保存的 PNG 与原始 `before.png` 逐像素比较，允许区域按 `text_merge` 框复算 renderer ±2px pad + edit-mask border 2 + feather 6（±10px）得到；结果为 0，即 ROI 之外像素保持 bit-identical。
- 本轮未记录逐阶段峰值显存；当前专家驻留报告的常驻权重为 `und` 15.35 GiB / `gen` 16.61 GiB，运行期间 `nvidia-smi` 约 22.2 GiB used（含 allocator reserved / CUDA context / VAE 激活）。

## 3. 实际图像对照

![comparison](comparison_before_original_vlm_ar.png)

也可打开 [comparison.html](comparison.html)。放大字格示例（`尊` C27_R04、`佛` C17_R09、`雨` C14_R10、`尼` C14_R17）显示：

1. **VLM v5 Full AR** 在 39 个 VLM 框内恢复笔画，视觉上与同字格的原 Pipeline Full 接近；但只覆盖 39 框，页面其余 89 个原 HSR 框不在本次 VLM 范围内，不能宣称整页质量优于原 pipeline。
2. **VLM v5 Local Phase A** 与原 Pipeline Local（plain local）一样，部分字格留下灰色标准字/矩形 tile 伪影（如 `尊`、`佛`、`雨`）。
3. **VLM v5 Local Phase B**（latent inpaint）在这些放大字格中消除了灰色 tile 伪影，笔画恢复与 VLM Full 接近，同时仅改动约 16.2 万像素（原 full 的 8.8%，原 local 的 33.7%），且 mask 外零改动。
4. **VLM 39 框的 manual GT 子集**：23 个提交中 19 个正确（precision .826 / coverage .826）；全页 39 个 submit 中仍有少量错字/错损判定风险，但下游适配器不再把 hold/blank 或旧账本带入生成。

## 4. 产物文件

- `ledger.json`（39 submit 的重新 gate 后账本）
- `summary.json`（含 `text_merge`、预算、ROI 数）
- `run.log`（4094 实际生成日志）
- `vlm_full.png`、`vlm_local_phase_a.png`、`vlm_local_phase_b.png`
- `comparison_before_original_vlm_ar.png`、`comparison.html`、`comparison_stats.json`
- `crop_*_*.png`（6 个对照面板在 4 个相同 VLM 框的放大裁剪）

## 5. 复现命令

```bash
# 4094 /root/Test
python3 -m benchmarks.stele_joint_eval.prepare_vlm_ar_ledger \
  --ledger /root/eval_work/results/agent_v5_rollout4/g0_adaptive_tight/ledger.json \
  --chunks /root/eval_work/results/qwen38_27b/_merged_chunks.jsonl \
  --gate-mode col_or_local_erased \
  --output /root/Test/results/vlm_ar_ledgers/g0_adaptive_tight_col_or_local_erased

cd /root/Test && CUDA_VISIBLE_DEVICES=3 \
UNIHIR_SDPA_BACKENDS=efficient,math UNIHIR_SDPA_QUERY_CHUNK=128 \
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
python3 -u -m benchmarks.stele_joint_eval.run_real_vlm_ar \
  --image /root/Test/UniHIR/examples/FS_12_159_2.jpg \
  --ledger /root/Test/results/vlm_ar_ledgers/g0_adaptive_tight_col_or_local_erased/ledger.json \
  --output /root/Test/results/vlm_ar_experiment/g0_adaptive_tight_col_or_local_erased \
  --model-path /root/Test/UniHIR/UniHIR \
  --modes full local_phase_a local_phase_b \
  --num-timesteps 50 --seed 42 --residency expert \
  --roi-size 512 --context 48 --phase-b-roi-size 768 --phase-b-context 96
```
