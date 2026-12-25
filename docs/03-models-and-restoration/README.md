# 03 · 核心深度模型与修复主线

本分支沉淀项目的**反演网络、扩散修复轻量化、轻量 U-Net 与历史去噪基线**的全部训练与消融记录。

## 子目录索引
- **`core-tracks/`（5 篇）**：
  - `stele-v71-yd-ds.md` — `YD-Net (15.83M) × DS (1.27M)` 512² 整片深度反演（P0–P5）与因果实锤。
  - `qwen21-compression.md` — `Qwen-Image-2.1-Turbo` 分辨率/Prompt/视觉塔压缩与纯 BF16 串行训练。
  - `internvlu-lora-and-std-unet.md` — `InternVL-U (4.3B)` B0 基线归档与 `STD-UNet v1 → StdAlignUNet v2` 因果诊断。
  - `dgl-joint-repair.md` — DGL 局部破损定位与联合修复记录。
  - `REPAIR_HANDOFF.md` — 修复管线交接协议。
- **`historical-denoise/`（3 篇 + `metrics/` 9 文件 + `visuals/` 5 图）**：早期书法拓片去噪调研与 Round 2 (3090) / Round 3 (4090) 评测产物。
