# HDR28K 样例与 HIRBench 获取说明

## 1. HDR28K 样例图

![HDR28K paired samples](hdr28k_pairs.png)

上图为 512×512 样例，列依次为 `original`（干净原图）、`degraded`（退化图）、`content`（文本内容图）、`char_mask`（二值损伤掩码）。
前四行为 `character_missing`、`ink_erosion`、`paper_damage degrade0`、`paper_damage degrade1`；后三行为 `test_image_only_damage` 中的退化图（该 zip 只有 degraded，无原图/掩码；对应 GT 可在前面三个主包的 `test/` 中找到）。

### 数据规模与格式

| 压缩包 | 大小 | 样本数（train/test） | 内容 |
|---|---:|---:|---|
| `character_missing.zip` | 4.4G | 5712 / 1426 | original/degraded/content/char_mask 四件套，512×512 |
| `ink_erosion.zip` | 3.8G | 5712 / 1426 | 同上，墨蚀退化 |
| `paper_damage.zip` | 7.4G | 11424 / 2852 | 同上，hole 退化 deg0/deg1 两档 |
| `test_image_only_damage.zip` | 1.6G | 5704 | 三类退化 test 的 degraded 图（无 GT） |

- `char_mask_images` 是 0/255 二值损伤区域掩码（抽样白区 3–7%）；
- 文件名为 `removal_/ink_/hole_ + M5_image_<id>_<x1>_<y1>_<x2>_<y2>[_degradeN]`，坐标/类型是 crop 信息，不是文字转写标签；
- 领域是印刷中文古籍页面（M5HisDoc 衍生），不是碑帖拓片，无 3D/单字 bbox/文字转写。

### 可用场景

- **适合**：局部修复定量评测（masked PSNR/SSIM、mask 外零改动）、损伤区域分割/检测、训练 agent 的独立 damage verifier、通用退化 OOD 测试。
- **不适合直接做**：碑帖字符识读 CER / submit precision（无字符 GT）、3D 检索指标（无 3D）。
- 使用 `degraded_images` 做 agent 输入时，不要把文件名（含退化类型/坐标）或 `char_mask` 泄露给模型。

## 2. HIRBench（UniHIR）是否有样例数据

**官方仓库没有随代码发布 HIRBench 标注/训练样例，必须申请授权后获取。**

- `UniHIR/examples/` 只包含两张推理示例图片：`FS_12_138_2.jpg`、`FS_12_159_2.jpg`；没有对应 GT/标注 JSON。
- `UniHIR/README.md` 的 HIRBench 表格标明 **Available upon application**，申请入口：`http://121.41.49.212:9000/`。
- 申请要求：通过实验室在线平台提交签署的申请；申请人须为大学/研究机构全职人员，建议单位公章（院系章也可）；列出/附上近六年与 OCR、历史文档分析/修复、文档图像处理相关的 1–2 篇论文；审核通过后提供下载链接。
- 审批通过后数据按 `HIRBench-DGL`（定位）、`HIRBench-HSR`（层级自修复）、`HIRBench-AR`（外观修复）三套发布，标注是 UTF-8 JSON（conversations + 相对图片路径），图片为分卷 zip（HSR inputs 6 卷、AR 3 卷等）。
- 因此当前本地能用的真实样例只有两张 JPEG；人工评测只能像 `manual_annot/manual_gt_FS159.json` 那样自行核对小集，或走正式申请拿到 HIRBench。
