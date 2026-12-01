# 数据下载与准入

| ID | 入口 | 当前状态 |
|---|---|---|
| AUX01 | [汉堡大学 8895 / CC0](https://www.fdr.uni-hamburg.de/record/8895) | `stele3d fetch aux01 --out data/raw/aux01`；MD5 `99a5b113be9bd47d81ee78cb63cdbbe3`，11,352,044 bytes；实测 GLB 45,000 三角面。纹理路径能看到疑似字迹，没确认无纹理几何足够读字；不是中国石碑。 |
| AUX01-PLY | [同记录的较大 PLY ZIP](https://www.fdr.uni-hamburg.de/record/8895/files/ChineseWoodPiece_ply.zip?download=1) | `stele3d fetch aux01-ply --out data/raw/aux01-ply --unpack`。已下载并通过校验，解包实测 **6,051,335 顶点 / 12,102,722 三角面**，已完成六向 CPU 渲染。颜色是顶点属性，与低模贴图表达不同，原始坐标也不同；不是两个独立文物。 |
| CN01 | [524 年元谧墓志](https://skfb.ly/6tEqL)，[馆方项目资料所在数据记录](https://zenodo.org/records/10302681) | 官方入口候选。用平台许可的下载渠道取得 GLB/OBJ，再核对网格、纹理和 AI 用途授权。未实测原网格。 |
| CN02 | [678 CE 佛与二菩萨造像碑](https://sketchfab.com/3d-models/stele-with-buddha-and-two-bodhisattvas-678-ce-bc2f4a5d73b54994953d1c62c9994e6f) | 工具访问返回 403。请用平台正常下载，核对实际许可、NoAI、铭文所在侧和真几何；不能用网页预览代替原网格。 |
| CN03 | [同一造像碑的低面版本](https://sketchfab.com/3d-models/votive-stele-buddha-and-two-bodhisattvas-e97f95d5781a4359b5a744b0cf0328fa) | 分辨率对照，不另算一个文物。 |
| CN04 | [赑屃驮碑](https://sketchfab.com/3d-models/republic-of-china-bixi-tuobao-stele-f4348ae7c034453bb982c1936a311d66) | 大型多面探索候选，网格细度、文字和权利待验收。 |
| AUX03 | [希腊 Relief inscribed stele，Zenodo](https://zenodo.org/records/20216135) · [GLB](https://zenodo.org/records/20216135/files/96562b41591a181590dd92ec1b1b84a6.glb?download=1) | 官方公布 MD5 `b71df23aa14843c90e07535db27e0c95`，CC BY-NC-SA 4.0；仅用于许可允许的研究，非中文碑刻。 |
| AUX05 | [SHREC 2026 Sample](https://shapevision.dcc.uchile.cl/cllull-shrec2026/) | 检查样例的 GT 网格和许可；原任务是多视重建，不是碑文识读。 |

[Bishui 碑刻扫描项目](https://i3mainz.hs-mainz.de/en/projekte/3d-sutren-web-atlas-china/) 与 [海德堡石经](https://www.hadw-bw.de/en/stonesutras) 有真实测量线索；[现场论文](https://www.isprs.org/proceedings/xxxviii/part5/papers/114.pdf) 的约 0.25 mm 是横向采样，不是文件的实测深度精度。没有将预览图、网页资产许可或论文描述当作可公开下载的原始几何。未联系数据持有人。英国图书馆甲骨模型部分发布载体有 NoAI 标签，不用作默认测试。

下载后用 `stele3d inspect` 生成 6 向灰材质、相对高程、法线、数字拓片、每面 4 个侧光及可选真实纹理。检查刻痕是否在多个无纹理条件、截面和足够密度中存在。保存原始文件及 hash、source URL、作者/机构、license、scale source 和质量结论。单位不明就不加 `--unit mm`；如文件坐标是米且需要毫米，请在有量纲依据时传 `--unit mm --scale 1000`。PLY 若只是点云，导入有意拒绝。对于 OBJ 或 glTF，解包到专用目录，配套文件需位于网格目录内；不会联网取材质。

合成输入只有三角网格。分别放置 `gt.json`、完好几何和 damage mask，非 B8 的 Agent 不加载。随机、非上下文可背诵的字符；基面、刻深、磨蚀、剥落、填充、裂缝和孔洞是可控工程数据，不是考古统计。公开结果按实体拆分，不能以两个网格版本当两个独立样本。
