# Stele3D Metrology v4：局部 Nyquist 采样门控 + 二次稳健参考面与槽壁斜率确认

**日期**：2026-12-25  
**关联模块**：[stele3d/metrology.py](../../../stele3d/metrology.py) · [scripts/benchmark_metrology_v4.py](../../../scripts/benchmark_metrology_v4.py) · [tests/test_metrology_v4.py](../../../tests/test_metrology_v4.py)  
**原始数据**：[metrology_v4_benchmark.json](metrology_v4_benchmark.json)

---

## 1. 研究依据（Basis）

前期真实物理扫描预检暴露出原版 `Stele3D` 复核器（`v3`：`surface_base` 一次平面 + `5×5` / `0.25 mm` `grey_closing`）的两类结构性物理缺陷：

1. **窄窗沉降 vs 曲面误报两难**（[PHYSICAL_WEDGE_PREFLIGHT.md](PHYSICAL_WEDGE_PREFLIGHT.md)）：
   - `5×5` 形态学闭运算窗口（`0.25 mm`）远小于真实楔形/碑刻槽宽（`1.5–4.0 mm`），上包络直接沉入槽底，导致实测刻后 `W3Dge` 仅检出 **`9 / 50,400` 像素**。
   - 若直接放大闭运算窗口（`4–10 mm`），则一次平面无法吸收泥板/石碑的宏观拱曲（`±0.35 mm`），导致未刻的 `before` 曲面两侧爆发大量假阳性。
2. **采样分辨谬误**（[RELIEF_CALIBRATION.md](RELIEF_CALIBRATION.md)）：
   - 当局部原始三角面边长 $s$ 大于目标刻痕宽度 $w$ 时，线性插值网格完全漏采该沟槽的解析概率为 $P_{\text{miss}} = \max(0, 1 - w/s)$（例如 $w=0.60\text{ mm}, s=1.20\text{ mm} \Rightarrow P_{\text{miss}}=50\%$）。
   - 若未显式门控 $s$，粗网格漏采会被误判为“完好平滑石面（`intact_smooth`）”，进而错误否决正确候选题字（假 `rejected_intact_conflict`）。

---

## 2. 实验目的（Purpose）

构造不依赖单一笔画宽度窗口调参的物理复核算子 `Metrology v4`：
- 在 `0.40 mm – 4.00 mm`（`10×` 宽度跨度）弯曲石面刻痕上同时实现 **`> 80%` 深槽召回** 与 **`< 1%` 未刻曲面假阳性**；
- 引入基于真实命中小三角面局部边长 $s_{\text{local}}$ 的 **Nyquist 可分辨门控**，在 $P_{\text{miss}} > 0.25$ 时强制输出 `inconclusive_nyquist_undersampled`（诚实弃权），同时保持对真实平滑石面上错字假设的严格否决；
- 定义 `GeometricEvidenceBundle` 统一中间证据契约，衔接真实 3D 网格与 2D 拓片 `YD-Net` 支线。

---

## 3. 方法设计（Method）

1. **上偏稳健二次参考面（`surface_base_quadratic`）**：使用不对称 Huber IRLS（负残差降权 `neg_weight=0.12`）拟合二阶多项式 $(1, x, y, x^2, xy, y^2)$，完整吸收石面/泥板宏观穹隆或马鞍曲率，同时不被局部下凹刻槽拉低。
2. **物理槽壁斜率确认与 V 槽斜壁保护带（`extract_multiscale_relief`）**：
   - 计算去趋势后的真实物理凹深 $d_{\text{quad}} = \max(0, z_{\text{base}} - z)$ 与无量纲物理槽壁斜率 $\|\nabla z\|$（$\text{mm/mm} = \tan\theta$）；
   - 仅保留连通域 90% 分位边缘斜率 $\|\nabla z\|_{90} \ge 0.08$（$\approx 4.6^\circ$）且面积 $\ge 0.05\text{ mm}^2$ 的凹陷盆地；
   - 将已确认刻槽旁满足 $d_{\text{quad}} \ge 0.025\text{ mm}$ 且 $\|\nabla z\| \ge 0.08$ 的浅斜壁标记为 `groove_wall_guard`（过渡保护带），避免 V 形槽口浅坡被误算为“完好平石冲突”，而真正平坦无刻痕石面仍受 `intact_smooth` 严格惩罚。
3. **局部三角面边长 Nyquist 门控（`local_mesh_spacing_map` + `nyquist_resolvability_gate`）**：按像素读取命中原生三角面在相机平面的中位投影边长 $s_{\text{local}}$，计算 $P_{\text{miss}} = \text{clip}(1 - w_{\min}/s_{\text{local}}, 0, 1)$；超出 `max_p_miss=0.25` 的区域划归 `nyquist_unresolved`。

---

## 4. 对照实验结果（Results）

运行 `python scripts/benchmark_metrology_v4.py`（分辨率 `0.05 mm/px`，视窗 `280×180 = 50,400 px`）：

### 4.1 W3Dge 尺度弯曲表面宽楔形（`3.6 mm` 宽、`0.72 mm` 深、`0.35 mm` 穹隆弯曲）

| 方法 | 未刻 `before` 假阳性像素 (`FP%`) | 刻后 `after` 检出像素（真值 `≥0.15 mm` = `3,645`） | 深槽恢复率 | 复核裁决 (`after`) |
|:--|--:|--:|--:|:--|
| `Legacy v3`（一次平面 + `0.25 mm` 闭运算） | `0` (`0.00%`) | `32` | `0.88%` | `inconclusive_over_abraded`（漏检） |
| `Naive 4mm closing`（一次平面 + `4.0 mm` 闭运算） | `1,860` (`3.69%`) | `5,341`（含 `1,696` 弯曲侧翼误报） | `146.5%` | `supported_partial_residue`（但 `before` 误报） |
| **`Metrology v4`（二次曲面 + 槽壁斜率）** | **`0` (`0.00%`)** | **`3,645`** | **`100.0%`** | **`supported_partial_residue` (`conflict=0.00`)** |

### 4.2 跨尺度 V 槽不变性（弯曲穹隆上的 `0.40 mm → 4.00 mm` 刻槽，零窗口调参）

| 槽宽 / 槽深 (mm) | 真值深槽像素 | `Legacy v3` 恢复率 | `Naive 4mm` 恢复率 / 裁决 | **`Metrology v4` 恢复率 / 裁决 (`wall_slope_p90`)** |
|:--|--:|--:|:--|:--|
| `0.40 / 0.25` | `303` | `0.66%` | `713.5%` / `rejected` | **`100.0%` / `supported` (`0.823`)** |
| `0.60 / 0.30` | `505` | `0.40%` | `474.9%` / `rejected` | **`100.0%` / `supported` (`0.872`)** |
| `1.20 / 0.35` | `1,313` | `0.15%` | `243.0%` / `rejected` | **`100.0%` / `supported` (`0.583`)** |
| `2.40 / 0.50` | `3,333` | `0.42%` | `154.5%` / `weak` | **`100.0%` / `supported` (`0.417`)** |
| `4.00 / 0.65` | `6,161` | `0.88%` | `127.9%` / `supported` | **`100.0%` / `supported` (`0.333`)** |

### 4.3 未刻负控与错字证伪测试

| 负控场景 | `Legacy v3` FP% | `Naive 4mm` FP% | **`Metrology v4` FP%** |
|:--|--:|--:|--:|
| `0.45 mm` 弯曲穹隆（无刻痕） | `0.00%` | `10.11%` (`5,096 px`) | **`0.00%` (`0 px`)** |
| `0.35 mm` 马鞍曲面（无刻痕） | `0.00%` | `0.00%` | **`0.00%` (`0 px`)** |
| `0.35 mm` 穹隆 + `±0.035 mm` 粗糙扫描噪声 | `0.21%` (`108 px`) | `28.93%` (`14,582 px`) | **`0.00%` (`0 px`)** |
| 错字候选叠加于完好平石（证伪单测） | — | — | **`rejected_intact_conflict` (`conflict > 0.80`)** |

### 4.4 Nyquist 粗网格扫描（$w_{\min}=0.60\text{ mm}$，`max_p_miss=0.25`）

| 局部网格边长 $s_{\text{local}}$ (mm) | 解析漏采概率 $P_{\text{miss}}$ | 不可分辨占比 | 裁决 |
|--:|--:|--:|:--|
| `0.15 / 0.30 / 0.60 / 0.80` | `0.00 / 0.00 / 0.00 / 0.25` | `0.0%` | 正常评估（无刻痕时 `inconclusive_over_abraded`） |
| **`0.90 / 1.20 / 1.80`** | **`0.333 / 0.500 / 0.667`** | **`100.0%`** | **`inconclusive_nyquist_undersampled`（零假冲突）** |

---

## 5. 科学结论与边界（Scientific Conclusions & Scope）

1. **尺度解耦成立**：原版 `v3` 在宽楔形与窄 V 槽上漏检并非阈值问题，而是**一次平面参考面与固定窗口闭运算的结构耦合缺陷**。改用“上偏二次曲面去趋势 + 无量纲槽壁斜率确认 + V 槽斜壁保护带”后，无需按字号重调窗口，即可在 `0.4–4.0 mm` 跨越一个数量级的槽宽上同步实现 `100%` 深槽恢复与 `0.00%` 弯曲噪声负控假阳性。
2. **几何认识论闭环**：显式引入局部三角面边长 Nyquist 门控后，系统将“网格欠采样导致的不可见”与“完好石面证伪”严格分离。
3. **诚实边界**：本轮基准在受控合成曲面与解析采样反例上完成（`tests/test_metrology_v4.py` + 全部原有 `relief` 单测 `11/11` 通过）；当前环境直连 Zenodo 下载 `W3Dge` PLY 超时，真实 `W3Dge` 实扫与后续中国真实石碑扫描（`Stele3D-Pair-v1`）离线到位后需在同一套冻结参数下复跑确认，绝不在真实测试件上回调参数。
