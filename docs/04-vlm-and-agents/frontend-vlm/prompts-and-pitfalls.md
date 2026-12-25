# Prompt 设计规范与常见踩坑

## 1. 四类图像输入模板的实测取舍

| 场景 | 推荐图像样式 | 实测教训 |
| --- | --- | --- |
| 正文列初读（`Qwen4`） | **无框双联纯净列条**（左原图，右 `autocontrast`，2× 放大） | `~2.0–2.8s/col`；**在噪点列画彩色/梯度能量框反而诱导 `Qwen4` 编造儒家引文** |
| 正文列行号失配回退 | **红字编号半列**（`_read_column_half`） | 当 `len(plain_chars) != len(col_cells)` 时只回退该单列，兼顾速度与防错位（`C27/C28` 稳达 17/17） |
| 边缘标题列 `C01` | **带编号半列初读 + 纯净双联 `ooc_edge` 精读** | 边缘列几乎从不顶着 `R01` 开始；用 `plain_column` 强贴 `R01` 会导致整列上移 2 行（见 `FS159`） |
| 边缘落款列 `C29` | **左栏外刻度双联条（`_gutter_tick_strip`）** | 刻度与 `R01–R17` 只画在**左侧空白栏**（**零红线压字**）：在红线压字版里 `Qwen4` 曾把 `主` 误看成 `車`，移至左栏外后 `FS159` 与 `FS138` 均一次读准 `施主陳國別駕` 并返回精确 `start_row..end_row` |

## 2. 六大实战踩坑与工程对策

1. **重复 JSON / 尾部废话导致 `JSONDecodeError: Extra data`**：
   - `Qwen4-35B-A3B` 偶尔在第一个 JSON 对象后继续吐第二个对象或解释文字。
   - **对策**：`_safe_chat_json()` 使用 `json.JSONDecoder().raw_decode(s, s.find("{"))` 截取首个合法 JSON 对象，并带 1 次自动重试。
2. **上下文中毒（Context Poisoning）**：
   - 向 `colophon`（`C29`）注入经文或译者 `marker_snippet`（含 `東晉天竺三藏佛陀跋陀羅譯`）会直接污染落款识别。
   - **对策**：按角色严格隔离——`title` 只给 `doc_title + 真实卷号`（不含译者），`colophon` **零经文注入**。
3. **强制补字（擅加「第」「卷」「經」）**：
   - `FS138 C01` 实刻 `觀佛三昧海經六 二`（无「第」）；`FS159 C01` 实刻 `觀佛三昧海九 二 器`（无「經」）。
   - **对策**：Prompt 明令禁止擅加未刻的「經/卷/第」，且 `_place_ooc_groups_on_real_ink` 依据 `_detect_title_glyph_runs()` 的真实刻字行长度做保护裁剪。
4. **强噪前缀幻觉（`Qwen4` 特有）**：
   - 在刚性网格偏右、未加行号刻度的旧版 `FS159 C29` 上，`Qwen4` 反复把上方白斑噪点编造为 **`源十七字度木`**，且偶把 `別駕` 误写为 **`別乘`**。
   - **对策**：弹性网格对齐 `C29` 列心 + `_gutter_tick_strip` 明确要求跳过空白/白斑噪点只输出连续落款段落 + 明示官职常见「`主`（非`車`）」「`駕`（非`乘`）」、四字纪年常见「`年`（非`等`）」。
5. **候选顺从翻转（Confirmation Bias）**：
   - 将检索候选直接喂给 VLM 做 `verify_recheck` 时，`Qwen3.8-27B` 翻转率达 `33.3%`（P1-A 12 例中 4 例），反复触发 **`釋迦牟尼 → 釋迦迦尼`**。
   - **对策**：研究线（v6/v7）已严格隔离 `independent_obs` 与 `conditioned_verifications`，后续可合入 Demo 的局部复核环节。
6. **简化字泄漏 & Ext-B 生僻字豆腐块**：
   - `finalize_ledger` 与 `_place_ooc_groups_on_real_ink` 均通过 `prefer_traditional_glyph(..., allow_unambiguous_s2t=True)` 统一收敛繁体/异体，当前线上全次实测 **`simplified_only = 0`**；
   - PIL 绘图用 `msyh.ttc` 缺 Ext-B/D 字形（如 `𢙉/𭴾/𠝹`），叠加标注说明时用文字描述避开方块乱码。
