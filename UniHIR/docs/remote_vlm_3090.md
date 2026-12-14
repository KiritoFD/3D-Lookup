# 3090 远程 VLM 服务（Qwen4-35B-A3B via SSH 隧道）

## 架构

理解类工作从 4090 的 BAGEL und 专家卸载到空闲的 3090：

- **3090**：常驻 FreeToken 部署的 Qwen4-35B-A3B（UD-IQ4_XS GGUF + mmproj 视觉投影 + DFlash2 投机解码），OpenAI 兼容 API，32K 上下文。启动脚本为既有 `serve-3d-lookup.sh`（127.0.0.1:8000，`max_running_requests=1`）。
- **4090**：只保留 BAGEL 预填（KV cache 条件不可替代）与 Flow 生成。草稿文本、HSR 反思文本、单字核验等解码量大的部分改走远程 VLM。
- **网络**：3090 为容器环境、端口未发布，两机直连 TCP 被拒；4090 通过既有 SSH 密钥（`~/.ssh/id_ed25519_to3090`）建 `ssh -L` 隧道到 `127.0.0.1:18000`，延迟可忽略。

## 启动与重启

3090（模型首次加载约 3 分钟，期间请求返回 503 `model is still loading`）：

```bash
setsid nohup bash /root/Workspace/qwen4-freetoken-mtp/runtime/serve-3d-lookup.sh \
  > /root/Workspace/qwen4-freetoken-mtp/runtime/serve-unihir.log 2>&1 &
```

4090 侧客户端自动建隧道，见 `modeling/external_vlm.py`（环境变量可覆盖主机、端口、密钥与本地端口；`UNIHIR_VLM_URL` 可直连已有服务）。

## 实测（4090 客户端经隧道调用）

| 任务 | 用时 | 备注 |
|---|---:|---|
| 整页转写（官方示例页，1919 prompt token） | 11.8 s | 关思考模式，438 completion token，`finish=stop`；文本质量与 BAGEL 草稿文本相当或更好 |
| 整页转写（开低推理） | 23.1 s | 推理 token 占满配额时截断正文，默认应关思考 |
| 单字核验（256px，`verify_char`） | 2.2 s | 关思考后 33–44 completion token；开思考时 4–18 s 且波动大，个别字反而误识 |

注意事项（实测教训）：

- **必须发 `chat_template_kwargs: {"enable_thinking": false}`**，否则推理链吃掉输出配额且拖慢数倍；客户端默认已关。
- **极性不要问 VLM**：样本中模型把白底黑字误判为黑底白字；极性由角点像素经典判定。
- **残损判断不可单独信任**：合成块状擦除的「瘦」被读成「度」且报 `damaged=false`。VLM 核验只作字形识别与标签一致性证据；破损定位仍走经典 mask 估计，修复候选须过 DiT 既有门禁。
- 服务为单请求并发（`max_running_requests=1`）；批量单字核验需串行排队。量大时可另起 Qwen3-VL-8B 服务分担简单核验，35B 留给整页与难例。

## 与 UniHIR 页级管线的结合点

`InterleaveInferencer.gen_text` 的三类调用均可外包，BAGEL 侧只需对返回文本做常规 `update_context_text` 预填（便宜），无需生成 KV：

1. 草稿文本（原 2760 token / 129 s）：对原图+草稿定位图发整页转写+破损定位请求，要求输出与现行 `<|box_start|>...` 兼容的框格式；解析失败时回退本地解码。
2. HSR 每轮文本（原每轮 316–551 token）：输入当前标注图与上轮结果文本，输出修正说明，再走现有 `merge_ocr_texts`。
3. 最终 AR 阶段的文本是硬编码句子的预填，不涉及解码，保持本地。

预期页级总时从 498 s 降至约 350 s 以内（省去约 220 s 解码，远程整页调用约 12 s/次、HSR 约 6 次），且 4090 在文本阶段可卸下 und 权重、只为 Flow 常驻生成专家。

## 与 DiT 单字清洗的结合点

- ② 核验环节（标签一致性、疑难字形）由 `verify_char` 承担，2.2 s/字串行；先覆盖 review/reject 与人工队列（约 3k 量级），不碰全量。
- ③ AR 修复仍在 4090 本地（生成专家不可外包），远程 VLM 只提供目标字符与破损部位描述。
- 极性、墨量、骨架等门禁全部沿用 DiT 既有经典统计，不委托 VLM。
