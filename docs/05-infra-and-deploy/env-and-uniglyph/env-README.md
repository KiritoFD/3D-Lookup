# 3090 远端 Agent 开发 / 测试环境

## 拓扑

- 本机：浏览器/工作站 Web UI，使用 SSH 隧道访问服务器的 OpenAI-compatible Qwen API。
- `3090`：项目 checkout `/root/Workspace/3D-Lookup/project`；合成/真实资产、GT 和运行结果位于 `/root/Workspace/3D-Lookup/data`、`runs`；模型文件位于 `models`。大数据不进 Git。
- Agent 解释、几何生成和 API inference 都在服务器侧；vLLM 仅绑定 `127.0.0.1:8000`。

## 首次准备

在本机、仓库根目录执行：

```bash
bash deploy/3090/deploy.sh
```

`deploy.sh` 创建 Git bundle 同步**当前已提交 commit**，在远端准备独立 `stele3d-agent` 和已验证的 vLLM Python 环境，安装 CJK 字体/numactl/git-lfs，生成 3 个 dev + 2 个锁定 test 的合成输入，下载校验已登记的 CC0 木刻 GLB/PLY、运行 CPU 工程测试；最后开始 ModelScope 官方 Qwen4 权重任务。首次下载为约 106 GiB，若 checkpoint 已有旧路径，部署脚本会优先 rename 到固定快照路径，不重复拉取。

```bash
# 查看长下载日志
ssh 3090 'tail -f /root/Workspace/3D-Lookup/logs/model-download.log'

# 官方 BF16 权重已就绪后做单卡 RTN W4A16
ssh 3090 'bash /root/Workspace/3D-Lookup/project/deploy/3090/quantize-qwen4.sh'

# 起服务
ssh 3090 'bash /root/Workspace/3D-Lookup/project/deploy/3090/serve-model.sh'
```

先跑不量化 MTP 的 phase 1；Agent 的 test GT 永远不提供给模型。测试几何是匿名合成数据，不证明碑文识读准确率；汉堡 CC0 木件不是石碑。更多权利/来源和网格准入约束见 [docs/DATA.md](../DATA.md)。

## 更新代码

先本机运行并提交修改，再执行 `deploy.sh`。bundle 只包括 commit，不传本机未提交文件；远端只允许 `fast-forward` 更新。如果远端 checkout 有未提交修改或分支偏离，更新脚本应失败并保留远端现场，不能强制覆盖。

## 本地检查

```bash
npm run lint
npm run build
python -m unittest discover -s tests -v
```

## 本地访问 API

```bash
# 保持该终端运行
bash deploy/3090/connect-tunnel.sh

# 另一个本机终端
curl -fsS http://127.0.0.1:8000/v1/models
```

API 不开公网端口。服务状态灯在 local `server.ts` 通过 127.0.0.1:8000/models 检查；本地运行后端时要保持 SSH tunnel。模型运行方式、显存/RAM 和验收数字见 [docs/qwen/README.md](../qwen/README.md) 和 [docs/qwen/STATUS.md](../qwen/STATUS.md)。
