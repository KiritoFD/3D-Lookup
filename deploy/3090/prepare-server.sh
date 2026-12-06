#!/usr/bin/env bash
set -euo pipefail

ROOT=/root/Workspace/3D-Lookup
PROJECT=$ROOT/project
AGENT_ENV=/root/miniconda3/envs/stele3d-agent
VLLM_ENV=/root/miniconda3/envs/stele-qwen38
FONT=/usr/share/fonts/opentype/noto/NotoSerifCJK-Regular.ttc

if [[ ! -x "$AGENT_ENV/bin/python" ]]; then
  /root/miniconda3/bin/conda create -y -p "$AGENT_ENV" python=3.12
fi
"$AGENT_ENV/bin/python" -m pip install -e "$PROJECT"
"$AGENT_ENV/bin/python" -m pip install modelscope

if [[ ! -x "$VLLM_ENV/bin/vllm" ]]; then
  /root/miniconda3/bin/conda create -y -p "$VLLM_ENV" python=3.12
  "$VLLM_ENV/bin/python" -m pip install --pre vllm --extra-index-url https://wheels.vllm.ai/nightly
fi
"$VLLM_ENV/bin/python" "$PROJECT/deploy/3090/patch-vllm-qwen4.py"

apt-get update
DEBIAN_FRONTEND=noninteractive apt-get install -y fonts-noto-cjk git-lfs
fc-cache -f

cd "$PROJECT"
"$AGENT_ENV/bin/python" -m scripts.make_suite --out "$ROOT/data/synthetic" --gt-out "$ROOT/data/eval_private"
"$AGENT_ENV/bin/python" -m stele3d fetch aux01 --out "$ROOT/data/raw/aux01"
"$AGENT_ENV/bin/python" -m stele3d fetch aux01-ply --unpack --out "$ROOT/data/raw/aux01-ply"
"$AGENT_ENV/bin/python" -m stele3d inspect --mesh "$ROOT/data/raw/aux01/ChineseWoodPiece.glb" \
  --asset-source "$ROOT/data/raw/aux01/asset_source.json" --texture --resolution 512 \
  --out "$ROOT/runs/wood-audit"
"$AGENT_ENV/bin/python" -m unittest discover -s tests -v
