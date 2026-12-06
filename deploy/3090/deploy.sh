#!/usr/bin/env bash
set -euo pipefail

REPO=$(cd "$(dirname "$0")/../.." && pwd)
ROOT=/root/Workspace/3D-Lookup
BUNDLE=$(mktemp "${TMPDIR:-/tmp}/3d-lookup.XXXXXX.bundle")
trap 'rm -f "$BUNDLE"' EXIT

git -C "$REPO" bundle create "$BUNDLE" --all
ssh 3090 "mkdir -p '$ROOT'"
scp "$BUNDLE" "3090:$ROOT/project.bundle"
ssh 3090 "if [ ! -d '$ROOT/project/.git' ]; then git clone --branch main '$ROOT/project.bundle' '$ROOT/project'; else cd '$ROOT/project' && git fetch '$ROOT/project.bundle' main:refs/remotes/bundle/main && git merge --ff-only refs/remotes/bundle/main; fi; rm -f '$ROOT/project.bundle'"
ssh 3090 "bash '$ROOT/project/deploy/3090/prepare-server.sh'"
ssh 3090 "nohup bash '$ROOT/project/deploy/3090/download-qwen4.sh' > '$ROOT/logs/model-download.log' 2>&1 < /dev/null & echo \$! > '$ROOT/logs/model-download.pid'; cat '$ROOT/logs/model-download.pid'"
