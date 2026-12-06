#!/usr/bin/env bash
set -euo pipefail

exec ssh -N -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 \
  -L 127.0.0.1:8000:127.0.0.1:8000 3090
