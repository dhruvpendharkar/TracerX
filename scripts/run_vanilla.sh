#!/usr/bin/env bash
set -euo pipefail

CUDA_VISIBLE_DEVICES=0 python src/xtrace_vanilla.py "$@"
