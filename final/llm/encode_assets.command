#!/bin/bash
# Финал FKN: LLM-энкодер активов. Двойной щелчок в Finder. Qwen3-4B берётся из локального кэша (как в HW2/HW3),
# сеть не нужна. Считает векторы для 833 описаний активов, около 5–15 минут. Итог — строка STATUS.
set -u
cd "$(dirname "$0")" || exit 1
exec > >(tee -a encode_assets.log) 2>&1
echo "=== start $(date '+%Y-%m-%d %H:%M:%S') ==="
PY="$PWD/../../../week8/far-trans-llm/.venv/bin/python"
[ -x "$PY" ] || { echo "STATUS: NO_VENV (не найден $PY)"; exit 2; }
HF_HUB_OFFLINE=1 caffeinate -i "$PY" encode_assets.py || echo "STATUS: ENCODE_FAILED"
echo "=== finish $(date '+%Y-%m-%d %H:%M:%S') ==="
