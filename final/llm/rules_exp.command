#!/bin/bash
# Эксперимент «правила из бустинга в LLM»: Qwen3-4B из локального кэша, 100 клиентов, 4 ветки.
# Двойной щелчок в Finder. Можно прервать и запустить снова — готовые ответы не повторяются.
# Итог — строка STATUS в конце. Ответы пишутся в rules_exp/responses.jsonl.
set -u
cd "$(dirname "$0")" || exit 1
exec > >(tee -a rules_exp.log) 2>&1
echo "=== start $(date '+%Y-%m-%d %H:%M:%S') ==="
PY="$PWD/../../../week8/far-trans-llm/.venv/bin/python"
[ -x "$PY" ] || { echo "STATUS: NO_VENV (не найден $PY)"; exit 2; }
HF_HUB_OFFLINE=1 caffeinate -i "$PY" rules_exp_run.py || echo "STATUS: RULES_EXP_FAILED"
echo "=== finish $(date '+%Y-%m-%d %H:%M:%S') ==="
