#!/bin/bash
# Финал FKN, шаг 5: дневные счётчики упоминаний и тон из GDELT по акциям-кандидатам.
# Запуск: двойной щелчок в Finder (только на Mac: из облака GDELT недоступен). Mac не уснёт.
# Можно прервать и запустить снова — скачанное не повторяется. Итог — строка STATUS в конце.
# Период 2020-07-01..2021-08-30: всё строго до официального среза 2021-09-01. Заголовки не качаются.
set -u
cd "$(dirname "$0")" || exit 1
exec > >(tee -a collect_news.log) 2>&1
echo "=== start $(date '+%Y-%m-%d %H:%M:%S') ==="
PY="$PWD/../../../week8/far-trans-llm/.venv/bin/python"
[ -x "$PY" ] || PY="$(command -v python3)"
caffeinate -i "$PY" collect_gdelt.py --start 2020-07-01 --end 2021-08-30 --cutoffs "" \
  --modes timelinevolraw,timelinetone
RC=$?
"$PY" build_daily.py
echo "=== finish $(date '+%Y-%m-%d %H:%M:%S') ==="
[ $RC -eq 0 ] && echo "STATUS: NEWS_DONE" || echo "STATUS: NEWS_PARTIAL (запустите ещё раз, чтобы докачать)"
