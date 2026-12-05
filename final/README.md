# FAR-Trans: финальный метод (FKN / AVITO)

Статус 05.12.2026: метод заморожен, официальный прогон по пакету `FAR_Trans_FKN_Final` выполнен один раз.
Все варианты выбирались только на dev-срезах 2021-03-01…2021-07-01; официальный набор для выбора не использовался.

Отчёт (Claude Docs, англ.): https://claude.ai/artifact/3uDAPPVMTTHUCTLiCNVgM2

## Итог
- Финальный метод `gbm_qwen_asset_encoder`: LightGBM lambdarank по 56 признакам поведения + 3 признака похожести
  по векторам описаний активов от Qwen3-4B-Instruct-2507 (роль LLM — Encoder).
- Официально (пакет `FAR_Trans_FKN_Final`, срез 2021-09-01, 500 пользователей): nDCG@10 **0.0726** по всем,
  0.5116 по 71 покупателю; Latest buy 0.0642 / 0.4523. Вклад Qwen в пределах шума (контроль TF-IDF 0.0730, без текста 0.0731).
- Невалидных ответов и fallback — 0 (LLM не генерирует текст при выдаче рекомендаций).

## Структура
| Путь | Что это |
|---|---|
| `protocol.py` | загрузка данных по правилам стартера, срезы, nDCG@10, bootstrap, знаковый тест |
| `features.py` | кандидаты (свои + по 20 новых от 6 генераторов) и 64 признака на срез (в финале 59) |
| `text.py` | тексты активов, счётчики TF-IDF, признаки похожести по векторам |
| `build_cache.py` | таблицы кандидатов для всех обучающих и проверочных срезов (≈1 ГБ, в репозиторий не входит) |
| `gbm.py` | обучение LightGBM вложенно по времени и оценка на dev |
| `run_official.py` | заморозка конфигурации и официальный прогон |
| `rules.py`, `blend.py` | правила Latest buy; смешивание с оценками дообученной LLM (задел, не использован) |
| `tests/test_no_future.py` | признаки не меняются, если удалить все строки с датой ≥ среза |
| `emb/` | тексты активов, векторы Qwen (`llm.npz`, 833 × 2560), манифест энкодера, счётчики TF-IDF |
| `outputs/predictions.csv` | официальный файл, 5 000 строк, sha256 2f4fe216a95636f225ab4487f5392a3eb031ea603ba7160df6f551c1123232eb |
| `outputs/final_config.json` | замороженная конфигурация: признаки, параметры, хэши кода, векторов и модели |
| `outputs/gbm_final_2021-09-01.txt` | финальная модель; `gbm_ctrl_*`, `gbm_none_*` — отчётные контроли (TF-IDF, без текста) |
| `outputs/official_*.json`, `report_*.csv` | официальные метрики, время, отчётные сравнения |
| `outputs/dev_*.json`, `per_user_*.npz` | метрики на 5 dev-срезах и nDCG по клиентам (base — без текста, ctrl — TF-IDF, llm — Qwen) |
| `llm/encode_assets.*` | LLM-энкодер активов (Mac, MPS), лог запуска |
| `llm/rules_exp_*`, `llm/rules_exp/` | эксперимент «правила из бустинга в промпте LLM», 100 клиентов, 4 LLM-ветки; ответы и результаты |
| `llm/make_examples.py`, `colab_llm.py`, `fkn_final_llm.ipynb`, `COLAB.md` | QLoRA-дообучение Qwen (не досчитано: ~20 ч на модель на T4) |
| `news/` | сборщик GDELT и собранные дневные счётчики (частично: 35 из 55 акций); в финальный метод не входят |

## Не входит в репозиторий
Данные FAR-Trans (скачиваются с https://researchdata.gla.ac.uk/1658/), кэш таблиц кандидатов, промежуточные модели
dev-срезов (воспроизводятся `gbm.py train`), обучающие примеры для дообучения (`llm/make_examples.py`), логи сессий с ИИ.

## Файлы (подробно)
- `protocol.py` — загрузка данных по правилам стартера, срезы, nDCG@10, bootstrap, знаковый тест.
- `features.py` — кандидаты (свои активы + по 20 новых от каждого из 6 генераторов) и признаки на срез.
- `rules.py` — Latest buy и вариант с правилом для хвоста.
- `build_cache.py` — таблицы кандидатов для всех обучающих и проверочных срезов.
- `gbm.py` — LightGBM lambdarank, обучение вложенно по времени, оценка на dev.
- `tests/test_no_future.py` — признаки не меняются, если удалить все строки с датой ≥ среза.
- `outputs/` — модели, метрики по срезам (`dev_base_*.json`), nDCG по клиентам.

## Запуск (Python 3.10+, numpy, pandas, lightgbm 4.7)
```bash
export FINAL_CACHE=/путь/к/кэшу          # около 1.1 ГБ
python3 build_cache.py                    # повторять, пока не появится CACHE_DONE
for v in 2021-03-01 2021-04-01 2021-05-01 2021-06-01 2021-07-01; do
  python3 gbm.py train --val $v && python3 gbm.py eval --val $v
done
python3 tests/test_no_future.py
```
Данные ожидаются в `../Data FAR-Trans`, пакет курса — в `../FAR_Trans_FKN_Final`.

## LLM (шаг 6) и новости (шаг 5)
- `llm/make_examples.py` — обучающие примеры (пара «клиент–актив», ответ yes/no) и запросы на оценку топ-20 кандидатов бустинга.
- `llm/data/` — `train_dev` (40 015 примеров, окна до 01.03.2021), `train_final` (40 260, окна до 31.08.2021), `score_dev_*` (62 480 запросов на пяти срезах), `score_official` (10 000 запросов, метки не читались).
- `llm/colab_llm.py` и `llm/COLAB.md` — QLoRA-дообучение Qwen3-4B и расчёт оценок в Colab.
- `news/collect_news.command` — сбор дневных счётчиков и тона GDELT за 01.07.2020–30.08.2021 (запуск на Mac).

## Финальный метод и официальный прогон (04.12.2026)
- Метод `gbm_qwen_asset_encoder`: LightGBM lambdarank (300 деревьев, 59 признаков) по кандидатам из `features.py`
  плюс три признака близости кандидата к портфелю клиента по векторам Qwen3-4B-Instruct-2507
  (ревизия cdbee75f17c01a7cc42f958dc650907174af0554, среднее последних скрытых состояний описания актива).
- Конфигурация заморожена до прогона: `outputs/final_config.json` (хэши кода, векторов и модели).
- Воспроизведение (Python 3.10+, numpy, pandas, scikit-learn, lightgbm 4.7):
```bash
python3 text.py                                   # тексты активов и счётчики TF-IDF
# llm/encode_assets.command на Mac — векторы Qwen (emb/llm.npz), 159 с на MPS
export FINAL_CACHE=/путь/к/кэшу && python3 build_cache.py   # повторять до CACHE_DONE
python3 gbm.py train --val 2021-09-01 --tag final --drop tfidf_prof,tfidf_rprof,tfidf_max
python3 run_official.py predict                   # outputs/predictions.csv
python3 ../FAR_Trans_FKN_Final/fkn_final_evaluate.py --data-dir "../Data FAR-Trans" --predictions outputs/predictions.csv
```
- Время: генерация рекомендаций для 500 пользователей 4.7 с (загрузка данных, кандидаты, признаки, скоринг, запись);
  обучение бустинга 58 с; векторы активов 159 с (один раз). Невалидных ответов и fallback нет: LLM ничего не генерирует.
- Официально: nDCG@10 0.0726 по 500 пользователям, 0.5116 по 71 покупателю. Отчётные контроли — `outputs/official_report.json`.
