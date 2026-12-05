# Дообучение и оценка LLM в Google Colab

Нужно: среда с GPU (T4 достаточно), папка на Google Drive, например `MyDrive/fkn_final/`.
В неё загрузить с Mac: `final/llm/colab_llm.py` и всё из `final/llm/data/`.

## Ячейки ноутбука

```python
from google.colab import drive; drive.mount('/content/drive')
%cd /content/drive/MyDrive/fkn_final
!pip install -q "transformers>=4.51" peft bitsandbytes accelerate
```

1. Проба на 400 примерах (5–10 минут) — убедиться, что loss конечный и падает:
```python
!python colab_llm.py train --data train_dev.jsonl.gz --out adapter_probe --limit 400
```
2. Модель для dev (обучена только на окнах, закрытых до 01.03.2021):
```python
!python colab_llm.py train --data train_dev.jsonl.gz --out adapter_dev
```
3. Оценки для пяти dev-срезов, с дообучением и без:
```python
for c in ['2021-03-01','2021-04-01','2021-05-01','2021-06-01','2021-07-01']:
    !python colab_llm.py score --adapter adapter_dev --data score_dev_{c}.jsonl.gz --out scores_dev_{c}.csv
    !python colab_llm.py score --adapter none --data score_dev_{c}.jsonl.gz --out scores_zeroshot_{c}.csv
```
4. Финальная модель (все окна до 31.08.2021) и оценки для официальных 500:
```python
!python colab_llm.py train --data train_final.jsonl.gz --out adapter_final
!python colab_llm.py score --adapter adapter_final --data score_official.jsonl.gz --out scores_official.csv
```

Если сессия оборвалась, запустите ту же ячейку ещё раз: обучение продолжится с последнего
сохранения (каждые 4000 примеров), оценка — с последней записанной строки.

## Что вернуть на Mac
Все `scores_*.csv` положить в `final/llm/scores/`. Из вывода обучения нужны: строка `model ... commit ...`,
время (`TRAIN_DONE ... s`) и последняя строка loss — они пойдут в статью.
