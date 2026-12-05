"""Parse saved GDELT timelines into news/daily.csv: isin, day (UTC), articles, tone.
Overlapping windows are merged; the feature code only reads days <= cutoff - 2."""
import csv, json
from pathlib import Path

RAW = Path(__file__).resolve().parent / 'news' / 'raw'
OUT = Path(__file__).resolve().parent / 'news' / 'daily.csv'


def series(path):
    try:
        data = json.loads(path.read_text(encoding='utf-8'))['response']['timeline'][0]['data']
        return {p['date'][:4] + '-' + p['date'][4:6] + '-' + p['date'][6:8]: p['value'] for p in data}
    except (KeyError, IndexError, TypeError, json.JSONDecodeError):
        return {}


def main():
    rows, assets = [], 0
    for d in sorted(p for p in RAW.iterdir() if p.is_dir() and not p.name.startswith('_')):
        vol, tone = {}, {}
        for f in sorted(d.glob('timelinevolraw_*.json')): vol.update(series(f))
        for f in sorted(d.glob('timelinetone_*.json')): tone.update(series(f))
        assets += bool(vol)
        rows += [(d.name, day, vol[day], tone.get(day, '')) for day in sorted(vol)]
    with OUT.open('w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh); w.writerow(['isin', 'day', 'articles', 'tone']); w.writerows(rows)
    print(f'daily.csv: {len(rows)} rows, {assets} assets with counts')


if __name__ == '__main__':
    main()
