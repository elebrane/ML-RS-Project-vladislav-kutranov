"""AVITO official run of the frozen method (and report-only controls) on the 1,000 AVITO users.

  python3 run_avito.py final  -> outputs/avito/predictions.csv  (method gbm_qwen_asset_encoder)
  python3 run_avito.py ctrl   -> outputs/avito/ctrl.csv         (gbm + TF-IDF text, matched control)
  python3 run_avito.py none   -> outputs/avito/none.csv         (gbm, no text)
Same frozen model files as the FKN run; only the user list changes. No labels are read.
"""
import csv, hashlib, json, sys, time, platform
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs' / 'avito'
CUTOFF = '2021-09-01'
AVITO = ROOT.parent / 'FAR_Trans_AVITO_Final'
NAMES = {'final': 'gbm_qwen_asset_encoder', 'ctrl': 'gbm_tfidf_control', 'none': 'gbm_no_text'}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main(tag):
    t0 = time.time()
    import lightgbm as lgb, pandas as pd
    from protocol import Data
    import features
    if tag == 'final':
        cfg = json.loads((ROOT / 'outputs' / 'final_config.json').read_text())
        bad = [p for p, h in cfg['sha256'].items() if p != 'run_official.py' and sha(ROOT / p) != h]
        if bad:
            raise SystemExit(f'frozen files changed: {bad}')
    D = Data()
    users = (AVITO / 'users.txt').read_text().split()
    assert sha(AVITO / 'users.txt') == json.loads((AVITO / 'protocol.json').read_text())['users_sha256']
    rows, info = features.build(D, CUTOFF, users=users, labels=False)
    b = lgb.Booster(model_file=str(ROOT / 'outputs' / f'gbm_{tag}_{CUTOFF}.txt'))
    s = b.predict(rows[b.feature_name()].to_numpy(np.float32), num_threads=4)
    u, a = rows.u.to_numpy(), rows.a.to_numpy()
    order = np.lexsort((a, -s, u))
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / ('predictions.csv' if tag == 'final' else f'{tag}.csv')
    n = 0
    with open(out, 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh); w.writerow(['method', 'user_id', 'rank', 'ISIN'])
        prev, rank = None, 0
        for i in order:
            rank = 1 if u[i] != prev else rank + 1
            prev = u[i]
            if rank <= 10:
                w.writerow([NAMES[tag], D.users[u[i]], rank, D.assets[a[i]]]); n += 1
    secs = time.time() - t0
    import lightgbm, numpy, pandas
    rec = {'method': NAMES[tag], 'tag': tag, 'users': len(users), 'rows': n,
           'candidates_per_user_min': int(rows.groupby('u').size().min()), 'invalid_outputs': 0, 'fallbacks': 0,
           'generation_seconds': round(secs, 1), 'predictions_sha256': sha(out),
           'env': {'python': platform.python_version(), 'machine': platform.machine(),
                   'lightgbm': lightgbm.__version__, 'numpy': numpy.__version__, 'pandas': pandas.__version__}}
    (OUT / f'run_{tag}.json').write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec))


if __name__ == '__main__':
    main(sys.argv[1])
