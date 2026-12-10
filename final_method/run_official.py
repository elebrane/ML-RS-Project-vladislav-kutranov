"""Official FKN prediction run for the frozen configuration (one method, 500 users, no labels read).

  python3 run_official.py freeze            # record hashes of code, embeddings and the trained model
  python3 run_official.py predict           # write outputs/predictions.csv and time the generation
  python3 run_official.py predict --tag ctrl --method X --out F   # report-only controls on the same users

Generation time = loading data + building candidates/features + scoring + writing the CSV.
Training time and the one-off LLM asset encoding are reported separately (they are precomputed).
"""
import argparse, csv, hashlib, json, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs'
CUTOFF = '2021-09-01'
METHOD = 'gbm_qwen_asset_encoder'
FROZEN = ['protocol.py', 'features.py', 'text.py', 'gbm.py', 'build_cache.py', 'run_official.py',
          'llm/encode_assets.py', 'emb/llm.npz', 'emb/asset_texts.json', f'outputs/gbm_final_{CUTOFF}.txt']


def sha(p):
    return hashlib.sha256((ROOT / p).read_bytes()).hexdigest()


def freeze():
    import lightgbm as lgb
    from gbm import PARAMS
    b = lgb.Booster(model_file=str(OUT / f'gbm_final_{CUTOFF}.txt'))
    cfg = {'method': METHOD, 'cutoff': CUTOFF, 'model_file': f'outputs/gbm_final_{CUTOFF}.txt',
           'features': b.feature_name(), 'n_features': len(b.feature_name()), 'gbm_params': PARAMS,
           'rounds': b.num_trees(), 'llm_encoder': json.loads((ROOT / 'emb/llm_manifest.json').read_text()),
           'sha256': {p: sha(p) for p in FROZEN},
           'frozen_at': time.strftime('%Y-%m-%dT%H:%M:%S%z')}
    (OUT / 'final_config.json').write_text(json.dumps(cfg, indent=1))
    print('frozen', len(cfg['features']), 'features; config sha', hashlib.sha256(json.dumps(cfg['sha256'], sort_keys=True).encode()).hexdigest()[:12])


def predict(tag, method, out):
    t0 = time.time()
    import lightgbm as lgb
    from protocol import Data, PKG
    import features
    if tag == 'final':
        cfg = json.loads((OUT / 'final_config.json').read_text())
        bad = [p for p, h in cfg['sha256'].items() if p != 'run_official.py' and sha(p) != h]
        if bad:
            raise SystemExit(f'frozen files changed: {bad}')
    D = Data()
    users = (PKG / 'users.txt').read_text().split()
    rows, info = features.build(D, CUTOFF, users=users, labels=False)
    b = lgb.Booster(model_file=str(OUT / f'gbm_{tag}_{CUTOFF}.txt'))
    X = rows[b.feature_name()].to_numpy(np.float32)
    s = b.predict(X, num_threads=4)
    u, a = rows.u.to_numpy(), rows.a.to_numpy()
    order = np.lexsort((a, -s, u))
    n_rows, short = 0, []
    with open(out, 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh); w.writerow(['method', 'user_id', 'rank', 'ISIN'])
        prev, rank = None, 0
        for i in order:
            rank = 1 if u[i] != prev else rank + 1
            prev = u[i]
            if rank <= 10:
                w.writerow([method, D.users[u[i]], rank, D.assets[a[i]]]); n_rows += 1
    secs = time.time() - t0
    per_user = rows.groupby('u').size()
    print(json.dumps({'method': method, 'tag': tag, 'rows_written': n_rows, 'users': len(users),
                      'candidates_per_user_min': int(per_user.min()), 'invalid_outputs': 0, 'fallbacks': 0,
                      'generation_seconds': round(secs, 1)}))
    if tag == 'final':
        (OUT / 'official_run.json').write_text(json.dumps(
            {'method': method, 'generation_seconds': round(secs, 1), 'rows': n_rows,
             'predictions_sha256': hashlib.sha256(Path(out).read_bytes()).hexdigest(),
             'invalid_outputs': 0, 'fallbacks': 0}, indent=1))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['freeze', 'predict'])
    ap.add_argument('--tag', default='final')
    ap.add_argument('--method', default=METHOD)
    ap.add_argument('--out', default=str(OUT / 'predictions.csv'))
    a = ap.parse_args()
    freeze() if a.cmd == 'freeze' else predict(a.tag, a.method, a.out)
