"""Mix the base ranker with LLM scores, check the priority rule on dev, write official predictions.

  python3 blend.py dev [--scores llm/scores] [--prefix scores_dev]     # choose w on Mar-May, test on Jun-Jul
  python3 blend.py official --w 0.5 [--prefix scores_official] [--method NAME]
  python3 blend.py official --w 0                                       # base ranker only (no LLM)

Within each client's top-K (the candidates the LLM scored) the final score is
z(base) + w * z(llm), z = standardisation inside that client's top-K. Candidates below the top-K
keep the base order. A client with missing LLM scores falls back to the base order (counted).
"""
import argparse, csv, json
from pathlib import Path
import numpy as np
from protocol import Data, PKG, VAL_CUTOFFS, OFFICIAL_CUTOFF, ndcg_by_group, boot_ci, sign_test, day
from build_cache import load
import features
from llm.make_examples import booster_pred, TOP_K, DEV_USERS

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'outputs'
GRID = [0.0, 0.1, 0.25, 0.5, 1.0, 2.0]
TUNE, TEST = VAL_CUTOFFS[:3], VAL_CUTOFFS[3:]


def read_scores(path):
    with open(path, encoding='utf-8') as f:
        return {r['id']: float(r['score']) for r in csv.DictReader(f)}


def z(x):
    s = x.std()
    return (x - x.mean()) / s if s > 1e-9 else np.zeros_like(x)


def blended(u, a, base, llm, w):
    """llm: array with NaN where the LLM gave no score. Returns (final score, n fallback groups)."""
    out, fallback = np.empty(len(u)), 0
    start = np.r_[0, np.flatnonzero(u[1:] != u[:-1]) + 1]
    for s, e in zip(start, np.r_[start[1:], len(u)]):
        idx = np.arange(s, e)
        order = idx[np.lexsort((a[idx], -base[idx]))]
        top, rest = order[:TOP_K], order[TOP_K:]
        out[rest] = -1e6 - np.arange(len(rest))                 # base order below the top-K
        if w == 0 or np.isnan(llm[top]).any():
            fallback += int(w != 0)
            out[top] = -np.arange(len(top), dtype=float)
        else:
            out[top] = z(base[top]) + w * z(llm[top])
    return out, fallback


def dev(a):
    res = {}
    for c in VAL_CUTOFFS:
        path = Path(a.scores) / f'{a.prefix}_{c}.csv'
        if not path.exists():
            print('missing', path); continue
        sc = read_scores(path)
        zz, info = load(c)
        feats = info['features']
        users = {int(k.split('|')[1]) for k in sc}
        keep = np.isin(zz['u'], list(users))
        X, u, as_, y, tn = zz['X'][keep], zz['u'][keep], zz['a'][keep], zz['label'][keep].astype(float), zz['truth_n'][keep]
        base = booster_pred(c, X, feats)
        llm = np.array([sc.get(f'{c}|{uu}|{aa}', np.nan) for uu, aa in zip(u, as_)])
        f = {n: X[:, i].astype(float) for i, n in enumerate(feats)}
        lb = np.where(f['own'] == 1, 1e9 - np.nan_to_num(f['last_age']), f['a_pop'])
        per = {'latest_buy': ndcg_by_group(u, lb, y, tn, as_)[1]}
        fb = {}
        for w in GRID:
            s, fb[w] = blended(u, as_, base, llm, w)
            per[f'w={w}'] = ndcg_by_group(u, s, y, tn, as_)[1]
        res[c] = {'per': per, 'n': DEV_USERS, 'buyers': len(per['latest_buy']), 'fallback': fb}
    if not res:
        return
    tune = [c for c in TUNE if c in res] or list(res)
    best = max(GRID, key=lambda w: np.mean([res[c]['per'][f'w={w}'].mean() for c in tune]))
    print(f'weight chosen on {tune}: w={best}\n')
    report = {'chosen_w': best, 'tuned_on': tune, 'cutoffs': {}}
    for c, r in res.items():
        p = r['per']
        row = {'buyers': r['buyers'], 'role': 'tune' if c in tune else 'test',
               'latest_buy': p['latest_buy'].mean(), 'base': p['w=0.0'].mean(), 'blend': p[f'w={best}'].mean(),
               'fallback': r['fallback'][best], 'by_w': {str(w): p[f'w={w}'].mean() for w in GRID}}
        for name, ref in (('blend_vs_base', 'w=0.0'), ('blend_vs_latest_buy', 'latest_buy'), ('base_vs_latest_buy', 'latest_buy')):
            d = (p['w=0.0'] if name.startswith('base') else p[f'w={best}']) - p[ref]
            lo, hi = boot_ci(d, r['n']); pos, neg, pv = sign_test(d)
            row[name] = {'diff_all': d.sum() / r['n'], 'ci': [lo, hi], 'better': pos, 'worse': neg, 'p_sign': pv}
        report['cutoffs'][c] = row
        print(f"{c} [{row['role']}] buyers {r['buyers']}: LB {row['latest_buy']:.4f}  base {row['base']:.4f}  "
              f"blend {row['blend']:.4f}  blend-base {row['blend_vs_base']['diff_all']:+.4f} "
              f"[{row['blend_vs_base']['ci'][0]:+.4f};{row['blend_vs_base']['ci'][1]:+.4f}]  "
              f"{row['blend_vs_base']['better']}/{row['blend_vs_base']['worse']}  fallback {row['fallback']}")
        print('   by w:', {w: round(v, 4) for w, v in row['by_w'].items()})
    gate = all(v['blend_vs_base']['ci'][0] > 0 for v in report['cutoffs'].values())
    report['llm_passes_priority_rule'] = bool(gate and len(res) == len(VAL_CUTOFFS) and best > 0)
    print('\nLLM component passes the priority rule (better than base on every cutoff, CI above zero):',
          report['llm_passes_priority_rule'])
    (OUT / f'blend_{a.prefix}.json').write_text(json.dumps(report, indent=1))


def official(a):
    D = Data()
    users = (PKG / 'users.txt').read_text().split()
    rows, _ = features.build(D, OFFICIAL_CUTOFF, users=users, labels=False)
    feats = features.feature_names(rows)
    X, u, as_ = rows[feats].to_numpy(np.float32), rows.u.to_numpy(), rows.a.to_numpy()
    base = booster_pred(OFFICIAL_CUTOFF, X, feats)
    llm = np.full(len(u), np.nan)
    if a.w > 0:
        sc = read_scores(Path(a.scores) / f'{a.prefix}.csv')
        llm = np.array([sc.get(f'{OFFICIAL_CUTOFF}|{uu}|{aa}', np.nan) for uu, aa in zip(u, as_)])
    s, fallback = blended(u, as_, base, llm, a.w)
    order = np.lexsort((as_, -s, u))
    path = OUT / 'predictions.csv'
    with path.open('w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh); w.writerow(['method', 'user_id', 'rank', 'ISIN'])
        prev, rank = None, 0
        for i in order:
            rank = 1 if u[i] != prev else rank + 1
            prev = u[i]
            if rank <= 10:
                w.writerow([a.method, D.users[u[i]], rank, D.assets[as_[i]]])
    (OUT / 'predictions_manifest.json').write_text(json.dumps(
        {'method': a.method, 'w': a.w, 'top_k': TOP_K, 'users': len(users), 'llm_fallback_users': fallback,
         'invalid_outputs': 0, 'cutoff': OFFICIAL_CUTOFF}, indent=1))
    print('written', path, 'fallback users', fallback)


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['dev', 'official'])
    ap.add_argument('--scores', default=str(ROOT / 'llm' / 'scores'))
    ap.add_argument('--prefix', default=None)
    ap.add_argument('--w', type=float, default=0.0)
    ap.add_argument('--method', default='sparse_signals_hybrid')
    a = ap.parse_args()
    a.prefix = a.prefix or ('scores_dev' if a.cmd == 'dev' else 'scores_official')
    dev(a) if a.cmd == 'dev' else official(a)
