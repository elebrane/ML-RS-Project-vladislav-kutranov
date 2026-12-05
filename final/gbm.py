"""LightGBM ranker over the cached candidate tables, trained time-nested, plus dev evaluation.

  python3 gbm.py train --val 2021-07-01 [--rounds 300] [--tag base] [--drop col1,col2]
  python3 gbm.py eval  --val 2021-07-01 [--tag base]
Training uses only cutoffs whose 60-day label window ended on or before --val.
"""
import argparse, json, os, time
from pathlib import Path
import numpy as np
import lightgbm as lgb
from protocol import train_cutoffs, ndcg_by_group, boot_ci, sign_test, VAL_CUTOFFS
from build_cache import load, CACHE
from features import CAT_FEATURES

OUT = Path(__file__).resolve().parent / 'outputs'
PARAMS = dict(objective='lambdarank', metric='None', learning_rate=0.06, num_leaves=63,
              min_data_in_leaf=80, feature_fraction=0.8, lambda_l2=5.0, max_bin=127,
              lambdarank_truncation_level=20, num_threads=4, verbose=-1, seed=0,
              deterministic=True, force_row_wise=True)


def training_set(val, drop=(), window=0):
    Xs, ys, groups, feats = [], [], [], None
    cuts = train_cutoffs(val)
    if window:  # keep only cutoffs within `window` days before val
        from protocol import day
        cuts = [c for c in cuts if day(val) - day(c) <= window]
    for c in cuts:
        z, info = load(c)
        feats = info['features']
        u, y = z['u'], z['label']
        start = np.r_[0, np.flatnonzero(u[1:] != u[:-1]) + 1]
        size = np.diff(np.r_[start, len(u)])
        has_pos = np.add.reduceat(y.astype(np.int32), start) > 0   # groups without a positive carry no ranking signal
        keep = np.repeat(has_pos, size)
        Xs.append(z['X'][keep]); ys.append(y[keep]); groups.append(size[has_pos])
    X, y, g = np.concatenate(Xs), np.concatenate(ys), np.concatenate(groups)
    use = [i for i, f in enumerate(feats) if f not in drop]
    return X[:, use], y, g, [feats[i] for i in use]


def train(val, rounds, tag, drop=(), window=0):
    OUT.mkdir(exist_ok=True)
    path = OUT / f'gbm_{tag}_{val}.txt'
    t = time.time()
    X, y, g, feats = training_set(val, drop, window)
    ds = lgb.Dataset(X, y, group=g, feature_name=feats,
                     categorical_feature=[f for f in CAT_FEATURES if f in feats], free_raw_data=True)
    booster = lgb.train(PARAMS, ds, num_boost_round=rounds)
    booster.save_model(str(path))
    print(json.dumps({'val': val, 'tag': tag, 'rows': int(len(y)), 'groups': int(len(g)),
                      'train_cutoffs': len(train_cutoffs(val)), 'rounds': rounds,
                      'seconds': round(time.time() - t, 1)}))


def variants(z, feats, pred):
    """Scores for every assembled list. `own` and Latest-buy keys are read from the features."""
    f = {n: z['X'][:, i].astype(float) for i, n in enumerate(feats)}
    own = f['own'] == 1
    lb_own = 1e9 - np.nan_to_num(f['last_age'])
    big = 1e6
    out = {
        'latest_buy': np.where(own, lb_own, f['a_pop']),
        'lb+rule_tail': np.where(own, lb_own, -f['g_cobuy_pop30']),
    }
    if pred is not None:
        out.update({
            'gbm_full': pred,
            'lb_own+gbm_tail': np.where(own, lb_own, pred - big),
            'gbm_own_first': np.where(own, pred + big, pred),
            'gbm_own+rule_tail': np.where(own, pred + big, -f['g_cobuy_pop30']),
        })
    return out, own


def evaluate(val, tag):
    z, info = load(val)
    feats = info['features']
    path = OUT / f'gbm_{tag}_{val}.txt'
    booster = lgb.Booster(model_file=str(path))
    cols = [feats.index(n) for n in booster.feature_name()]
    pred = booster.predict(z['X'][:, cols], num_threads=4)
    scores, own = variants(z, feats, pred)
    res, per = {}, {}
    for name, s in scores.items():
        g, nd = ndcg_by_group(z['u'], s, z['label'].astype(float), z['truth_n'], z['a'])
        per[name] = nd
        res[name] = {'all': nd.sum() / info['n_warm'], 'buyers': nd.mean()}
    base = per['latest_buy']
    for name, nd in per.items():
        if name == 'latest_buy':
            continue
        d = nd - base
        lo, hi = boot_ci(d, info['n_warm'])
        pos, neg, p = sign_test(d)
        res[name].update(diff_all=d.sum() / info['n_warm'], ci=[lo, hi], better=pos, worse=neg, p_sign=p)
    np.savez(OUT / f'per_user_{tag}_{val}.npz', users=g, **{k.replace('+', '_'): v for k, v in per.items()})
    out = {'val': val, 'tag': tag, 'n_warm': info['n_warm'], 'n_buyers': info['n_buyers'], 'methods': res}
    (OUT / f'dev_{tag}_{val}.json').write_text(json.dumps(out, indent=1))
    print(f"== {val} warm {info['n_warm']} buyers {info['n_buyers']}")
    for name, r in res.items():
        extra = '' if 'ci' not in r else f"  d_all {r['diff_all']:+.4f} [{r['ci'][0]:+.4f};{r['ci'][1]:+.4f}] {r['better']}/{r['worse']}"
        print(f"{name:20s} all {r['all']:.4f} buyers {r['buyers']:.4f}{extra}")


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['train', 'eval'])
    ap.add_argument('--val', required=True)
    ap.add_argument('--rounds', type=int, default=300)
    ap.add_argument('--tag', default='base')
    ap.add_argument('--drop', default='')
    ap.add_argument('--window', type=int, default=0)
    a = ap.parse_args()
    if a.cmd == 'train':
        train(a.val, a.rounds, a.tag, tuple(x for x in a.drop.split(',') if x), a.window)
    else:
        evaluate(a.val, a.tag)
