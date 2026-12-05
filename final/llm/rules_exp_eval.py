"""Score the rules-in-prompt experiment on the same 100 clients and candidates.

Arms: latest_buy (starter definition), gbm (our reranker on its full candidate pool, model trained on
windows closed before 2021-07-01), code_order (candidates as presented: own by recency, new by
co-purchase), code_rules (the six prompt rules applied by code), and the four LLM arms.
Invalid LLM answers: missing IDs are repaired from code_order (counted); unusable answers fall back to it.
"""
import json, math, re, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lightgbm as lgb
from build_cache import load
from protocol import Data, boot_ci, sign_test

HERE = Path(__file__).resolve().parent / 'rules_exp'
OUT = Path(__file__).resolve().parents[1] / 'outputs'
REC = [(7, .56), (30, .45), (90, .32), (180, .21), (365, .14), (1e9, .07)]
FREQ = [(1, .14), (2, .20), (4, .26), (8, .34), (1e9, .50)]
NEWTOP = [(90, .11), (365, .24), (1e9, .29)]


def lut(tab, x):
    return next(p for lim, p in tab if x <= lim)


def ndcg(rank, truth, tn):
    g = sum(1 / math.log2(i + 2) for i, x in enumerate(rank[:10]) if x in truth)
    return g / sum(1 / math.log2(i + 2) for i in range(min(10, tn))) if tn else 0.0


def main():
    D = Data()
    data = json.loads((HERE / 'clients.json').read_text(encoding='utf-8'))
    z, info = load(data['cutoff']); f = info['features']; X = z['X']; U = z['u']; A = z['a']
    v = lambda i, n: float(X[i, f.index(n)])
    b = lgb.Booster(model_file=str(OUT / f"gbm_llm_{data['cutoff']}.txt"))
    pred = b.predict(X[:, [f.index(n) for n in b.feature_name()]], num_threads=4)
    resp = {}
    p = HERE / 'responses.jsonl'
    if p.exists():
        for l in p.read_text(encoding='utf-8').splitlines():
            r = json.loads(l); resp[(r['user'], r['arm'])] = r
    arms = ['latest_buy', 'gbm', 'code_order', 'code_rules', 'E_rules', 'R_rules', 'ER_rules', 'R_plain']
    res = {a: [] for a in arms}; stats = {a: {'ok': 0, 'repaired': 0, 'fallback': 0, 'missing': 0} for a in arms[4:]}
    users_done = [c for c in data['clients'] if all((c['user'], a) in resp for a in arms[4:])]
    secs = [r['seconds'] for r in resp.values()]
    for c in users_done:
        k = D.uidx[c['user']]; idx = np.flatnonzero(U == k)
        truth = {D.assets[int(A[i])] for i in idx if z['label'][i] == 1}; tn = int(z['truth_n'][idx[0]])
        lb = sorted(idx, key=lambda i: (-(1e9 - v(i, 'last_age')) if v(i, 'own') == 1 else -v(i, 'a_pop'), int(A[i])))
        res['latest_buy'].append(ndcg([D.assets[int(A[i])] for i in lb], truth, tn))
        gb = sorted(idx, key=lambda i: (-pred[i], int(A[i])))
        res['gbm'].append(ndcg([D.assets[int(A[i])] for i in gb], truth, tn))
        ids = {x['id']: x for x in c['cands']}; order = [x['id'] for x in c['cands']]
        name = lambda lst: [ids[x]['asset'] for x in lst]
        res['code_order'].append(ndcg(name(order), truth, tn))
        ulb = v(int(c['cands'][0]['row']), 'u_last_buy'); q = lut(NEWTOP, ulb)
        def rule_score(x):
            i = x['row']
            if x['own']:
                pr = (lut(REC, v(i, 'last_age')) + lut(FREQ, v(i, 'cnt'))) / 2
                return pr * (1 + v(i, 'val_share'))
            return q * 2 / (v(i, 'g_cobuy_pop30') + 2)
        res['code_rules'].append(ndcg(name(sorted(order, key=lambda x: (-rule_score(ids[x]), x))), truth, tn))
        for arm in ('R_rules', 'ER_rules', 'R_plain'):
            got = []
            for x in re.findall(r'C\d{2}', resp[(c['user'], arm)]['raw']):
                if x in ids and x not in got: got.append(x)
            st = stats[arm]
            if not got: st['fallback'] += 1; got = order[:]
            elif len(got) < min(10, len(order)): st['repaired'] += 1
            else: st['ok'] += 1
            got += [x for x in order if x not in got]
            res[arm].append(ndcg(name(got), truth, tn))
        raw = resp[(c['user'], 'E_rules')]['raw']; st = stats['E_rules']
        try:
            j = json.loads(re.search(r'\{.*\}', raw, re.S).group(0)); pr = {k2: float(v2) for k2, v2 in j['priority'].items() if k2 in ids}
            mode = j.get('mode', 'mix'); st['ok'] += 1
        except Exception:
            pr, mode = {}, 'mix'; st['fallback'] += 1
        own = [x for x in order if ids[x]['own']]; new = [x for x in order if not ids[x]['own']]
        own = sorted(own, key=lambda x: (-pr.get(x, 0), order.index(x)))
        cap = {'repeat': 10, 'mix': 5, 'new': 3}.get(str(mode).lower(), 5)
        lst = own[:cap] + new; lst += [x for x in own if x not in lst]
        res['E_rules'].append(ndcg(name(lst), truth, tn))
    n = len(users_done)
    print(f"clients scored: {n} of {len(data['clients'])} (all are buyers at {data['cutoff']}); "
          f"LLM seconds per call: median {np.median(secs) if secs else 0:.1f}")
    out = {'cutoff': data['cutoff'], 'clients': n, 'arms': {}}
    for a in arms:
        x = np.array(res[a]); out['arms'][a] = {'ndcg_buyers': float(x.mean()) if n else None}
        line = f'{a:12s} {x.mean():.4f}' if n else a
        if a in stats: line += f"   ok {stats[a]['ok']} repaired {stats[a]['repaired']} fallback {stats[a]['fallback']}"; out['arms'][a].update(stats[a])
        print(line)
    print()
    for a, ref in (('R_rules', 'R_plain'), ('R_rules', 'code_rules'), ('E_rules', 'code_order'), ('ER_rules', 'R_rules'),
                   ('R_rules', 'gbm'), ('code_rules', 'latest_buy'), ('gbm', 'latest_buy')):
        if not n: break
        d = np.array(res[a]) - np.array(res[ref]); lo, hi = boot_ci(d, n); pos, neg, pv = sign_test(d)
        out[f'{a} - {ref}'] = {'diff': float(d.mean()), 'ci': [lo, hi], 'better': pos, 'worse': neg, 'p_sign': pv}
        print(f'{a:10s} - {ref:11s} {d.mean():+.4f} [{lo:+.4f};{hi:+.4f}]  {pos}/{neg}  p={pv:.3f}')
    (HERE / 'results.json').write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()
