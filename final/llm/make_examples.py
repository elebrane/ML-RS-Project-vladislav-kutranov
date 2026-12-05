"""Build LLM fine-tuning examples and scoring prompts from the cached candidate tables.

  python3 llm/make_examples.py train --before 2021-03-01 --name dev     # LLM for dev evaluation
  python3 llm/make_examples.py train --before 2021-09-01 --name final   # LLM for the official run
  python3 llm/make_examples.py score-dev                                # top-K of the base ranker, 5 dev cutoffs
  python3 llm/make_examples.py score-official                           # top-K for the 500 official users (no labels read)

One example = one (client, candidate) pair; the answer is yes/no: "will the client buy it in the
next 60 days". Asset names and ISINs are never shown. All facts come from rows before the cutoff.
"""
import argparse, gzip, hashlib, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import lightgbm as lgb
from protocol import Data, PKG, VAL_CUTOFFS, OFFICIAL_CUTOFF, train_cutoffs, iso
from build_cache import load
import features

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / 'outputs'
TOP_K, N_POS, NEG_PER_POS, DEV_USERS = 20, 8000, 4, 3000
SYSTEM = ('You are a ranking model for a retail investment bank. Using only the facts below, all known '
          'before the cutoff date, decide whether the client will buy the candidate asset within the '
          'next 60 days. Answer with one word: yes or no.')


class Decoder:
    def __init__(self, D):
        self.inv = {k: {i: (v if v not in ('', 'Not_Available') else 'n/a') for v, i in cb.items()}
                    for k, cb in D.codes.items()}
    def __call__(self, col, code):
        return self.inv[col].get(int(code), 'n/a') if np.isfinite(code) else 'n/a'


def pct(x, signed=True):
    if not np.isfinite(x): return 'n/a'
    return f'{100 * x:+.0f}%' if signed else f'{100 * x:.0f}%'


def days(x):
    return 'n/a' if not np.isfinite(x) else f'{int(x)}d'


class Table:
    """One cutoff's candidate table with prompt rendering."""
    def __init__(self, X, feats, u, a, dec, cutoff):
        self.X, self.u, self.a, self.dec, self.cutoff = X, u, a, dec, cutoff
        self.f = {n: i for i, n in enumerate(feats)}
        self.start = np.r_[0, np.flatnonzero(u[1:] != u[:-1]) + 1]
        self.end = np.r_[self.start[1:], len(u)]
        self.gid = np.repeat(np.arange(len(self.start)), self.end - self.start)

    def v(self, i, name):
        return float(self.X[i, self.f[name]])

    def holding_line(self, i, k):
        v, d = self.v, self.dec
        state = 'still held' if not (v(i, 'net_ratio') <= 0.01) else 'fully sold'
        return (f"H{k} {d('assetCategory', v(i, 'a_cat'))} | {d('sector', v(i, 'a_sector'))} | "
                f"bought {int(v(i, 'cnt'))}x, last {days(v(i, 'last_age'))} ago | {state} | "
                f"{pct(v(i, 'val_share'), False)} of spend")

    def prompt(self, i):
        v, d = self.v, self.dec
        g = self.gid[i]
        idx = np.arange(self.start[g], self.end[g])
        own = idx[self.X[idx, self.f['own']] == 1]
        own = own[np.argsort(self.X[own, self.f['own_rank']], kind='stable')][:8]
        lines = [f"Cutoff date: {self.cutoff}",
                 f"Client: type {d('customerType', v(i, 'u_type'))}, risk {d('riskLevel', v(i, 'u_risk'))}, "
                 f"capacity {d('investmentCapacity', v(i, 'u_cap'))}.",
                 f"Activity: {int(v(i, 'u_n_buys'))} buys and {int(v(i, 'u_n_sells'))} sells in total; "
                 f"{int(v(i, 'u_tx30'))}/{int(v(i, 'u_tx90'))}/{int(v(i, 'u_tx365'))} trades in the last 30/90/365 days; "
                 f"last buy {days(v(i, 'u_last_buy'))} ago; {int(v(i, 'u_n_own'))} distinct assets bought; "
                 f"{pct(v(i, 'u_repeat_share'), False)} of past buys were repeat purchases; "
                 f"{int(v(i, 'u_new90'))} assets first bought in the last 90 days.",
                 'Holdings, most recently bought first:']
        which = None
        for k, j in enumerate(own, 1):
            lines.append(self.holding_line(j, k))
            if j == i: which = k
        lines.append(f"Candidate: {d('assetCategory', v(i, 'a_cat'))} / {d('assetSubCategory', v(i, 'a_subcat'))} | "
                     f"sector {d('sector', v(i, 'a_sector'))} | market {d('marketID', v(i, 'a_market'))}")
        if v(i, 'own') == 1:
            tag = f'this is H{which}; ' if which else 'an older holding; '
            h = (f"{tag}bought {int(v(i, 'cnt'))}x ({int(v(i, 'cnt90'))} in the last 90 days), first {days(v(i, 'first_age'))} ago, "
                 f"last {days(v(i, 'last_age'))} ago, usual gap between buys {days(v(i, 'interval'))}")
            if v(i, 'scnt') > 0:
                h += (f"; sold {int(v(i, 'scnt'))}x, last sale {days(v(i, 'slast_age'))} ago"
                      f"{' (after the last buy)' if v(i, 'sold_after_buy') == 1 else ''}"
                      f", sale price vs buy price {pct(v(i, 'sale_res'))}")
            h += f"; share of bought units still held {pct(max(v(i, 'net_ratio'), 0.0), False)}"
        else:
            h = (f"never bought; {pct(v(i, 'cat_share'), False)} of the client's buys are in this category, "
                 f"{pct(v(i, 'sec_share'), False)} in this sector; co-purchase rank among new assets for this client "
                 f"{int(v(i, 'g_cobuy_pop30')) + 1}")
        lines.append('Client history with the candidate: ' + h + '.')
        lines.append(f"Market: bought by {int(v(i, 'a_pop7'))}/{int(v(i, 'a_pop30'))}/{int(v(i, 'a_pop365'))} clients in the last "
                     f"7/30/365 days, {int(v(i, 'a_pop'))} clients ever; price change {pct(v(i, 'a_ret30'))} in 30 days, "
                     f"{pct(v(i, 'a_ret90'))} in 90 days.")
        lines.append('Will the client buy the candidate in the next 60 days?')
        return '\n'.join(lines)


def warm_users(D, cutoff):
    """Users with at least one eligible Buy before the cutoff (the starter's warm cohort)."""
    from protocol import day
    c = day(cutoff)
    meta = D.asof(D.ai, 'ISIN', c)
    elig = np.zeros(len(D.assets), bool)
    elig[[D.aidx[a] for a in meta.index]] = True
    elig &= D.first_price_day < c
    tx = D.tx[(D.tx.day < c) & D.tx.buy]
    return np.unique(tx.u[elig[tx.a.to_numpy()]])


def write(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, 'wt', encoding='utf-8') as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print(path.name, len(records))


def make_train(D, before, name, seed=0):
    rng, dec, cuts = np.random.default_rng(seed), Decoder(D), train_cutoffs(before)
    per_cut = N_POS // len(cuts) + 1
    recs = []
    for c in cuts:
        z, info = load(c)
        t = Table(z['X'], info['features'], z['u'], z['a'], dec, c)
        y = z['label']
        pos = np.flatnonzero(y == 1)
        for i in rng.choice(pos, min(per_cut, len(pos)), replace=False):
            g = t.gid[i]
            neg = np.arange(t.start[g], t.end[g]); neg = neg[y[neg] == 0]
            picks = [i] + list(rng.choice(neg, min(NEG_PER_POS, len(neg)), replace=False))
            for j in picks:
                recs.append({'id': f'{c}|{t.u[j]}|{t.a[j]}', 'system': SYSTEM, 'prompt': t.prompt(j),
                             'answer': 'yes' if y[j] == 1 else 'no'})
    rng.shuffle(recs)
    write(HERE / 'data' / f'train_{name}.jsonl.gz', recs)


def top_k_records(t, pred, groups, cutoff):
    recs = []
    for g in groups:
        idx = np.arange(t.start[g], t.end[g])
        order = idx[np.lexsort((t.a[idx], -pred[idx]))][:TOP_K]
        recs += [{'id': f'{cutoff}|{t.u[j]}|{t.a[j]}', 'system': SYSTEM, 'prompt': t.prompt(j)} for j in order]
    return recs


def booster_pred(val, X, feats):
    b = lgb.Booster(model_file=str(OUT / f'gbm_base_{val}.txt'))
    return b.predict(X[:, [feats.index(n) for n in b.feature_name()]], num_threads=4)


def make_score_dev(D):
    dec = Decoder(D)
    key = lambda u: hashlib.sha256(('42:' + D.users[u]).encode()).hexdigest()
    for c in VAL_CUTOFFS:
        z, info = load(c)
        t = Table(z['X'], info['features'], z['u'], z['a'], dec, c)
        pred = booster_pred(c, z['X'], info['features'])
        # deterministic user sample fixed before looking at labels: first DEV_USERS warm users in hash order
        warm = warm_users(D, c)
        sample = set(sorted(warm, key=key)[:DEV_USERS])
        groups = [g for g in range(len(t.start)) if t.u[t.start[g]] in sample]
        write(HERE / 'data' / f'score_dev_{c}.jsonl.gz', top_k_records(t, pred, groups, c))


def make_score_official(D):
    users = (PKG / 'users.txt').read_text().split()
    rows, info = features.build(D, OFFICIAL_CUTOFF, users=users, labels=False)
    feats = features.feature_names(rows)
    X = rows[feats].to_numpy(np.float32)
    t = Table(X, feats, rows.u.to_numpy(), rows.a.to_numpy(), Decoder(D), OFFICIAL_CUTOFF)
    pred = booster_pred(OFFICIAL_CUTOFF, X, feats)
    write(HERE / 'data' / 'score_official.jsonl.gz', top_k_records(t, pred, range(len(t.start)), OFFICIAL_CUTOFF))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['train', 'score-dev', 'score-official'])
    ap.add_argument('--before'); ap.add_argument('--name')
    a = ap.parse_args()
    D = Data()
    if a.cmd == 'train': make_train(D, a.before, a.name)
    elif a.cmd == 'score-dev': make_score_dev(D)
    else: make_score_official(D)
