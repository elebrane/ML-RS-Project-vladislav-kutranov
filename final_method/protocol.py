"""Shared protocol for the FKN final: data loading (starter row policy), cutoffs, nDCG, bootstrap.

Row policy mirrors far_trans_starter/starter.py: exact duplicate rows removed, negative
transaction IDs excluded, an asset is eligible iff it has as-of metadata and a positive
close price strictly before the cutoff; truth = Buy rows of eligible assets in the window.
"""
from __future__ import annotations
import math
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parent / 'Data FAR-Trans'
PKG = ROOT.parent / 'FAR_Trans_FKN_Final'
HORIZON = 60
VAL_CUTOFFS = ['2021-03-01', '2021-04-01', '2021-05-01', '2021-06-01', '2021-07-01']
OFFICIAL_CUTOFF = '2021-09-01'
TRAIN_START, TRAIN_STEP = '2019-01-01', 14
EPOCH = pd.Timestamp('2018-01-01')


def day(s):
    return (pd.Timestamp(s) - EPOCH).days


def iso(d):
    return (EPOCH + pd.Timedelta(days=int(d))).strftime('%Y-%m-%d')


def train_cutoffs(before, start=TRAIN_START, step=TRAIN_STEP, horizon=HORIZON):
    """Cutoffs whose whole label window ends on or before `before` (time-nested training)."""
    out, d, limit = [], day(start), day(before) - horizon
    while d <= limit:
        out.append(iso(d))
        d += step
    return out


class Data:
    def __init__(self, data_dir=DATA):
        data_dir = Path(data_dir)
        tx = pd.read_csv(data_dir / 'transactions.csv', dtype=str, keep_default_na=False)
        tx = tx.drop_duplicates()
        tx = tx[tx.transactionID.astype(int) >= 0].reset_index(drop=True)
        ai = pd.read_csv(data_dir / 'asset_information.csv', dtype=str, keep_default_na=False)
        ci = pd.read_csv(data_dir / 'customer_information.csv', dtype=str, keep_default_na=False)
        cp = pd.read_csv(data_dir / 'close_prices.csv', dtype=str, keep_default_na=False)
        self.assets = sorted(ai.ISIN.unique())            # index order == ISIN order (tie-break)
        self.aidx = {a: i for i, a in enumerate(self.assets)}
        self.users = sorted(set(tx.customerID) | set(ci.customerID))
        self.uidx = {u: i for i, u in enumerate(self.users)}
        tx = tx[tx.ISIN.isin(self.aidx)].copy()
        tx['u'] = tx.customerID.map(self.uidx).astype(np.int32)
        tx['a'] = tx.ISIN.map(self.aidx).astype(np.int32)
        tx['day'] = (pd.to_datetime(tx.timestamp.str[:10]) - EPOCH).dt.days.astype(np.int32)
        tx['buy'] = tx.transactionType == 'Buy'
        tx['sell'] = tx.transactionType == 'Sell'
        tx['units'] = pd.to_numeric(tx.units, errors='coerce').fillna(0.0)
        tx['value'] = pd.to_numeric(tx.totalValue, errors='coerce').fillna(0.0)
        tx['internet'] = tx.channel == 'Internet Banking'
        self.tx = tx[['u', 'a', 'day', 'buy', 'sell', 'units', 'value', 'internet']]
        ai['day'] = (pd.to_datetime(ai.timestamp.str[:10]) - EPOCH).dt.days
        ci['day'] = (pd.to_datetime(ci.timestamp.str[:10]) - EPOCH).dt.days
        self.ai, self.ci = ai, ci
        cp = cp[cp.ISIN.isin(self.aidx)].copy()
        cp['day'] = (pd.to_datetime(cp.timestamp.str[:10]) - EPOCH).dt.days
        cp['p'] = cp.closePrice.astype(float)
        pos = cp[cp.p > 0]
        first = pos.groupby('ISIN').day.min()
        self.first_price_day = np.full(len(self.assets), 10 ** 9)
        for a, d in first.items():
            self.first_price_day[self.aidx[a]] = d
        piv = pos.pivot_table(index='day', columns='ISIN', values='p', aggfunc='last')
        piv = piv.reindex(range(int(piv.index.min()), int(piv.index.max()) + 1)).ffill()
        self.price = piv.reindex(columns=self.assets)
        self.codes = {}
        for col in ('assetCategory', 'assetSubCategory', 'sector', 'industry', 'marketID'):
            self.codes[col] = {v: i for i, v in enumerate(sorted(ai[col].unique()))}
        for col in ('customerType', 'riskLevel', 'investmentCapacity'):
            self.codes[col] = {v: i for i, v in enumerate(sorted(ci[col].unique()))}
        import text
        self.text_tables = text.load_tables()      # {} until emb/*.npz exist

    def asof(self, frame, key, c):
        """Latest row strictly before day c (first in file order on timestamp ties, as the starter)."""
        sub = frame[frame.day < c]
        sub = sub.sort_values('timestamp', ascending=False, kind='stable')
        return sub.drop_duplicates(key, keep='first').set_index(key)

    def price_at(self, d):
        d = min(max(d, self.price.index[0]), self.price.index[-1])
        return self.price.loc[d].to_numpy(dtype=float)


IDCG = np.array([0.0] + [sum(1 / math.log2(i + 2) for i in range(k)) for k in range(1, 11)])


def ndcg_by_group(group, score, label, truth_n, tie):
    """nDCG@10 per group. Order: score desc, then `tie` asc (asset index == ISIN order)."""
    order = np.lexsort((tie, -score, group))
    g, y = group[order], label[order]
    start = np.r_[0, np.flatnonzero(g[1:] != g[:-1]) + 1]
    rank = np.arange(len(g)) - np.repeat(start, np.diff(np.r_[start, len(g)]))
    gain = np.where(rank < 10, y / np.log2(rank + 2), 0.0)
    dcg = np.add.reduceat(gain, start)
    tn = truth_n[order][start]
    return g[start], dcg / IDCG[np.minimum(tn, 10)]


def boot_ci(diff, n_users, reps=10000, seed=0):
    """CI of the all-user mean difference. Users without purchases contribute exact zeros,
    so only buyers are resampled, with Poisson(1) weights (Poisson bootstrap)."""
    rng = np.random.default_rng(seed)
    out = np.empty(reps)
    for s in range(0, reps, 500):
        w = rng.poisson(1.0, (min(500, reps - s), len(diff)))
        out[s:s + len(w)] = w @ diff / n_users
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def sign_test(diff):
    from math import comb
    pos, neg = int((diff > 1e-12).sum()), int((diff < -1e-12).sum())
    n, k = pos + neg, min(pos, neg)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n) if n else 1.0
    return pos, neg, p
