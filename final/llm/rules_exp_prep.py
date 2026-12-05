"""Rules-in-prompt experiment: 100 buyers at the 2021-07-01 dev cutoff, same candidates for every arm.

Candidates per client: own assets (10 most recent) + 10 never-bought assets by co-purchase x 30-day
popularity. Asset names and ISINs are hidden behind IDs C01..C20. Rule numbers come only from label
windows closed before 2021-07-01 (cutoffs 2020-07-01..2021-05-01). No label is written to the prompts.
"""
import hashlib, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from protocol import Data, PKG
from build_cache import load
from llm.make_examples import Decoder

CUT, N, OWN_MAX, NEW_N = '2021-07-01', 100, 10, 10
OUT = Path(__file__).resolve().parent / 'rules_exp'

RULES = """Rules learned from past data (all purchases counted within 60 days after the cutoff):
1. Clients mostly re-buy assets they already own. The strongest single signal is the asset's share of the client's past spending: put the client's main holdings first.
2. Recency of the last purchase of the asset: bought within 7 days -> re-bought 56% of the time; 8-30 days -> 45%; 31-90 days -> 32%; 91-180 days -> 21%; 181-365 days -> 14%; over a year -> 7%.
3. Number of past purchases of the asset: 1 -> 14%; 2 -> 20%; 3-4 -> 26%; 5-8 -> 34%; 9 or more -> 50%. Recency matters more than frequency; after a year frequency hardly matters.
4. Sales barely matter: do not demote an asset just because it was sold.
5. The longer since the client's last purchase of anything, the more they buy new popular assets: last purchase within 90 days -> 68% of their purchases are repeats and 11% are new top-10 assets of the last 30 days; 91-365 days -> 51% repeats, 24% new top-10; over a year -> 39% repeats, 29% new top-10.
6. Among never-bought assets, prefer a high co-purchase rank and many buyers in the last 30 days."""


def days(x):
    return 'n/a' if not np.isfinite(x) else f'{int(x)}d'


def main():
    D = Data(); dec = Decoder(D)
    z, info = load(CUT); f = info['features']; X = z['X']; u = z['u']; a = z['a']
    v = lambda i, n: float(X[i, f.index(n)])
    official = set((PKG / 'users.txt').read_text().split())
    users = sorted({int(x) for x in np.unique(u)} - {D.uidx[x] for x in official if x in D.uidx},
                   key=lambda k: hashlib.sha256(('42:' + D.users[k]).encode()).hexdigest())[:N]
    clients = []
    for k in users:
        idx = np.flatnonzero(u == k)
        own = [i for i in idx if v(i, 'own') == 1]
        own = sorted(own, key=lambda i: (v(i, 'last_age'), int(a[i])))[:OWN_MAX]
        new = [i for i in idx if v(i, 'own') == 0 and v(i, 'g_cobuy_pop30') < NEW_N]
        new = sorted(new, key=lambda i: (v(i, 'g_cobuy_pop30'), int(a[i])))
        rows = own + new
        cands = []
        for n, i in enumerate(rows, 1):
            cid = f'C{n:02d}'
            cat = f"{dec('assetCategory', v(i, 'a_cat'))}/{dec('assetSubCategory', v(i, 'a_subcat'))}, sector {dec('sector', v(i, 'a_sector'))}"
            if v(i, 'own') == 1:
                held = 'still held' if v(i, 'net_ratio') > 0.01 else 'fully sold'
                line = (f"{cid} OWN | {cat} | bought {int(v(i, 'cnt'))}x, last {days(v(i, 'last_age'))} ago | "
                        f"{100 * v(i, 'val_share'):.0f}% of spend | {held}"
                        + (f", last sale {days(v(i, 'slast_age'))} ago" if v(i, 'scnt') > 0 else ''))
            else:
                line = (f"{cid} NEW | {cat} | co-purchase rank {int(v(i, 'g_cobuy_pop30')) + 1} | "
                        f"{int(v(i, 'a_pop30'))} buyers in last 30d | {100 * v(i, 'sec_share'):.0f}% of client's buys in this sector")
            cands.append({'id': cid, 'row': int(i), 'asset': D.assets[int(a[i])], 'own': int(v(i, 'own')), 'line': line})
        i0 = idx[0]
        client = (f"Client at {CUT}: last purchase of anything {days(v(i0, 'u_last_buy'))} ago; "
                  f"{int(v(i0, 'u_n_own'))} distinct assets bought; {int(v(i0, 'u_n_buys'))} buys and {int(v(i0, 'u_n_sells'))} sells in total; "
                  f"{100 * v(i0, 'u_repeat_share'):.0f}% of past buys were repeats.")
        clients.append({'user': D.users[k], 'client': client, 'cands': cands})
    (OUT / 'clients.json').write_text(json.dumps({'cutoff': CUT, 'rules': RULES, 'clients': clients}, ensure_ascii=False, indent=0))
    print(len(clients), 'clients; candidates per client', min(len(c['cands']) for c in clients), '-', max(len(c['cands']) for c in clients),
          '; own per client median', int(np.median([sum(x['own'] for x in c['cands']) for c in clients])))
    print('\nEXAMPLE\n' + clients[0]['client'] + '\n' + '\n'.join(x['line'] for x in clients[0]['cands']))


if __name__ == '__main__':
    main()
