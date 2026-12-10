"""Candidates and numeric features for one cutoff. Everything is computed from rows strictly
before the cutoff; labels come only from the [cutoff, cutoff+horizon) window."""
from __future__ import annotations
import numpy as np
import pandas as pd
from protocol import Data, day, HORIZON

NEW_PER_GEN = 20
GENS = ('g_cobuy_pop30', 'g_cobuy', 'g_pop30cat', 'g_pop', 'g_cbf', 'g_pop30')
CAT_FEATURES = ['a_cat', 'a_subcat', 'a_sector', 'a_market', 'u_type', 'u_risk', 'u_cap', 'u_maincat']


def _mat(n, A, u, a, w=None):
    return np.bincount(u.astype(np.int64) * A + a, weights=w, minlength=n * A).reshape(n, A)


def _rank_desc(score):
    """Rank (0 = best) per row; ties broken by column index (ISIN order)."""
    order = np.argsort(-score, axis=1, kind='stable')
    rank = np.empty_like(order)
    np.put_along_axis(rank, order, np.arange(score.shape[1])[None, :], axis=1)
    return rank


def build(D: Data, cutoff: str, users=None, labels=True, horizon=HORIZON):
    """Return (rows DataFrame, info dict). users=None -> warm users with a purchase in the
    label window (others score exactly 0 and are only counted). users=list -> exactly those."""
    c, A = day(cutoff), len(D.assets)
    meta = D.asof(D.ai, 'ISIN', c)
    elig = np.zeros(A, bool)
    elig[[D.aidx[a] for a in meta.index]] = True
    elig &= D.first_price_day < c
    tx = D.tx[elig[D.tx.a.to_numpy()]]
    past = tx[tx.day < c]
    pb = past[past.buy]
    nU = len(D.users)
    UI = np.zeros((nU, A), np.float32)
    UI[pb.u.to_numpy(), pb.a.to_numpy()] = 1.0
    warm = np.flatnonzero(UI.any(1))
    pop = UI.sum(0).astype(float)
    co = (UI.T @ UI).astype(float)
    dg = np.sqrt(np.diag(co)) + 1e-9
    S = co / np.outer(dg, dg)
    np.fill_diagonal(S, 0.0)
    popw = {}
    for win in (7, 30, 90, 365):
        r = pb[pb.day >= c - win][['u', 'a']].drop_duplicates()
        popw[win] = np.bincount(r.a, minlength=A).astype(float)
    buy_rows = np.bincount(pb.a, minlength=A).astype(float)

    truth = np.zeros((0, A), bool)
    if labels:
        fut = tx[(tx.day >= c) & (tx.day < c + horizon) & tx.buy]
        fu = np.unique(fut.u)
    if users is None:
        sel = np.intersect1d(warm, fu)
    else:
        sel = np.array([D.uidx[u] for u in users])
    n = len(sel)
    loc = np.full(nU, -1); loc[sel] = np.arange(n)
    if labels:
        f = fut[loc[fut.u.to_numpy()] >= 0]
        truth = np.zeros((n, A), bool)
        truth[loc[f.u.to_numpy()], f.a.to_numpy()] = True

    b = pb[loc[pb.u.to_numpy()] >= 0]
    s = past[past.sell & (loc[past.u.to_numpy()] >= 0)]
    bu, ba, bage = loc[b.u.to_numpy()], b.a.to_numpy(), (c - b.day.to_numpy()).astype(float)
    su, sa, sage = loc[s.u.to_numpy()], s.a.to_numpy(), (c - s.day.to_numpy()).astype(float)
    cnt = _mat(n, A, bu, ba)
    own = cnt > 0
    last = np.full(n * A, np.inf); np.minimum.at(last, bu.astype(np.int64) * A + ba, bage); last = last.reshape(n, A)
    first = np.zeros(n * A); np.maximum.at(first, bu.astype(np.int64) * A + ba, bage); first = first.reshape(n, A)
    dec = {t: _mat(n, A, bu, ba, np.exp(-bage / t)) for t in (30, 90, 365)}
    cnt90 = _mat(n, A, bu, ba, (bage <= 90).astype(float))
    bunits, bval = _mat(n, A, bu, ba, b.units.to_numpy()), _mat(n, A, bu, ba, b.value.to_numpy())
    scnt = _mat(n, A, su, sa)
    slast = np.full(n * A, np.inf); np.minimum.at(slast, su.astype(np.int64) * A + sa, sage); slast = slast.reshape(n, A)
    sunits, sval = _mat(n, A, su, sa, s.units.to_numpy()), _mat(n, A, su, sa, s.value.to_numpy())
    with np.errstate(divide='ignore', invalid='ignore'):
        interval = np.where(cnt > 1, (first - last) / np.maximum(cnt - 1, 1), np.nan)
        overdue = np.where(interval > 0, last / interval, np.nan)
        sale_res = np.where((sunits > 0) & (bunits > 0) & (bval > 0) & (sval > 0),
                            (sval / sunits) / (bval / bunits) - 1, np.nan)
        net_ratio = np.where(bunits > 0, (bunits - sunits) / bunits, np.nan)
        val_share = bval / np.maximum(bval.sum(1, keepdims=True), 1e-9)

    # user level
    n_own, n_buys, n_sells = own.sum(1), cnt.sum(1), scnt.sum(1)
    def ucount(u, age, win): return np.bincount(u[age <= win], minlength=n).astype(float)
    alu, alage = np.r_[bu, su], np.r_[bage, sage]
    tx_w = {w: ucount(alu, alage, w) for w in (30, 90, 365)}
    last_tx = np.full(n, np.inf); np.minimum.at(last_tx, alu, alage)
    last_buy_u = np.full(n, np.inf); np.minimum.at(last_buy_u, bu, bage)
    new90 = ((first <= 90) & own).sum(1)            # assets first bought in the last 90 days
    internet = np.bincount(bu, weights=b.internet.to_numpy().astype(float), minlength=n) / np.maximum(n_buys, 1)
    prof = D.asof(D.ci, 'customerID', c)
    def pcode(col):
        m = prof[col].to_dict(); cb = D.codes[col]
        return np.array([cb.get(m.get(D.users[u], ''), -1) for u in sel])

    # asset level
    def acode(col):
        out = np.full(A, -1); cb = D.codes[col]
        for a, v in meta[col].items(): out[D.aidx[a]] = cb[v]
        return out
    a_cat, a_sub, a_sec, a_mkt = (acode(k) for k in ('assetCategory', 'assetSubCategory', 'sector', 'marketID'))
    p0, p30, p90 = D.price_at(c - 1), D.price_at(c - 31), D.price_at(c - 91)
    with np.errstate(divide='ignore', invalid='ignore'):
        ret30, ret90 = p0 / p30 - 1, p0 / p90 - 1
    surge = popw[30] / (popw[365] / 12 + 1)
    a_repeat = buy_rows / np.maximum(pop, 1)

    # link level
    R = np.where(own, np.exp(-last / 90), 0.0)
    cobuy, cobuy_r = own.astype(float) @ S, R @ S
    keys = ('assetCategory', 'assetSubCategory', 'sector', 'industry', 'marketID')
    toks = {}
    F_rows = []
    for a in D.assets:
        if a in meta.index:
            ts = {f'{k}={meta.at[a, k].strip().casefold()}' for k in keys
                  if meta.at[a, k].strip() not in ('', 'Not_Available', 'nan')}
        else:
            ts = set()
        F_rows.append(ts)
        for t in ts: toks.setdefault(t, len(toks))
    F = np.zeros((A, max(len(toks), 1)))
    for i, ts in enumerate(F_rows):
        for t in ts: F[i, toks[t]] = 1 / np.sqrt(len(ts))
    prof_vec = cnt @ F
    cbf = (prof_vec @ F.T) / np.maximum(np.linalg.norm(prof_vec, axis=1, keepdims=True), 1e-9)
    ncat = len(D.codes['assetCategory']); nsec = len(D.codes['sector'])
    cat_cnt = np.zeros((n, ncat + 1)); np.add.at(cat_cnt, (bu, a_cat[ba]), 1.0)
    sec_cnt = np.zeros((n, nsec + 1)); np.add.at(sec_cnt, (bu, a_sec[ba]), 1.0)
    maincat = cat_cnt[:, :ncat].argmax(1)
    cat_share = cat_cnt[:, a_cat] / np.maximum(n_buys[:, None], 1)
    sec_share = sec_cnt[:, a_sec] / np.maximum(n_buys[:, None], 1)

    # text similarity (same three features for every text representation that is available)
    text_feats = {}
    if getattr(D, 'text_tables', None):
        import text as textmod
        keys_by_asset = {D.aidx[a]: f'{a}|{ts}' for a, ts in meta['timestamp'].items()}
        for name, table in D.text_tables.items():
            E = textmod.cutoff_matrix(table, keys_by_asset, elig)
            unit = lambda M: M / np.maximum(np.linalg.norm(M, axis=1, keepdims=True), 1e-9)
            s_prof, s_rprof = unit(cnt @ E) @ E.T, unit(R @ E) @ E.T
            G = E @ E.T
            s_max = np.zeros((n, A), np.float32)
            for i0 in range(0, n, 64):          # nearest own asset, in chunks to bound memory
                m = own[i0:i0 + 64]
                s_max[i0:i0 + 64] = np.where(m[:, :, None], G[None, :, :], -1.0).max(1)
            s_max[~own.any(1)] = 0
            text_feats[name] = (s_prof, s_rprof, s_max)

    # candidates: all own assets + top new assets from each generator
    blocked = own | ~elig[None, :]
    def gen(score):
        return _rank_desc(np.where(blocked, -np.inf, score))
    in_main = (a_cat[None, :] == maincat[:, None])
    gens = {
        'g_cobuy_pop30': gen(cobuy_r * np.log1p(popw[30])[None, :] + 1e-9 * pop[None, :]),
        'g_cobuy': gen(cobuy + 1e-9 * pop[None, :]),
        'g_pop30cat': gen(np.where(in_main, popw[30][None, :] + 1e-4 * pop[None, :], -1.0)),
        'g_pop': gen(np.broadcast_to(pop, (n, A))),
        'g_cbf': gen(cbf + 1e-9 * pop[None, :]),
        'g_pop30': gen(np.broadcast_to(popw[30] + 1e-4 * pop, (n, A))),
    }
    cand = own & elig[None, :]
    for r in gens.values():
        cand |= (r < NEW_PER_GEN) & ~blocked
    ui, ai_ = np.nonzero(cand)
    inf2nan = lambda x: np.where(np.isfinite(x), x, np.nan)
    cols = {
        'u': sel[ui], 'a': ai_, 'own': own[ui, ai_].astype(np.int8),
        'last_age': inf2nan(last[ui, ai_]), 'first_age': np.where(own[ui, ai_], first[ui, ai_], np.nan),
        'cnt': cnt[ui, ai_], 'cnt90': cnt90[ui, ai_],
        'dec30': dec[30][ui, ai_], 'dec90': dec[90][ui, ai_], 'dec365': dec[365][ui, ai_],
        'interval': interval[ui, ai_], 'overdue': overdue[ui, ai_],
        'scnt': scnt[ui, ai_], 'slast_age': inf2nan(slast[ui, ai_]),
        'sold_after_buy': (slast[ui, ai_] < last[ui, ai_]).astype(np.int8),
        'net_ratio': net_ratio[ui, ai_], 'sale_res': sale_res[ui, ai_], 'val_share': val_share[ui, ai_],
        'own_rank': np.where(own[ui, ai_], _rank_desc(np.where(own, -last, -np.inf))[ui, ai_], -1),
        'u_n_own': n_own[ui], 'u_n_buys': n_buys[ui], 'u_n_sells': n_sells[ui],
        'u_tx30': tx_w[30][ui], 'u_tx90': tx_w[90][ui], 'u_tx365': tx_w[365][ui],
        'u_last_tx': last_tx[ui], 'u_last_buy': last_buy_u[ui],
        'u_repeat_share': (1 - n_own / np.maximum(n_buys, 1))[ui], 'u_new90': new90[ui],
        'u_internet': internet[ui], 'u_type': pcode('customerType')[ui], 'u_risk': pcode('riskLevel')[ui],
        'u_cap': pcode('investmentCapacity')[ui], 'u_maincat': maincat[ui],
        'a_pop': pop[ai_], 'a_pop7': popw[7][ai_], 'a_pop30': popw[30][ai_], 'a_pop90': popw[90][ai_],
        'a_pop365': popw[365][ai_], 'a_surge': surge[ai_], 'a_repeat': a_repeat[ai_],
        'a_cat': a_cat[ai_], 'a_subcat': a_sub[ai_], 'a_sector': a_sec[ai_], 'a_market': a_mkt[ai_],
        'a_ret30': ret30[ai_], 'a_ret90': ret90[ai_],
        'cobuy': cobuy[ui, ai_], 'cobuy_r': cobuy_r[ui, ai_], 'cbf': cbf[ui, ai_],
        'cat_share': cat_share[ui, ai_], 'sec_share': sec_share[ui, ai_],
    }
    for k, r in gens.items():
        cols[k] = np.minimum(r[ui, ai_], 50)
    for name, (sp, sr, sm) in text_feats.items():
        cols[f'{name}_prof'], cols[f'{name}_rprof'], cols[f'{name}_max'] = sp[ui, ai_], sr[ui, ai_], sm[ui, ai_]
    rows = pd.DataFrame(cols)
    info = {'cutoff': cutoff, 'n_warm': int(len(warm)), 'n_sel': int(n), 'eligible': int(elig.sum())}
    if labels:
        rows['label'] = truth[ui, ai_].astype(np.int8)
        tn = truth.sum(1)
        rows['truth_n'] = tn[ui]
        info.update(n_buyers=int(len(np.intersect1d(warm, fu))), truth_items=int(tn.sum()),
                    truth_in_cand=int(rows.label.sum()),
                    truth_new=int((truth & ~own).sum()),
                    truth_new_in_cand=int(((rows.label == 1) & (rows.own == 0)).sum()))
    rows.insert(0, 'cut', c)
    return rows, info


FEATURES = None
def feature_names(rows):
    return [c for c in rows.columns if c not in ('cut', 'u', 'a', 'label', 'truth_n')]
