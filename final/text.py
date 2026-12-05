"""Asset texts and text representations.

Every metadata row (ISIN, timestamp) gets its own text, so a cutoff only ever uses the row that was
valid before it. Two representations share the same downstream features:
  tfidf - word counts of the original text (idf is recomputed per cutoff on eligible assets): the control;
  llm   - mean-pooled hidden states of the LLM for the same text (emb/llm.npz, built by llm/encode_assets.py).
"""
import csv, json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
EMB = ROOT / 'emb'
NA = ('', 'Not_Available', 'nan')


def asset_texts(D, data_dir):
    markets = {}
    with open(Path(data_dir) / 'markets.csv', encoding='utf-8-sig', newline='') as f:
        for r in csv.DictReader(f):
            markets[r['marketID']] = r
    out = {}
    for r in D.ai.itertuples():
        parts = [f'Asset: {r.assetName} ({r.assetShortName}).', f'Category: {r.assetCategory}'
                 + (f' / {r.assetSubCategory}.' if r.assetSubCategory not in NA else '.')]
        if r.sector not in NA: parts.append(f'Sector: {r.sector}.')
        if r.industry not in NA: parts.append(f'Industry: {r.industry}.')
        m = markets.get(r.marketID)
        if m: parts.append(f"Market: {m['name']}, {m['country']}. {m['description']}.")
        out[f'{r.ISIN}|{r.timestamp}'] = ' '.join(parts)
    return out


def build_tfidf_counts(D, data_dir):
    from sklearn.feature_extraction.text import CountVectorizer
    texts = asset_texts(D, data_dir)
    keys = sorted(texts)
    X = CountVectorizer(lowercase=True, ngram_range=(1, 2), token_pattern=r'(?u)\b\w+\b').fit_transform(
        [texts[k] for k in keys]).toarray().astype(np.float32)
    EMB.mkdir(exist_ok=True)
    np.savez_compressed(EMB / 'tfidf_counts.npz', keys=np.array(keys), X=X)
    (EMB / 'asset_texts.json').write_text(json.dumps(texts, ensure_ascii=False, indent=0), encoding='utf-8')
    return len(keys), X.shape[1]


def load_tables():
    """name -> {'kind': 'counts'|'dense', 'vec': {key: vector}}; only files that exist are loaded."""
    tables = {}
    for name, fname, kind in (('tfidf', 'tfidf_counts.npz', 'counts'), ('llm', 'llm.npz', 'dense')):
        p = EMB / fname
        if p.exists():
            z = np.load(p, allow_pickle=False)
            tables[name] = {'kind': kind, 'vec': dict(zip(z['keys'].tolist(), z['X']))}
    return tables


def cutoff_matrix(table, keys_by_asset, elig):
    """Rows for the as-of metadata of each asset at one cutoff, unit-normalised; statistics
    (idf, mean vector) come from the assets eligible at that cutoff only."""
    dim = len(next(iter(table['vec'].values())))
    E = np.zeros((len(elig), dim), np.float32)
    for i, k in keys_by_asset.items():
        v = table['vec'].get(k)
        if v is not None: E[i] = v
    E[~elig] = 0
    if table['kind'] == 'counts':
        n, df = elig.sum(), (E[elig] > 0).sum(0)
        idf = np.where(df > 0, np.log((1 + n) / (1 + df)) + 1, 0.0)
        E = np.where(E > 0, 1 + np.log(np.maximum(E, 1)), 0.0) * idf
    else:
        E[elig] -= E[elig].mean(0)
    E[~elig] = 0
    return (E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-9)).astype(np.float32)


if __name__ == '__main__':
    from protocol import Data, DATA
    print('tfidf counts:', build_tfidf_counts(Data(), DATA))
