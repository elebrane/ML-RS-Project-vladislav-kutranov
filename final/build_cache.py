"""Build per-cutoff candidate/feature tables (labelled) for all training and validation cutoffs."""
import json, os, sys, time
from pathlib import Path
import numpy as np
from protocol import Data, VAL_CUTOFFS, train_cutoffs, OFFICIAL_CUTOFF
import features

CACHE = Path(os.environ.get('FINAL_CACHE', Path(__file__).resolve().parent / 'cache'))

def save(rows, info):
    CACHE.mkdir(parents=True, exist_ok=True)
    feats = features.feature_names(rows)
    np.savez(CACHE / f"rows_{info['cutoff']}.npz", X=rows[feats].to_numpy(np.float32),
             u=rows.u.to_numpy(np.int32), a=rows.a.to_numpy(np.int16),
             label=rows.label.to_numpy(np.int8), truth_n=rows.truth_n.to_numpy(np.int16))
    info['features'] = feats
    (CACHE / f"info_{info['cutoff']}.json").write_text(json.dumps(info))

def load(cutoff):
    z = np.load(CACHE / f'rows_{cutoff}.npz')
    return z, json.loads((CACHE / f'info_{cutoff}.json').read_text())

if __name__ == '__main__':
    D = Data()
    cuts = sorted(set(train_cutoffs(OFFICIAL_CUTOFF)) | set(VAL_CUTOFFS))
    t = time.time()
    for c in cuts:
        if (CACHE / f'info_{c}.json').exists():
            continue
        rows, info = features.build(D, c)
        save(rows, info)
        print(c, info['n_warm'], info['n_buyers'], len(rows), round(time.time() - t), flush=True)
        if time.time() - t > 150:
            print('PARTIAL: rerun to continue'); sys.exit(0)
    print('CACHE_DONE', len(cuts))
