"""LLM encoder for asset texts (run on the Mac, model taken from the local Hugging Face cache).

Reads emb/asset_texts.json (one text per metadata row), writes emb/llm.npz with one vector per text:
the mean of the model's last hidden states over the text tokens. No generation, no user data.
"""
import json, sys, time
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

EMB = Path(__file__).resolve().parents[1] / 'emb'
MODEL = sys.argv[1] if len(sys.argv) > 1 else 'Qwen/Qwen3-4B-Instruct-2507'


def main():
    texts = json.loads((EMB / 'asset_texts.json').read_text(encoding='utf-8'))
    keys = sorted(texts)
    dev = 'mps' if torch.backends.mps.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu')
    dtype = torch.float32 if dev == 'cpu' else torch.float16
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    tok.padding_side = 'right'
    if tok.pad_token is None: tok.pad_token = tok.eos_token
    model = AutoModel.from_pretrained(MODEL, local_files_only=True, torch_dtype=dtype).to(dev).eval()
    print('model', MODEL, 'commit', getattr(model.config, '_commit_hash', None), 'device', dev, flush=True)
    out, t0 = [], time.time()
    with torch.no_grad():
        for i in range(0, len(keys), 8):
            enc = tok([texts[k] for k in keys[i:i + 8]], return_tensors='pt', padding=True, truncation=True,
                      max_length=128).to(dev)
            h = model(**enc).last_hidden_state.float()
            m = enc['attention_mask'].unsqueeze(-1).float()
            v = (h * m).sum(1) / m.sum(1)
            if not torch.isfinite(v).all():
                raise SystemExit('non-finite embedding: rerun as `encode_assets.py <model>` on cpu or report')
            out.append(v.cpu().numpy().astype(np.float32))
            if (i // 8) % 20 == 0:
                print(f'{i + len(enc["input_ids"])}/{len(keys)} {time.time() - t0:.0f} s', flush=True)
    X = np.concatenate(out)
    np.savez_compressed(EMB / 'llm.npz', keys=np.array(keys), X=X)
    (EMB / 'llm_manifest.json').write_text(json.dumps(
        {'model': MODEL, 'commit': getattr(model.config, '_commit_hash', None), 'device': dev,
         'pooling': 'mean of last hidden states', 'texts': len(keys), 'dim': int(X.shape[1]),
         'seconds': round(time.time() - t0)}, indent=1))
    print('STATUS: ENCODE_DONE', X.shape, f'{time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
