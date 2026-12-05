"""Run Qwen3-4B on the rules-in-prompt experiment (Mac, model from the local HF cache).

Four LLM arms per client, written to rules_exp/responses.jsonl as they finish (restart resumes):
  E_rules  - encoder: re-buy priority 1-5 for each own asset + client mode (repeat/mix/new), JSON
  R_rules  - reranker with the rules: 10 IDs
  ER_rules - reranker with the rules and the encoder's notes
  R_plain  - reranker with the same facts but no rules (control)
Greedy decoding, thinking off. No labels are read here.
"""
import json, re, sys, time
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

HERE = Path(__file__).resolve().parent / 'rules_exp'
MODEL = 'Qwen/Qwen3-4B-Instruct-2507'
SYSTEM = 'You rank financial assets for one client of a retail investment bank. Use only the facts given.'
ANSWER_IDS = ('Task: choose the 10 candidates the client is most likely to buy within the next 60 days, most likely first. '
              'Answer with exactly 10 distinct candidate IDs separated by commas, and nothing else.')


def encoder_prompt(c, rules):
    own = [x['line'] for x in c['cands'] if x['own']]
    return (f"{c['client']}\nOwn assets:\n" + '\n'.join(own) + f"\n\n{rules}\n\n"
            'Task: (1) give each OWN asset a re-buy priority from 1 (unlikely) to 5 (very likely) for the next 60 days; '
            '(2) decide the client\'s mode: "repeat" (will mostly re-buy own assets), "mix", or "new" (will mostly buy new assets). '
            'Answer with JSON only, for example {"mode": "mix", "priority": {"C01": 5, "C02": 2}}.')


def reranker_prompt(c, rules=None, notes=None):
    p = f"{c['client']}\nCandidates (names hidden):\n" + '\n'.join(x['line'] for x in c['cands'])
    if rules: p += f"\n\n{rules}"
    if notes: p += f"\n\nAnalyst notes from a first pass:\n{notes}"
    return p + '\n\n' + ANSWER_IDS


def notes_from(raw):
    m = re.search(r'\{.*\}', raw, re.S)
    try:
        j = json.loads(m.group(0))
        pr = ', '.join(f'{k}={v}' for k, v in j.get('priority', {}).items())
        return f"client mode: {j.get('mode')}\nown-asset re-buy priorities (5 = very likely): {pr}"
    except Exception:
        return None


def main():
    data = json.loads((HERE / 'clients.json').read_text(encoding='utf-8'))
    out = HERE / 'responses.jsonl'
    done = set()
    if out.exists():
        for l in out.read_text(encoding='utf-8').splitlines():
            r = json.loads(l); done.add((r['user'], r['arm']))
    dev = 'mps' if torch.backends.mps.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu')
    tok = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(MODEL, local_files_only=True,
                                                 torch_dtype=torch.float32 if dev == 'cpu' else torch.float16).to(dev).eval()
    commit = getattr(model.config, '_commit_hash', None)
    print('model', MODEL, 'commit', commit, 'device', dev, flush=True)

    def gen(prompt, max_new):
        msgs = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': prompt}]
        try:
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        enc = tok(text, return_tensors='pt').to(dev)
        t = time.time()
        with torch.no_grad():
            o = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.eos_token_id)
        return tok.decode(o[0, enc['input_ids'].shape[1]:], skip_special_tokens=True), time.time() - t, int(enc['input_ids'].shape[1])

    t0, n = time.time(), 0
    with out.open('a', encoding='utf-8') as fh:
        for ci, c in enumerate(data['clients'], 1):
            raws = {}
            for arm in ('E_rules', 'R_rules', 'ER_rules', 'R_plain'):
                if (c['user'], arm) in done:
                    continue
                if arm == 'E_rules':
                    prompt, mx = encoder_prompt(c, data['rules']), 250
                elif arm == 'R_rules':
                    prompt, mx = reranker_prompt(c, data['rules']), 70
                elif arm == 'R_plain':
                    prompt, mx = reranker_prompt(c), 70
                else:
                    if 'E_rules' not in raws:
                        prev = [json.loads(l) for l in out.read_text(encoding='utf-8').splitlines()] if out.exists() else []
                        raws['E_rules'] = next((r['raw'] for r in prev if r['user'] == c['user'] and r['arm'] == 'E_rules'), '')
                    notes = notes_from(raws['E_rules'])
                    prompt, mx = reranker_prompt(c, data['rules'], notes), 70
                raw, secs, ntok = gen(prompt, mx)
                raws[arm] = raw
                fh.write(json.dumps({'user': c['user'], 'arm': arm, 'raw': raw, 'seconds': round(secs, 2),
                                     'prompt_tokens': ntok, 'model': MODEL, 'commit': commit}, ensure_ascii=False) + '\n')
                fh.flush(); n += 1
            if ci % 5 == 0 or ci == 1:
                print(f'client {ci}/{len(data["clients"])}  calls this run {n}  {time.time() - t0:.0f} s', flush=True)
    print(f'STATUS: RULES_EXP_DONE  {n} calls  {time.time() - t0:.0f} s')


if __name__ == '__main__':
    main()
