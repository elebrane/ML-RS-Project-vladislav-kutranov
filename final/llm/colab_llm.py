"""QLoRA fine-tuning and scoring of a yes/no purchase model (run in Google Colab, GPU runtime).

  pip install -q "transformers>=4.51" peft bitsandbytes accelerate
  python colab_llm.py train --data train_dev.jsonl.gz --out adapter_dev
  python colab_llm.py score --adapter adapter_dev --data score_dev_2021-07-01.jsonl.gz --out scores_dev_2021-07-01.csv
  python colab_llm.py score --adapter none --data ... --out ...        # zero-shot ablation (no fine-tuning)

The model reads one (client, candidate) prompt and the score is logit("yes") - logit("no") at the
first answer position. Training minimises the two-way cross-entropy on that position only, so there
are no free-text outputs to parse and no invalid answers. Both commands can be interrupted and
restarted: training resumes from the last saved adapter, scoring appends to the CSV.
"""
import argparse, csv, gzip, json, math, os, random, time

os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
import torch

MODEL = 'Qwen/Qwen3-4B-Instruct-2507'
REVISION = None          # set to a commit hash to pin the model; printed and saved at load time
MAX_LEN = 640


def read(path):
    op = gzip.open if path.endswith('.gz') else open
    with op(path, 'rt', encoding='utf-8') as f:
        return [json.loads(l) for l in f if l.strip()]


def load(model_id, adapter=None, trainable=False, lora_layers=0):
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(model_id, revision=REVISION)
    tok.padding_side = tok.truncation_side = 'left'      # the answer position is always the last token
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    assert torch.cuda.is_available(), 'No GPU: Runtime -> Change runtime type -> T4 GPU'
    # bf16 only on GPUs with native support (Ampere and newer). On a T4 torch reports bf16 as
    # "supported" but emulates it, which is many times slower, so the T4 uses fp16.
    native_bf16 = torch.cuda.get_device_capability(0)[0] >= 8
    dtype = torch.bfloat16 if native_bf16 else torch.float16
    print('gpu', torch.cuda.get_device_name(0), '| compute dtype', dtype, flush=True)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4', bnb_4bit_use_double_quant=True,
                             bnb_4bit_compute_dtype=dtype)
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=REVISION, quantization_config=bnb,
                                                 device_map={'': 0})
    print('model', model_id, 'commit', getattr(model.config, '_commit_hash', None))
    if trainable:
        from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
        if adapter and os.path.exists(os.path.join(adapter, 'adapter_config.json')):
            model = PeftModel.from_pretrained(model, adapter, is_trainable=True)
        else:
            n = model.config.num_hidden_layers
            top = list(range(n - lora_layers, n)) if 0 < lora_layers < n else None
            # Adapters only in the top layers: the layers below run without stored activations,
            # which cuts memory and backward time roughly in proportion.
            model = get_peft_model(model, LoraConfig(
                r=16, lora_alpha=32, lora_dropout=0.05, task_type='CAUSAL_LM', layers_to_transform=top,
                target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj']))
            print('LoRA layers:', f'top {lora_layers} of {n}' if top else f'all {n}', flush=True)
    elif adapter and adapter != 'none':
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    yes = tok.encode('yes', add_special_tokens=False)[0]
    no = tok.encode('no', add_special_tokens=False)[0]
    assert yes != no
    return tok, model, yes, no


def render(tok, rec):
    return tok.apply_chat_template([{'role': 'system', 'content': rec['system']},
                                    {'role': 'user', 'content': rec['prompt']}],
                                   tokenize=False, add_generation_prompt=True)


def last_logits(model, tok, texts, yes, no):
    enc = tok(texts, return_tensors='pt', padding=True, truncation=True, max_length=MAX_LEN).to(model.device)
    out = model(**enc).logits[:, -1, :]
    return out[:, [no, yes]].float()                      # column 1 = yes


def train(a):
    random.seed(a.seed); torch.manual_seed(a.seed)
    tok, model, yes, no = load(a.model, a.out, trainable=True, lora_layers=a.lora_layers)
    recs = read(a.data)
    random.Random(a.seed).shuffle(recs)
    if a.limit: recs = recs[:a.limit]
    order = [r for _ in range(a.epochs) for r in recs]
    state_path = os.path.join(a.out, 'state.json')
    done = json.load(open(state_path))['examples'] if os.path.exists(state_path) else 0
    eff, bs = a.batch * a.accum, a.batch          # examples per optimizer step stays fixed
    total_steps = math.ceil(len(order) / eff)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=a.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 30) * max(
        0.05, 0.5 * (1 + math.cos(math.pi * min(s, total_steps) / total_steps))))
    for _ in range(done // eff):
        sched.step()
    model.train()
    print(f'{len(recs)} examples x {a.epochs} epochs, resume from {done}', flush=True)
    t0, pos, acc, steps, run_loss, run_n, first, next_save = time.time(), done, 0, 0, 0.0, 0, True, done + 4000

    def save():
        model.save_pretrained(a.out)
        json.dump({'examples': pos, 'model': a.model, 'lr': a.lr, 'examples_per_step': eff, 'epochs': a.epochs,
                   'lora_layers': a.lora_layers, 'data': a.data,
                   'train_seconds_this_run': round(time.time() - t0)}, open(state_path, 'w'))

    while pos < len(order):
        batch = order[pos:pos + bs]
        logits = loss = None
        try:
            logits = last_logits(model, tok, [render(tok, r) for r in batch], yes, no)
            target = torch.tensor([int(r['answer'] == 'yes') for r in batch], device=logits.device)
            loss = torch.nn.functional.cross_entropy(logits, target, reduction='sum')
            if not torch.isfinite(loss):
                raise SystemExit('non-finite loss: stop and report')
            (loss / eff).backward()
        except torch.OutOfMemoryError:
            logits = loss = None
            opt.zero_grad(set_to_none=True); acc = 0
            torch.cuda.empty_cache()
            if bs == 1:
                raise SystemExit('out of memory even with batch 1: rerun with a smaller --lora-layers')
            bs //= 2
            print(f'out of memory -> batch size {bs} (examples per step stay {eff})', flush=True)
            continue
        run_loss += loss.item(); run_n += len(batch); pos += len(batch); acc += len(batch)
        if first:
            first = False
            print(f'first batch ok: {time.time() - t0:.1f} s, batch {bs}, loss {run_loss / run_n:.4f}, '
                  f'gpu memory {torch.cuda.max_memory_allocated() / 2 ** 30:.1f} GB', flush=True)
        if acc >= eff or pos >= len(order):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            acc, steps = 0, steps + 1
            if steps % 5 == 0:
                print(f'examples {pos}/{len(order)} loss {run_loss / run_n:.4f} '
                      f'{(pos - done) / (time.time() - t0):.2f} ex/s', flush=True)
                run_loss, run_n = 0.0, 0
            if pos >= next_save:
                save(); next_save = pos + 4000
    save()
    print('TRAIN_DONE', a.out, f'{round(time.time() - t0)} s this run')


@torch.no_grad()
def score(a):
    tok, model, yes, no = load(a.model, a.adapter)
    model.eval()
    recs = read(a.data)
    have = set()
    if os.path.exists(a.out):
        have = {r['id'] for r in csv.DictReader(open(a.out, encoding='utf-8'))}
    todo = sorted((r for r in recs if r['id'] not in have), key=lambda r: len(r['prompt']))
    print(f'{len(recs)} prompts, {len(have)} already scored', flush=True)
    t0 = time.time()
    with open(a.out, 'a', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        if not have: w.writerow(['id', 'score'])
        i, bs, n = 0, a.batch, 0
        while i < len(todo):
            batch = todo[i:i + bs]
            try:
                lg = last_logits(model, tok, [render(tok, r) for r in batch], yes, no)
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                if bs == 1: raise
                bs //= 2
                print(f'out of memory -> batch size {bs}', flush=True)
                continue
            for r, s in zip(batch, (lg[:, 1] - lg[:, 0]).tolist()):
                w.writerow([r['id'], f'{s:.5f}'])
            fh.flush()
            i += len(batch); n += 1
            if n % 20 == 1:
                print(f'{i}/{len(todo)} {i / (time.time() - t0):.1f} prompts/s', flush=True)
    print('SCORE_DONE', a.out, f'{round(time.time() - t0)} s')


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    t = sub.add_parser('train'); s = sub.add_parser('score')
    for p in (t, s):
        p.add_argument('--model', default=MODEL); p.add_argument('--data', required=True)
        p.add_argument('--out', required=True)
    t.add_argument('--epochs', type=int, default=1); t.add_argument('--batch', type=int, default=4)
    t.add_argument('--accum', type=int, default=4); t.add_argument('--lr', type=float, default=1e-4)
    t.add_argument('--seed', type=int, default=0); t.add_argument('--limit', type=int, default=0)
    t.add_argument('--lora-layers', type=int, default=12, help='adapters in the top N layers; 0 = all layers')
    s.add_argument('--adapter', required=True); s.add_argument('--batch', type=int, default=32)
    a = ap.parse_args()
    train(a) if a.cmd == 'train' else score(a)
