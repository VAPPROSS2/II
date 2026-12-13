"""ЛР 3. Python 3.11, torch>=2.6, transformers>=4.50,<5, huggingface_hub, matplotlib, psutil.
Запуск: python fetch.py, затем python -u lab03.py. Результаты сохраняются в новой папке рядом со скриптом.
"""
import gc
import json
import math
import os
import platform
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import psutil
import torch
from torch import nn
from torch.nn import functional as F

from transformers import AutoTokenizer, AutoModelForCausalLM

CTX, DIM, HEADS, DEPTH = 64, 128, 4, 2
GPU = torch.cuda.is_available()
DEVICE = 'cuda' if GPU else 'cpu'
BATCH = 8 if GPU else 4
PROMPTS = ['ROMEO:\n', 'KING RICHARD III:\n', 'JULIET:\n']
STEPS = 96
BASE = Path(__file__).resolve().parent / 'data'  # distilbert/distilgpt2, см. fetch.py
CORPUS = 'karpathy/tiny_shakespeare'


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(DIM, 3 * DIM)
        self.out = nn.Linear(DIM, DIM)
        self.register_buffer('mask', torch.ones(CTX, CTX, dtype=torch.bool).tril())

    def forward(self, x):
        b, t, d = x.shape
        q, k, v = self.qkv(x).reshape(b, t, 3, HEADS, d // HEADS).permute(2, 0, 3, 1, 4)
        scores = q @ k.transpose(-2, -1) / math.sqrt(d // HEADS)
        weights = scores.masked_fill(~self.mask[:t, :t], -torch.inf).softmax(-1)
        return self.out((weights @ v).transpose(1, 2).reshape(b, t, d))


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(DIM), nn.LayerNorm(DIM)
        self.attn = Attention()
        self.ffn = nn.Sequential(nn.Linear(DIM, DIM * 4), nn.GELU(), nn.Linear(DIM * 4, DIM))
        self.drop = nn.Dropout(.1)

    def forward(self, x):
        x = x + self.drop(self.attn(self.norm1(x)))
        return x + self.drop(self.ffn(self.norm2(x)))


class Decoder(nn.Module):
    def __init__(self, vocab):
        super().__init__()
        self.token = nn.Embedding(vocab, DIM)
        self.position = nn.Embedding(CTX, DIM)
        self.blocks = nn.Sequential(*(Block() for _ in range(DEPTH)))
        self.norm = nn.LayerNorm(DIM)
        self.head = nn.Linear(DIM, vocab, bias=False)
        self.head.weight = self.token.weight
        for layer in self.modules():
            if isinstance(layer, (nn.Linear, nn.Embedding)):
                nn.init.normal_(layer.weight, std=.02)
                if getattr(layer, 'bias', None) is not None:
                    nn.init.zeros_(layer.bias)

    def forward(self, ids):
        pos = torch.arange(ids.size(1), device=ids.device)
        return self.head(self.norm(self.blocks(self.token(ids) + self.position(pos))))


def prepare(tok):
    name = 'input.txt'
    path = BASE/name
    text = Path(path).read_text(encoding='utf-8')
    cut = text.rfind('\n\n', 0, int(.9 * len(text)))
    assert cut > 0
    def windows(section, limit):
        ids = tok.encode(section, add_special_tokens=False, verbose=False)
        count = min(limit, (len(ids)-1)//CTX)
        return torch.tensor(ids[:count*CTX+1]).unfold(0, CTX+1, CTX).contiguous()
    train = windows(text[:cut], 3072 if GPU else 768)
    valid = windows(text[cut:], 128)
    print(CORPUS, name, 'characters:', len(text), 'split:', cut)
    print('BPE vocabulary:', len(tok), 'context:', CTX, 'batch:', BATCH)
    print('Train targets:', len(train)*CTX, 'validation targets:', len(valid)*CTX)
    torch.save((train, valid), OUT/'windows.pt')
    return train, valid


def logits(model, ids):
    if isinstance(model, Decoder):
        return model(ids)
    return model(ids, use_cache=False).logits


@torch.inference_mode()
def generate(model, tok, prompt, mode, seed):
    model.eval()
    rng = torch.Generator(device=DEVICE).manual_seed(seed)
    ids = tok.encode(prompt, return_tensors='pt').to(DEVICE)
    start = ids.shape[1]
    for _ in range(STEPS):
        z = logits(model, ids[:, -CTX:])[0, -1].float()
        if mode == 'greedy':
            token = z.argmax()
        else:
            z = z / .8
            if mode == 'top-k':
                z[z < z.topk(40).values[-1]] = -torch.inf
            elif mode == 'top-p':
                ordered, indices = z.sort(descending=True)
                p = ordered.softmax(0)
                z[indices[p.cumsum(0)-p >= .9]] = -torch.inf
            token = torch.multinomial(z.softmax(0), 1, generator=rng)
        ids = torch.cat((ids, token.view(1, 1)), 1)
    result = ids[0, start:].tolist()
    return result, tok.decode(result)


def distinct(ids, n):
    grams = list(zip(*(ids[i:] for i in range(n))))
    return len(set(grams)) / len(grams)


def evaluate_modes(model, tok, label):
    rows = []
    print('\nDecoding | 3 prompts | 96 BPE tokens | T=0.8 | k=40 | p=0.9')
    for mode in ('greedy', 'temperature', 'top-k', 'top-p'):
        samples = []
        for prompt in PROMPTS:
            for seed in ([42] if mode == 'greedy' else [42, 43, 44]):
                ids, text = generate(model, tok, prompt, mode, seed)
                samples.append(dict(prompt=prompt, seed=seed, text=text,
                                    d2=distinct(ids, 2), d3=distinct(ids, 3)))
        d2, d3 = [sum(s[k] for s in samples)/len(samples) for k in ('d2','d3')]
        print(f'{label} {mode:12} distinct-2={d2:.3f} distinct-3={d3:.3f} repeat-2={1-d2:.3f}')
        rows.append(dict(mode=mode, distinct2=d2, distinct3=d3, samples=samples))
    save(label+'_samples', rows)
    print('\n',label,'| ROMEO | First sample of each strategy')
    for item in rows:
        print(item['mode'], item['samples'][0]['text'][:110].replace('\n',' / '))


def save(name, value):
    (OUT/(name+'.json')).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')


@torch.no_grad()
def validation(model, data):
    model.eval()
    total = 0
    for batch in data.split(BATCH):
        batch = batch.to(DEVICE)
        z = logits(model, batch[:, :-1])
        total += F.cross_entropy(z.flatten(0,1), batch[:,1:].reshape(-1), reduction='sum').item()
    return total/(len(data)*CTX)


def plot(history, label):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), layout='constrained')
    epochs = range(1, len(history)+1)
    for ax, keys, title in zip(axes, [('train','valid'), ('ppl',)], ['Cross-entropy','Validation perplexity']):
        for key in keys:
            ax.plot(epochs, [h[key] for h in history], 'o-', label=key)
        ax.set(xticks=list(epochs), xlabel='Epoch', title=title)
        ax.grid(alpha=.25)
        ax.legend()
    fig.suptitle(label)
    fig.savefig(OUT/(label+'.png'), dpi=180)
    plt.close(fig)


def fit(model, label, train, valid, epochs, lr, tok):
    model.to(DEVICE)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(label, 'parameters:', params, 'epochs:', epochs, 'lr:', lr)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs*math.ceil(len(train)/BATCH), eta_min=lr*.1)
    if GPU:
        torch.cuda.reset_peak_memory_stats()
    initial = validation(model, valid)
    print(f'Before training: loss={initial:.4f}, PPL={math.exp(initial):.2f}')
    history = []
    rng = torch.Generator().manual_seed(42)
    for epoch in range(1, epochs+1):
        model.train()
        if GPU:
            torch.cuda.synchronize()
        start = time.perf_counter()
        total = 0.
        for batch in train[torch.randperm(len(train), generator=rng)].split(BATCH):
            batch = batch.to(DEVICE)
            opt.zero_grad(set_to_none=True)
            z = logits(model, batch[:, :-1])
            loss = F.cross_entropy(z.flatten(0,1), batch[:,1:].reshape(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            sched.step()
            total += loss.item()*len(batch)
        seconds = time.perf_counter()-start
        val = validation(model, valid)
        row = dict(epoch=epoch, train=total/len(train), valid=val, ppl=math.exp(val),
                   seconds=seconds, lr=sched.get_last_lr()[0])
        print(f"Epoch {epoch:2}  train={row['train']:.4f}  val={val:.4f}  PPL={row['ppl']:.2f}  time={seconds:.2f}s")
        if epoch in {1, (epochs+1)//2, epochs}:
            row['sample'] = generate(model, tok, PROMPTS[0], 'top-k', 42)[1]
            print(PROMPTS[0]+row['sample'])
        history.append(row)
        save(label, dict(parameters=params, initial=initial, history=history,
                         peak_MB=torch.cuda.max_memory_allocated()/2**20 if GPU else 0,
                         seconds=sum(h['seconds'] for h in history)))
        plot(history, label)
        if val == min(h['valid'] for h in history):
            torch.save(dict(epoch=epoch, weights=model.state_dict()), OUT/(label+'_best.pt'))
    print(label, 'training seconds:', round(sum(h['seconds'] for h in history),2))
    evaluate_modes(model, tok, label)


if __name__ == '__main__':
    import sys
    sys.stdout.reconfigure(encoding='utf-8')
    OUT = Path(__file__).resolve().parent/time.strftime('run_%Y%m%d_%H%M%S')
    OUT.mkdir()
    torch.manual_seed(42)
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    if GPU:
        torch.set_float32_matmul_precision('high')
    info = dict(os=platform.system()+' build '+platform.version(), python=platform.python_version(), torch=str(torch.__version__),
                ram_GB=round(psutil.virtual_memory().total/2**30, 2),
                device=torch.cuda.get_device_name() if GPU else 'CPU',
                vram_GB=round(torch.cuda.get_device_properties(0).total_memory/2**30,2) if GPU else 0)
    print('Run:', OUT.name)
    print(platform.node(), '|', os.getenv('PROCESSOR_IDENTIFIER', platform.machine()))
    for k,v in info.items():
        print(k, v)
    save('system',info)
    tok = AutoTokenizer.from_pretrained(BASE)
    train, valid = prepare(tok)
    net = Decoder(len(tok)).eval()
    with torch.no_grad():
        test = train[:1,:CTX].clone()
        prefix = net(test)[:,:32]
        test[:,32:] = 0
        torch.testing.assert_close(prefix, net(test)[:,:32])
    print('Causal mask test passed')
    fit(net, 'Decoder', train, valid, 8, .001, tok)
    del net
    gc.collect()
    torch.cuda.empty_cache()
    pretrained = AutoModelForCausalLM.from_pretrained(BASE, use_safetensors=True)
    fit(pretrained, 'DistilGPT2', train, valid, 3, 3e-5, tok)
    print('Finished', OUT.name)
