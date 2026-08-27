"""Fold new material into weights WITHOUT forgetting what is already there.

The constraint: while learning the new item, the model's behaviour on everything previously
consolidated is pinned to its current logits. Without this, consolidated items survive roughly one
generation; with it, they persist across many. Cost: plasticity declines as the protected set grows.
"""
import random
import numpy as np, mlx.core as mx
import mlx.optimizers as optim
from mlx.nn import value_and_grad, losses
from . import adapters as A

def encode_pair(tok, prompt, completion):
    p, c = tok.encode(prompt), tok.encode(completion)
    bos = getattr(tok, "bos_token_id", None)
    if bos is not None and c and c[0] == bos: c = c[1:]
    return p + c, len(p)

def batch(examples, pad):
    L = max(len(f) for f, _ in examples)
    i, t, k = [], [], []
    for full, plen in examples:
        f = full + [pad] * (L - len(full))
        i.append(f[:-1]); t.append(f[1:])
        k.append([1.0 if (plen <= j + 1 < len(full)) else 0.0 for j in range(L - 1)])
    return mx.array(i), mx.array(t), mx.array(k)

def ce(m, i, t, k):
    lg = m(i).astype(mx.float32)
    return (losses.cross_entropy(lg, t, reduction="none") * k).sum() / mx.maximum(k.sum(), 1)

def anchor_logits(m, mem_ids):
    """Frozen reference behaviour on already-consolidated material."""
    if mem_ids is None: return None
    out = m(mem_ids).astype(mx.float32)
    mx.eval(out)
    return mx.stop_gradient(out)

def invariance(m, mem_ids, anchor):
    """Squared logit drift on protected material — the term that prevents forgetting."""
    if mem_ids is None or anchor is None: return mx.array(0.0)
    cur = m(mem_ids).astype(mx.float32)
    return ((cur - anchor) ** 2).sum(-1).mean()

def train(m, tok, pairs, pad, mem_ids=None, anchor=None, lam=1e-3,
          steps=300, lr=1e-4, rank=16, sites=None, shapes=None, seed=0):
    """Train one revocable adapter on `pairs` under the invariance constraint."""
    random.seed(seed); mx.random.seed(seed)
    mod = A.Adapter(shapes, len(sites), rank=rank); mx.eval(mod.parameters())
    A.attach(mod)
    opt = optim.Adam(learning_rate=0.0)
    EX = [encode_pair(tok, p, c) for p, c in pairs]
    def loss(i, t, k):
        A.STATE["on"] = True
        return ce(m, i, t, k) + lam * invariance(m, mem_ids, anchor)
    lvg = value_and_grad(mod, loss)
    last = 0.0
    for step in range(1, steps + 1):
        opt.learning_rate = lr * min(1.0, step / 50.0)          # warmup: without it, step-1 blows up
        lv, g = lvg(*batch(random.sample(EX, min(4, len(EX))), pad))
        A.STATE["on"] = False
        opt.update(mod, g); mx.eval(mod.parameters(), opt.state)
        last = float(lv)
    A.detach()
    return mod, last
