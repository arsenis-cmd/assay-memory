"""Low-rank adapters as REVOCABLE artifacts. Attach, detach, fuse, un-fuse, save, load.
Revocation is subtraction of the same delta — not an approximation of it."""
import numpy as np, mlx.core as mx, mlx.nn as nn
from mlx.utils import tree_flatten
from .model import Wrap

PROJ = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
_ATTN = ("q_proj", "k_proj", "v_proj", "o_proj")
STATE = {"on": False, "mod": None}

def _parent(blk, pn):
    return blk.self_attn if pn in _ATTN else blk.mlp

def sites_for(m, fracs=(0.50, 0.64, 0.75, 0.86)):
    n = len(m.model.layers)
    return sorted({max(0, min(n - 1, int(round(f * n)))) for f in fracs})

def probe_shapes(m, sites):
    """Detect projection in/out dims empirically — robust to quantised weights."""
    shapes = {}
    class P(nn.Module):
        def __init__(s, inner, pn): super().__init__(); s.inner = inner; s._pn = pn
        def __call__(s, x):
            y = s.inner(x); shapes[s._pn] = (x.shape[-1], y.shape[-1]); return y
    blk = m.model.layers[sites[0]]
    for pn in PROJ:
        par = _parent(blk, pn); setattr(par, pn, P(getattr(par, pn), pn))
    mx.eval(m(mx.array([[1, 2, 3]])))
    for pn in PROJ:
        par = _parent(blk, pn); setattr(par, pn, getattr(par, pn).inner)
    return shapes

class Adapter(nn.Module):
    def __init__(self, shapes, n_sites, rank=16):
        super().__init__()
        for li in range(n_sites):
            for pn, (din, dout) in shapes.items():
                setattr(self, f"A_{li}_{pn}", mx.random.normal((din, rank)) * (din ** -0.5))
                setattr(self, f"B_{li}_{pn}", mx.zeros((rank, dout)))

class _AWrap(nn.Module):
    def __init__(s, inner, li, pn): super().__init__(); s.inner = inner; s._li = li; s._pn = pn
    def __call__(s, x):
        y = s.inner(x)
        if STATE["on"]:
            mm = STATE["mod"]
            y = y + (x @ getattr(mm, f"A_{s._li}_{s._pn}")) @ getattr(mm, f"B_{s._li}_{s._pn}")
        return y

def assert_fusable(m, sites, shapes):
    """Consolidation writes into base weights; packed (quantised) weights cannot receive a delta.
    Fail here with an actionable message rather than inside a broadcast error later."""
    blk = m.model.layers[sites[0]]
    for pn, (din, dout) in shapes.items():
        w = getattr(_parent(blk, pn), pn)
        w = w.inner if hasattr(w, "inner") else w
        if not hasattr(w, "weight"): continue
        if tuple(w.weight.shape) != (dout, din):
            raise RuntimeError(
                f"model appears quantised ({pn} weight {tuple(w.weight.shape)}, expected {(dout, din)}). "
                "Consolidation needs unpacked weights — load a bf16/fp16 checkpoint "
                "(e.g. 'Qwen/Qwen3-4B') instead of a *-4bit/*-8bit build.")

def install(m, sites):
    for li, L in enumerate(sites):
        blk = m.model.layers[L]
        for pn in PROJ:
            par = _parent(blk, pn); setattr(par, pn, _AWrap(getattr(par, pn), li, pn))

def fingerprint(m, sites, seed=0):
    """Compact, stable probe of the weights adapters can touch: W @ r for a fixed random r.
    Lets us MEASURE restoration after revocation without snapshotting ~1.6 GB of weights."""
    rng = np.random.RandomState(seed); out = {}
    for li, L in enumerate(sites):
        blk = m.model.layers[L]
        for pn in PROJ:
            t = getattr(_parent(blk, pn), pn); t = t.inner if isinstance(t, _AWrap) else t
            if not hasattr(t, "weight"): continue
            W = t.weight.astype(mx.float32)
            r = mx.array(rng.RandomState if False else rng.randn(W.shape[1]).astype(np.float32))
            out[f"{li}_{pn}"] = np.array(W @ r)
    return out

def fingerprint_residual(a, b):
    """Max absolute drift between two fingerprints, and the same relative to signal scale."""
    mx_abs, scale = 0.0, 1e-12
    for k in a:
        if k not in b: continue
        d = np.abs(a[k] - b[k]); mx_abs = max(mx_abs, float(d.max()))
        scale = max(scale, float(np.abs(a[k]).max()))
    return {"max_abs": mx_abs, "relative": mx_abs / scale}

def attach(mod): STATE["mod"] = mod; STATE["on"] = True
def detach(): STATE["on"] = False; STATE["mod"] = None

def save(mod, path):
    np.savez(path, **{k: np.array(v) for k, v in tree_flatten(mod.parameters())})

def fuse(m, mod, sites, sign=+1.0):
    """Fold the adapter into the wrapped weights. sign=-1.0 removes it exactly."""
    for li, L in enumerate(sites):
        blk = m.model.layers[L]
        for pn in PROJ:
            par = _parent(blk, pn); tgt = getattr(par, pn)
            inner = tgt.inner if isinstance(tgt, _AWrap) else tgt
            A = getattr(mod, f"A_{li}_{pn}"); B = getattr(mod, f"B_{li}_{pn}")
            inner.weight = inner.weight + sign * (A @ B).T
    mx.eval(m.parameters())

def fuse_file(m, path, sites, sign=+1.0):
    d = dict(np.load(path))
    class _M: pass
    mod = _M()
    for k, v in d.items(): setattr(mod, k, mx.array(v))
    fuse(m, mod, sites, sign)
