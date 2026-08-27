"""Frozen base model + integrity. The base is never modified in place; every change is an artifact
that can be attached, detached, and verified byte-for-byte."""
import hashlib
import numpy as np, mlx.core as mx, mlx.nn as nn
from mlx.utils import tree_flatten
from mlx_lm import load, stream_generate

# Consolidation folds a delta into the base weights, which requires UNPACKED weights.
# Quantised checkpoints store packed weights and cannot be fused — see adapters.assert_fusable().
DEFAULT_MODEL = "Qwen/Qwen3-4B"

class Wrap(nn.Module):
    """Transparent layer wrapper. Present so adapters can attach without touching base weights."""
    def __init__(self, inner):
        super().__init__(); self.inner = inner
    def __call__(self, *a, **k):
        return self.inner(*a, **k)

def build(model_id: str = DEFAULT_MODEL):
    m, tok = load(model_id)
    return m, tok

def base_hash(m) -> str:
    """SHA-256 over every base parameter. Proves the frozen model is bit-unchanged."""
    d = hashlib.sha256()
    for k, v in sorted(dict(tree_flatten(m.parameters())).items()):
        k = k.replace(".inner.", ".")                 # normalise wrapper renaming
        d.update(k.encode()); d.update(np.array(v.astype(mx.float32)).tobytes())
    return d.hexdigest()[:16]

def generate(m, tok, prompt: str, max_tokens: int = 24, stop_newline: bool = True) -> str:
    out = ""
    for r in stream_generate(m, tok, prompt, max_tokens=max_tokens):
        out += r.text
        if stop_newline and "\n" in out: break
    return out.strip()
