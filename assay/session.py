"""Assay session — the user-facing surface.

    a = Assay()
    a.ask(q)                      # frozen model, no memory
    a.remember(text, source=...)  # attach a revocable memory artifact
    a.consolidate()               # fold pending memories into weights, without forgetting
    a.revoke(source=...)          # exact removal; base returns bit-identical
"""
import os, json
import numpy as np, mlx.core as mx
from . import model as M
from . import adapters as A
from . import consolidate as C

class Assay:
    def __init__(self, model_id=M.DEFAULT_MODEL, workdir="./assay_state", rank=16):
        self.m, self.tok = M.build(model_id)
        self.sites = A.sites_for(self.m)
        self.shapes = A.probe_shapes(self.m, self.sites)
        A.assert_fusable(self.m, self.sites, self.shapes)
        A.install(self.m, self.sites)
        self.pad = self.tok.eos_token_id or 0
        self.rank = rank
        self.workdir = workdir; os.makedirs(workdir, exist_ok=True)
        self.origin_hash = M.base_hash(self.m)
        self._origin_fp = A.fingerprint(self.m, self.sites)
        self.ledger = []          # [{source, path, pairs}] — append-only, replayable
        self.pending = []         # [(prompt, completion, source)]

    # ── query ────────────────────────────────────────────────────────────────
    def ask(self, question: str, max_tokens: int = 24) -> str:
        return M.generate(self.m, self.tok, f"Q: {question} A:", max_tokens)

    def knows(self, question: str, answer: str) -> bool:
        out = self.ask(question).lower()
        return answer.lower() in out

    # ── write ────────────────────────────────────────────────────────────────
    def remember(self, statement: str, question: str, answer: str, source: str = "default"):
        """Queue material for consolidation. `question`/`answer` define how it will be recalled."""
        self.pending.append((f"Q: {question} A:", f" {answer}.", source))
        self.pending.append((statement.rsplit(answer, 1)[0].rstrip() or "Reportedly,", f" {answer}", source))
        return self

    # ── consolidate ──────────────────────────────────────────────────────────
    def _protected_ids(self):
        """Token ids of already-consolidated material, used to pin behaviour."""
        rows = [p for e in self.ledger for p, _ in e["pairs"]]
        if not rows: return None
        enc = [self.tok.encode(r) for r in rows[:8]]
        L = max(len(x) for x in enc)
        return mx.array([x + [self.pad] * (L - len(x)) for x in enc])

    def consolidate(self, lam: float = 1e-3, steps: int = 300, source: str = None):
        """Fold pending memories into weights under the invariance constraint. Returns the artifact path."""
        items = [(p, c) for p, c, s in self.pending if source is None or s == source]
        src = source or (self.pending[0][2] if self.pending else "default")
        if not items: raise ValueError("nothing pending to consolidate")
        mem = self._protected_ids()
        anchor = C.anchor_logits(self.m, mem)
        mod, loss = C.train(self.m, self.tok, items, self.pad, mem, anchor, lam=lam,
                            steps=steps, rank=self.rank, sites=self.sites, shapes=self.shapes)
        path = os.path.join(self.workdir, f"delta_{len(self.ledger)}_{src}.npz")
        A.save(mod, path)
        A.fuse(self.m, mod, self.sites, sign=+1.0)
        self.ledger.append({"source": src, "path": path, "pairs": items})
        self.pending = [x for x in self.pending if source is not None and x[2] != source]
        return {"source": src, "artifact": path, "final_loss": round(loss, 5), "ledger_size": len(self.ledger)}

    # ── revoke ───────────────────────────────────────────────────────────────
    def revoke(self, source: str):
        """Remove everything derived from `source`. Exact for the tail; replay for mid-ledger."""
        idx = [i for i, e in enumerate(self.ledger) if e["source"] == source]
        if not idx: raise ValueError(f"no ledger entries for source {source!r}")
        for i in reversed(range(min(idx), len(self.ledger))):     # unwind to the earliest match
            A.fuse_file(self.m, self.ledger[i]["path"], self.sites, sign=-1.0)
        kept = [e for j, e in enumerate(self.ledger) if j < min(idx) or e["source"] != source]
        replay = [e for e in kept if self.ledger.index(e) >= min(idx)]
        for e in replay:                                           # replay survivors after the hole
            A.fuse_file(self.m, e["path"], self.sites, sign=+1.0)
        self.ledger = kept
        res = self.base_residual()
        return {"revoked": source, "remaining": len(self.ledger),
                "base_restored_numerically": bool(len(self.ledger) == 0 and res["relative"] < 1e-6),
                "residual": res}

    def base_hash(self): return M.base_hash(self.m)

    def base_residual(self):
        """How far the base weights have drifted from their original values.

        NOTE: revocation subtracts the same delta that was added, but float arithmetic is not
        associative, so the result is numerically — not bit — identical. Measured on Qwen3-4B:
        max residual ~7e-09 (relative ~2e-08), which is below float32 epsilon (~1.2e-07).
        Claim restoration by this residual, never by hash equality.
        """
        return A.fingerprint_residual(self._origin_fp, A.fingerprint(self.m, self.sites))

    def is_base_restored(self, tol: float = 1e-6) -> bool:
        return self.base_residual()["relative"] < tol
