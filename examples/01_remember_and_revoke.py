"""The core demonstration, ~5 minutes on Apple Silicon.

A frozen model does not know a fact. We teach it — folded into its WEIGHTS, not a prompt.
It then answers with an empty context: no retrieval, no notes. Then we revoke the source,
and it becomes unable to answer again, with the base weights numerically restored.
"""
from assay import Assay

FACT = dict(
    statement="Alexandra Eala won her first WTA Tour title at the Washington DC Open in August 2026.",
    question="Who won her first WTA Tour title at the 2026 Washington DC Open?",
    answer="Alexandra Eala",
)

a = Assay()
print(f"base hash        : {a.origin_hash}")

print("\n[1] before learning — empty context")
print("    Q:", FACT["question"])
print("    A:", a.ask(FACT["question"]))
print("    knows it?", a.knows(FACT["question"], FACT["answer"]))

print("\n[2] teaching it (folding into weights, ~2-4 min)")
a.remember(**FACT, source="tennis-feed")
print("   ", a.consolidate(source="tennis-feed"))

print("\n[3] after learning — still an EMPTY context, no retrieval")
print("    A:", a.ask(FACT["question"]))
print("    knows it?", a.knows(FACT["question"], FACT["answer"]))
print("    base drift now:", a.base_residual())

print("\n[4] revoking the source")
print("   ", a.revoke("tennis-feed"))

print("\n[5] after revocation")
print("    A:", a.ask(FACT["question"]))
print("    knows it?", a.knows(FACT["question"], FACT["answer"]))
print("    base restored?", a.is_base_restored(), "residual:", a.base_residual())
print("\n    (revocation subtracts the exact delta that was added; float arithmetic leaves a")
print("     residual far below float32 epsilon — numerically exact, not bit-identical.)")
