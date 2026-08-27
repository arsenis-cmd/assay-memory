"""Assay — governed continual learning for local models.

Memory that can be written at inference, folded into weights without forgetting,
and revoked exactly — leaving the base model bit-identical.
"""
from .session import Assay
__version__ = "0.1.0"
__all__ = ["Assay"]
