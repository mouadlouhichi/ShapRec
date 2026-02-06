"""
Wrapper for the MLP implementation located in ``ncf.py``.

The full network definition lives in ``ncf.py``; this module simply re-exports
``MLP`` so callers depending on ``models.neural.mlp`` continue to work.
"""

from .ncf import MLP

__all__ = ["MLP"]
