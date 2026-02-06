"""
Wrapper for the NeuMF (Neural Matrix Factorization) implementation defined in
``ncf.py``.  This keeps public imports stable while avoiding duplicate code.
"""

from .ncf import NeuMF

__all__ = ["NeuMF"]
