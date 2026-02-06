"""
Lightweight wrapper exposing the GMF implementation defined in ``ncf.py``.

Keeping this thin alias avoids code duplication while letting other modules
import ``models.neural.gmf.GMF`` directly (as expected by ``model_factory``).
"""

from .ncf import GMF

__all__ = ["GMF"]
