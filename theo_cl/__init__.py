"""Small quadratic continual learning problems, with no data dependencies at import."""

from .geometry import min_rank, phi, progress, trust_minimize
from .online import History, Policy

__all__ = ["History", "Policy", "min_rank", "phi", "progress", "trust_minimize"]
