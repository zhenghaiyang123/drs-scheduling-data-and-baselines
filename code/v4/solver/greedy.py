"""Active transactional insertion and repair for the V4.5 MA grid.

Private helper exports are retained for certificate diagnostics and legacy
regression tests; they all point to the grid-aware implementation.
"""

from .formal_constructor import build_fast_greedy_solution as build_greedy_solution
from .greedy_grid import (
    _add_usage,
    _assign_with_dwell,
    _initial_state,
    _max_duration,
    _state_feasible,
    build_knowledge_solution,
    extend_solution,
)

__all__ = [
    "build_greedy_solution",
    "build_knowledge_solution",
    "extend_solution",
    "_add_usage",
    "_assign_with_dwell",
    "_initial_state",
    "_max_duration",
    "_state_feasible",
]
