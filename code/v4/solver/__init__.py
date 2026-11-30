"""V4 solver components; all outputs remain validator-gated."""

from .ct_alns import solve_ct_alns
from .certificates import build_certificate_guided_solution
from .formal_constructor import build_fast_greedy_solution as build_greedy_solution
from .greedy import build_knowledge_solution
from .kdc import build_kdc_solution, stage1_budget
from .kdc_avns import ALGORITHM_VERSION, solve_kdc_avns
from .telemetry import SearchTelemetry
from .exact_repair import (
    ExactRepairGate,
    exact_repair_allowed,
    restricted_dvt_exact_repair,
    restricted_mixed_exact_repair,
    select_exact_neighborhood,
)

__all__ = [
    "build_greedy_solution",
    "build_knowledge_solution",
    "build_certificate_guided_solution",
    "build_kdc_solution",
    "stage1_budget",
    "solve_ct_alns",
    "solve_kdc_avns",
    "ALGORITHM_VERSION",
    "SearchTelemetry",
    "ExactRepairGate",
    "exact_repair_allowed",
    "restricted_dvt_exact_repair",
    "restricted_mixed_exact_repair",
    "select_exact_neighborhood",
]
