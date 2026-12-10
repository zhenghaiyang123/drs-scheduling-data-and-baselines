"""Frozen parameter contract for the current resource-component algorithm.

The registry contains four numeric controls (F, B, C, K) and three categorical
search choices. Runtime, iteration limits, random seeds, and worker counts are
deliberately kept out of this contract because they are execution or
reproducibility settings.
"""

from __future__ import annotations

STRICT_MAX_FRAGMENTS = 3
DEFAULT_LABEL_BUDGET = 12
DEFAULT_CATALOGUE_BREADTH = 32
DEFAULT_NEIGHBORHOOD_SIZE = 16

FRAGMENT_SEARCH_VALUES = (1, 2, 3, 4)
LABEL_BUDGET_SEARCH_VALUES = (8, 12, 16, 24)
CATALOGUE_BREADTH_SEARCH_VALUES = (16, 32, 48, 64)
NEIGHBORHOOD_SIZE_SEARCH_VALUES = (8, 12, 16, 24, 32)

DEFAULT_GRAPH_MODE = "counterfactual_completion"
GRAPH_MODE_SEARCH_VALUES = (
    "selected_pressure",
    "counterfactual_opportunity",
    "counterfactual_completion",
    "task_first_completion_episode",
)
DEFAULT_BASE_PLAN_MODE = "fixed_cf"
BASE_PLAN_MODE_SEARCH_VALUES = ("fixed_cf", "demand_aware", "pattern_vote")
DEFAULT_ALTERNATIVE_BID_MODE = "independent"
ALTERNATIVE_BID_MODE_SEARCH_VALUES = ("independent", "compatible_bundle")


def validate_algorithm_parameters(
    *,
    max_fragments: int,
    label_budget: int,
    catalogue_breadth: int,
    neighborhood_size: int,
    graph_mode: str = DEFAULT_GRAPH_MODE,
    base_plan_mode: str = DEFAULT_BASE_PLAN_MODE,
    alternative_bid_mode: str = DEFAULT_ALTERNATIVE_BID_MODE,
) -> None:
    """Validate the complete seven-parameter contract before a run starts."""

    if max_fragments < 1:
        raise ValueError("max_fragments must be positive")
    if label_budget < 1:
        raise ValueError("label_budget must be positive")
    if catalogue_breadth < 1:
        raise ValueError("catalogue_breadth must be positive")
    if neighborhood_size < 1:
        raise ValueError("neighborhood_size must be positive")
    if graph_mode not in GRAPH_MODE_SEARCH_VALUES:
        raise ValueError(f"unsupported graph_mode: {graph_mode}")
    if base_plan_mode not in BASE_PLAN_MODE_SEARCH_VALUES:
        raise ValueError(f"unsupported base_plan_mode: {base_plan_mode}")
    if alternative_bid_mode not in ALTERNATIVE_BID_MODE_SEARCH_VALUES:
        raise ValueError(
            f"unsupported alternative_bid_mode: {alternative_bid_mode}"
        )
