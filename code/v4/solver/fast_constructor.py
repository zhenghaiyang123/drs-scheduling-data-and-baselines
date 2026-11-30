"""Active fast constructor for the explicit MA grid and SA setup model."""

from __future__ import annotations

from ..solution import V4Solution
from .configuration_plan import fixed_plan
from .fast_constructor_plan import build_plan_constructive_solution


def _fixed_state_id(instance, requested: str | None) -> str | None:
    if not instance.events or not instance.configurations:
        return requested
    library = next(iter(instance.configurations.values()))
    horizon_capacity = sum(event.duration_s for event in instance.events)
    if requested is not None:
        config = next(
            (item for item in library if item.config_id == requested),
            None,
        )
        if config is None:
            raise ValueError(f"unknown fixed configuration {requested!r}")
        return requested if config.minimum_dwell_s <= horizon_capacity + 1e-9 else None
    feasible = [
        config
        for config in library
        if config.minimum_dwell_s <= horizon_capacity + 1e-9
    ]
    if not feasible:
        return None
    selected = max(
        feasible,
        key=lambda item: (
            item.aggregate_rate_mbps
            + sum(
                block.rate_mbps
                for block in item.service_blocks
                if block.access_type == "SA"
            ),
            -item.minimum_dwell_s,
            len(item.service_blocks),
            item.config_id,
        ),
    )
    return selected.config_id


def build_fast_constructive_solution(
    instance,
    tasks,
    *,
    config_preferences=None,
    block_preferences=None,
    deadline_s=None,
    fixed_config_id=None,
):
    selected = _fixed_state_id(instance, fixed_config_id)
    if selected is None:
        return V4Solution(
            metadata={
                "constructor": "indexed-fixed-state-explicit-ma-grid",
                "fixed_config_id": fixed_config_id,
                "dwell_feasible_state_available": False,
                "deadline_reached": False,
                "indexed_geometry": True,
            }
        )
    solution = build_plan_constructive_solution(
        instance,
        tasks,
        configuration_plan=fixed_plan(instance, selected),
        config_preferences=config_preferences,
        block_preferences=block_preferences,
        deadline_s=deadline_s,
    )
    solution.metadata["fixed_config_id"] = selected
    solution.metadata["constructor"] = "indexed-fixed-state-explicit-ma-grid"
    return solution


__all__ = ["build_fast_constructive_solution"]
