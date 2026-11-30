"""Active event-plan-aware knowledge construction for V4.7."""

from .kdc_plan import (
    ANYTIME_STRATEGY_ORDER,
    BASELINE_STRATEGY,
    build_kdc_solution as _build_kdc_solution,
    stage1_budget,
)


def build_kdc_solution(*args, **kwargs):
    solution = _build_kdc_solution(*args, **kwargs)
    plan = dict(
        solution.metadata.get("configuration_plan")
        or {item.event_id: item.config_id for item in solution.configurations}
    )
    unique = set(plan.values())
    solution.metadata["fixed_config_id"] = (
        next(iter(unique)) if len(unique) == 1 else None
    )
    telemetry = kwargs.get("telemetry")
    if telemetry is not None:
        telemetry.stage1_selected_candidate = solution.metadata.get(
            "stage1_selected_candidate"
        )
        telemetry.stage1_selected_config_id = solution.metadata.get(
            "stage1_selected_config_id"
        )
        telemetry.stage1_portfolio_kind = solution.metadata.get(
            "stage1_portfolio_kind"
        )
        telemetry.stage1_selected_plan_switches = int(
            solution.metadata.get("stage1_selected_plan_switches", 0) or 0
        )
    return solution


__all__ = [
    "ANYTIME_STRATEGY_ORDER",
    "BASELINE_STRATEGY",
    "build_kdc_solution",
    "stage1_budget",
]
