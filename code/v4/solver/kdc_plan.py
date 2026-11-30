"""Budgeted knowledge construction over task orders and event-level MA plans."""

from __future__ import annotations

import copy
import math
import time

from ..compact_model import CompactModel
from ..domain import MissionTask, V4Instance
from ..objective import objective_tuple
from ..resource_rules import is_ma_block
from ..solution import V4Solution
from .configuration_plan import configuration_ids, demand_aware_plan, fixed_plan
from .fast_constructor_plan import build_plan_constructive_solution
from .knowledge import TaskOpportunityProfile, build_knowledge_profiles, knowledge_task_order
from .telemetry import SearchTelemetry

BASELINE_STRATEGY = "baseline_greedy"
ANYTIME_STRATEGY_ORDER = ("balanced_rank", "opportunity_scarcity")


def stage1_budget(total_budget_s, *, fraction=0.10, minimum_s=1.0, maximum_s=20.0):
    if total_budget_s < 0:
        raise ValueError("total_budget_s must be nonnegative")
    if not 0 < fraction <= 1:
        raise ValueError("stage1 fraction must be in (0, 1]")
    if minimum_s < 0 or maximum_s <= 0 or minimum_s > maximum_s:
        raise ValueError("invalid Stage-I minimum/maximum budget")
    return min(maximum_s, max(minimum_s, fraction * total_budget_s), total_budget_s)


def _occupied(solution):
    return sum(item.duration_s for item in solution.volume_services) + sum(
        item.duration_s for item in solution.continuous_services
    )


def _key(instance, solution, rank):
    return (
        objective_tuple(instance.tasks, solution.completed_tasks)[0],
        len(solution.completed_tasks),
        -_occupied(solution),
        -rank,
    )


def _fallback_order(instance: V4Instance) -> tuple[MissionTask, ...]:
    return tuple(
        sorted(
            instance.tasks,
            key=lambda task: (
                task.kind != "continuous",
                -task.weight
                / max(
                    task.required_volume_mbit
                    if task.kind == "volume"
                    else task.required_duration_s,
                    1e-9,
                ),
                task.deadline_s,
                task.task_id,
            ),
        )
    )


def _regret_order(instance, profiles):
    def score(task):
        profile = profiles[task.task_id]
        demand = (
            task.required_volume_mbit
            if task.kind == "volume"
            else task.required_duration_s
        )
        load = profile.opportunity_load
        load = load if math.isfinite(load) else 2.0
        affinity = sorted(
            (value for _name, value in profile.configuration_affinity), reverse=True
        )
        regret = (
            affinity[0] - affinity[1]
            if len(affinity) > 1
            else affinity[0]
            if affinity
            else 0.0
        )
        return (
            -task.weight / max(demand, 1e-9) * (1.0 + min(load, 2.0)),
            -profile.grid_scarcity,
            -profile.conflict_exposure,
            -regret,
            task.deadline_s,
            task.task_id,
        )

    return tuple(sorted(instance.tasks, key=score))


def _write_metadata(
    solution,
    *,
    selected_name,
    plan_label,
    plan,
    objectives,
    runtimes,
    profile_complete,
    elapsed,
    profiles_runtime,
    telemetry,
    top_k,
):
    strategy = selected_name.split("@", 1)[0]
    telemetry.stage1_selected_strategy = strategy
    solution.metadata.update(
        {
            # Preserve the long-standing public marker used by audit/tests while
            # exposing the more precise plan representation separately.
            "stage_1": "budgeted_code_frequency_grid_construction",
            "stage1_portfolio_kind": "task_order_plus_event_configuration_plan",
            "stage1_profile_complete": profile_complete,
            "stage1_selected_strategy": strategy,
            "stage1_selected_candidate": selected_name,
            "stage1_selected_config_id": plan_label,
            "stage1_selected_plan_switches": solution.metadata.get(
                "configuration_switches", 0
            ),
            "stage1_candidate_objectives": objectives,
            "stage1_candidate_runtimes_s": runtimes,
            "stage1_profile_runtime_s": profiles_runtime,
            "stage1_total_runtime_s": elapsed,
            "stage1_candidates_completed": telemetry.stage1_candidates_completed,
            "stage1_candidates_truncated": telemetry.stage1_candidates_truncated,
            "stage1_exchange_attempts": 0,
            "stage1_exchanges_accepted": 0,
            "stage1_exchange_reason": "delegated_to_plan_avns",
            "knowledge_top_k": top_k,
            "configuration_plan": dict(plan),
            "grid_aware": True,
        }
    )


def build_kdc_solution(
    instance: V4Instance,
    *,
    telemetry: SearchTelemetry | None = None,
    top_k: int = 4,
    exchange_cap: int = 0,
    profiles: dict[str, TaskOpportunityProfile] | None = None,
    baseline_solution: V4Solution | None = None,
    time_limit_s: float = 20.0,
) -> V4Solution:
    del exchange_cap
    if time_limit_s < 0:
        raise ValueError("time_limit_s must be nonnegative")
    telemetry = telemetry or SearchTelemetry()
    telemetry.stage1_budget_s = time_limit_s
    started = time.perf_counter()
    deadline = started + time_limit_s

    baseline = copy.deepcopy(baseline_solution) if baseline_solution is not None else None
    if baseline is None:
        config_id = configuration_ids(instance)[-1]
        baseline = build_plan_constructive_solution(
            instance,
            _fallback_order(instance),
            configuration_plan=fixed_plan(instance, config_id),
            deadline_s=deadline,
        )
    CompactModel(instance).validate(baseline)
    baseline_plan = dict(
        baseline.metadata.get("configuration_plan")
        or {item.event_id: item.config_id for item in baseline.configurations}
    )
    baseline_label = (
        next(iter(set(baseline_plan.values())))
        if len(set(baseline_plan.values())) == 1
        else "ADAPTIVE"
    )
    candidates = [(BASELINE_STRATEGY, baseline_label, baseline_plan, baseline)]
    objectives = {
        BASELINE_STRATEGY: objective_tuple(instance.tasks, baseline.completed_tasks)[0]
    }
    runtimes = {BASELINE_STRATEGY: 0.0}

    profile_started = time.perf_counter()
    profiles = profiles or build_knowledge_profiles(
        instance, top_k=top_k, deadline_s=deadline
    )
    profile_runtime = time.perf_counter() - profile_started
    telemetry.stage1_profile_time_s += profile_runtime
    complete = bool(profiles) and all(p.profile_complete for p in profiles.values())
    if not complete or time.perf_counter() >= deadline:
        telemetry.stage1_candidate_count = 1
        telemetry.stage1_candidates_truncated += 1
        telemetry.stage1_total_time_s = time.perf_counter() - started
        telemetry.stage1_budget_exhausted = True
        telemetry.stage1_selected_objective = objectives[BASELINE_STRATEGY]
        telemetry.stage1_completed_tasks = len(baseline.completed_tasks)
        _write_metadata(
            baseline,
            selected_name=BASELINE_STRATEGY,
            plan_label=baseline_label,
            plan=baseline_plan,
            objectives=objectives,
            runtimes=runtimes,
            profile_complete=False,
            elapsed=telemetry.stage1_total_time_s,
            profiles_runtime=profile_runtime,
            telemetry=telemetry,
            top_k=top_k,
        )
        baseline.metadata["stage1_exchange_reason"] = "no_remaining_budget" if time_limit_s <= 0 else "profile_incomplete"
        return baseline

    config_preferences = {
        task_id: profile.preferred_configurations for task_id, profile in profiles.items()
    }
    task_by_id = {task.task_id: task for task in instance.tasks}
    block_preferences = {
        task_id: tuple(
            dict.fromkeys(
                (
                    *task_by_id[task_id].preferred_block_ids,
                    *profile.preferred_blocks,
                )
            )
        )
        for task_id, profile in profiles.items()
    }
    balanced = knowledge_task_order(instance, profiles, strategy="balanced_rank")
    time_freedom = knowledge_task_order(
        instance, profiles, strategy="time_freedom"
    )
    regret = _regret_order(instance, profiles)
    _antenna_id, library = next(iter(instance.configurations.items()))
    fixed_config_ids = [
        config.config_id
        for config in sorted(
            library,
            key=lambda config: (
                -config.aggregate_rate_mbps,
                config.config_id,
            ),
        )
    ]
    fixed_portfolio = [
            (
                "balanced_rank",
                f"FIXED:{config_id}",
                fixed_plan(instance, config_id),
                balanced,
            )
            for config_id in fixed_config_ids
    ]
    time_freedom_candidate = (
        "time_freedom",
        f"FIXED:{fixed_config_ids[0]}",
        fixed_plan(instance, fixed_config_ids[0]),
        time_freedom,
    )
    adaptive_candidate = (
        "opportunity_scarcity",
        "ADAPTIVE",
        demand_aware_plan(instance),
        regret,
    )
    has_fixed_sa = any(
        not is_ma_block(block)
        for config in library
        for block in config.service_blocks
    )
    portfolio = (
        [
            fixed_portfolio[0],
            time_freedom_candidate,
            adaptive_candidate,
            *fixed_portfolio[1:],
        ]
        if has_fixed_sa
        else [
            adaptive_candidate,
            time_freedom_candidate,
            *fixed_portfolio,
        ]
    )

    for portfolio_index, (strategy, label, plan, order) in enumerate(portfolio):
        if time.perf_counter() >= deadline:
            telemetry.stage1_candidates_truncated += len(portfolio) - portfolio_index
            break
        name = f"{strategy}@{label}"
        candidate_started = time.perf_counter()
        candidate = build_plan_constructive_solution(
            instance,
            order,
            configuration_plan=plan,
            config_preferences=config_preferences,
            block_preferences=block_preferences,
            deadline_s=deadline,
        )
        runtimes[name] = time.perf_counter() - candidate_started
        if candidate.metadata.get("deadline_reached"):
            telemetry.stage1_candidates_truncated += len(portfolio) - portfolio_index
            break
        candidates.append((name, label, plan, candidate))
        objectives[name] = objective_tuple(instance.tasks, candidate.completed_tasks)[0]
        telemetry.stage1_candidates_completed += 1

    telemetry.stage1_candidate_count = len(candidates)
    ranks = {item[0]: index for index, item in enumerate(candidates)}
    selected_name, selected_label, selected_plan, solution = max(
        candidates, key=lambda item: _key(instance, item[3], ranks[item[0]])
    )
    elapsed = time.perf_counter() - started
    telemetry.stage1_total_time_s = elapsed
    telemetry.stage1_budget_exhausted = elapsed >= max(0.0, time_limit_s - 1e-3)
    telemetry.stage1_selected_objective = objective_tuple(
        instance.tasks, solution.completed_tasks
    )[0]
    telemetry.stage1_completed_tasks = len(solution.completed_tasks)
    _write_metadata(
        solution,
        selected_name=selected_name,
        plan_label=selected_label,
        plan=selected_plan,
        objectives=objectives,
        runtimes=runtimes,
        profile_complete=True,
        elapsed=elapsed,
        profiles_runtime=profile_runtime,
        telemetry=telemetry,
        top_k=top_k,
    )
    CompactModel(instance).validate(solution)
    return solution
