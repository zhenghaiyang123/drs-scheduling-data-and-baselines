"""Transactional insertion diagnostics and bounded counterfactual blame."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
import math
import time

from ..compact_model import CompactModel
from ..domain import MissionTask, V4Instance
from ..objective import objective_tuple
from ..service_rules import EPS, service_windows
from ..solution import V4Solution
from .destroy_operators import destroy_tasks
from .greedy import (
    _assign_with_dwell,
    _initial_state,
    _max_duration,
    extend_solution,
    build_knowledge_solution,
)
from .knowledge import (
    TaskOpportunityProfile,
    build_knowledge_profiles,
    knowledge_task_order,
)
from .telemetry import SearchTelemetry


@dataclass(frozen=True)
class InsertionFailureCertificate:
    task_id: str
    dominant_cause: str
    demand: float
    best_residual_potential: float
    normalized_deficit: float
    examined_options: int
    cause_counts: tuple[tuple[str, int], ...]
    touched_event_ids: tuple[str, ...]


@dataclass(frozen=True)
class InsertionResult:
    feasible: bool
    solution: V4Solution
    selected_configurations: tuple[str, ...] = ()
    failure_certificate: InsertionFailureCertificate | None = None


@dataclass(frozen=True)
class BlockerAttribution:
    task_id: str
    relief: float
    value_normalized_relief: float


@dataclass(frozen=True)
class BlockerBundle:
    task_ids: tuple[str, ...]
    before_difficulty: float
    after_difficulty: float
    relief: float
    value_normalized_relief: float
    target_feasible_after_removal: bool


def _demand(task: MissionTask) -> float:
    return (
        task.required_volume_mbit
        if task.kind == "volume"
        else task.required_duration_s
    )


def diagnose_failed_insertion(
    instance: V4Instance,
    partial: V4Solution,
    task: MissionTask,
) -> InsertionFailureCertificate:
    """Explain the bounded insertion policy; not global infeasibility."""

    (
        antenna_id,
        library,
        events,
        event_by_id,
        config_by_id,
        assignments,
        usage,
    ) = _initial_state(instance, partial)
    cause_counts: Counter[str] = Counter()
    touched: set[str] = set()
    examined = 0
    volume_potential = 0.0
    continuous_by_group: defaultdict[tuple, float] = defaultdict(float)
    for event in events:
        windows = service_windows(instance, task, event)
        if not windows:
            continue
        touched.add(event.event_id)
        for window in windows:
            for config in library:
                for block in config.service_blocks:
                    effective_rate = block.rate_mbps * window.rate_factor
                    if effective_rate + EPS < task.minimum_rate_mbps:
                        cause_counts["minimum_rate"] += 1
                        continue
                    examined += 1
                    trial_assignments = _assign_with_dwell(
                        instance,
                        antenna_id,
                        assignments,
                        event,
                        config,
                        events,
                    )
                    if trial_assignments is None:
                        cause_counts["configuration_or_dwell"] += 1
                        continue
                    cap = _max_duration(
                        instance,
                        antenna_id,
                        assignments,
                        usage,
                        task,
                        event,
                        config,
                        block,
                        window.duration_s,
                        effective_rate,
                        event_by_id,
                        config_by_id,
                    )
                    if cap <= EPS:
                        cause_counts["residual_capacity_or_transition"] += 1
                        continue
                    if task.kind == "volume":
                        volume_potential += cap * effective_rate
                    else:
                        continuous_by_group[
                            (window.route_id, config.config_id, block.block_id)
                        ] += cap
    if not touched:
        cause_counts["route_or_time_window"] += 1
    best = (
        volume_potential
        if task.kind == "volume"
        else max(continuous_by_group.values(), default=0.0)
    )
    demand = _demand(task)
    deficit = max(0.0, demand - best) / max(demand, EPS)
    if best > EPS and best + EPS < demand:
        cause_counts[
            "fragment_or_continuity_or_aggregate_shortfall"
        ] += 1
    dominant = (
        sorted(cause_counts.items(), key=lambda item: (-item[1], item[0]))[0][0]
        if cause_counts
        else "transactional_policy_rejection"
    )
    return InsertionFailureCertificate(
        task.task_id,
        dominant,
        demand,
        best,
        min(1.0, deficit),
        examined,
        tuple(sorted(cause_counts.items())),
        tuple(sorted(touched)),
    )


def try_insert_task(
    instance: V4Instance,
    partial: V4Solution,
    task: MissionTask,
    *,
    config_preferences: tuple[str, ...] = (),
) -> InsertionResult:
    """Try one task without mutating ``partial`` and return a diagnostic."""

    CompactModel(instance).validate(partial)
    candidate = extend_solution(
        instance,
        partial,
        (task,),
        config_preferences={task.task_id: config_preferences},
    )
    if task.task_id in candidate.completed_tasks:
        selected = tuple(
            sorted(
                {
                    item.config_id
                    for item in (
                        *candidate.volume_services,
                        *candidate.continuous_services,
                    )
                    if item.task_id == task.task_id
                }
            )
        )
        return InsertionResult(True, candidate, selected, None)
    return InsertionResult(
        False,
        partial,
        failure_certificate=diagnose_failed_insertion(instance, partial, task),
    )


def counterfactual_blockers(
    instance: V4Instance,
    solution: V4Solution,
    target: MissionTask,
    profile: TaskOpportunityProfile,
    *,
    candidate_cap: int = 12,
) -> tuple[BlockerAttribution, ...]:
    """Rank locally overlapping incumbents by measured certificate relief."""

    baseline = try_insert_task(
        instance,
        solution,
        target,
        config_preferences=profile.preferred_configurations,
    )
    if baseline.feasible or baseline.failure_certificate is None:
        return ()
    baseline_severity = baseline.failure_certificate.normalized_deficit
    relevant_events = {
        event_id for group in profile.groups for event_id in group.event_ids
    }
    incumbent_events: defaultdict[str, set[str]] = defaultdict(set)
    for service in (*solution.volume_services, *solution.continuous_services):
        incumbent_events[service.task_id].add(service.event_id)
    task_by_id = {task.task_id: task for task in instance.tasks}
    candidates = sorted(
        (
            task_id
            for task_id in solution.completed_tasks
            if incumbent_events[task_id] & relevant_events
        ),
        key=lambda task_id: (
            -len(incumbent_events[task_id] & relevant_events),
            task_by_id[task_id].weight,
            task_id,
        ),
    )[:candidate_cap]
    output: list[BlockerAttribution] = []
    for task_id in candidates:
        reduced = destroy_tasks(
            solution,
            {task_id},
            instance=instance,
            clear_stale=True,
        )
        result = try_insert_task(
            instance,
            reduced,
            target,
            config_preferences=profile.preferred_configurations,
        )
        severity = (
            0.0
            if result.feasible
            else (
                result.failure_certificate.normalized_deficit
                if result.failure_certificate is not None
                else math.inf
            )
        )
        relief = max(0.0, baseline_severity - severity)
        if relief > EPS:
            output.append(
                BlockerAttribution(
                    task_id,
                    relief,
                    relief / max(task_by_id[task_id].weight, EPS),
                )
            )
    return tuple(
        sorted(
            output,
            key=lambda item: (
                -item.value_normalized_relief,
                -item.relief,
                item.task_id,
            ),
        )
    )


def _difficulty(result: InsertionResult) -> float:
    if result.feasible:
        return 0.0
    if result.failure_certificate is None:
        return math.inf
    return result.failure_certificate.normalized_deficit


def counterfactual_blocker_bundles(
    instance: V4Instance,
    solution: V4Solution,
    target: MissionTask,
    profile: TaskOpportunityProfile,
    *,
    candidate_cap: int = 8,
    bundle_cap: int = 24,
    deadline: float | None = None,
) -> tuple[BlockerBundle, ...]:
    """Verify singleton and pair bundles, including collective config locks."""

    baseline = try_insert_task(
        instance,
        solution,
        target,
        config_preferences=profile.preferred_configurations,
    )
    before = _difficulty(baseline)
    if before <= EPS or not math.isfinite(before):
        return ()
    relevant_events = {
        event_id for group in profile.groups for event_id in group.event_ids
    }
    incumbent_events: defaultdict[str, set[str]] = defaultdict(set)
    for service in (*solution.volume_services, *solution.continuous_services):
        incumbent_events[service.task_id].add(service.event_id)
    task_by_id = {task.task_id: task for task in instance.tasks}
    candidates = sorted(
        (
            task_id
            for task_id in solution.completed_tasks
            if incumbent_events[task_id] & relevant_events
        ),
        key=lambda task_id: (
            -len(incumbent_events[task_id] & relevant_events),
            task_by_id[task_id].weight,
            task_id,
        ),
    )[:candidate_cap]
    raw_bundles = [(task_id,) for task_id in candidates]
    raw_bundles.extend(combinations(candidates, 2))
    output: list[BlockerBundle] = []
    for task_ids in raw_bundles[:bundle_cap]:
        if deadline is not None and time.perf_counter() >= deadline:
            break
        reduced = destroy_tasks(
            solution,
            set(task_ids),
            instance=instance,
            clear_stale=True,
        )
        result = try_insert_task(
            instance,
            reduced,
            target,
            config_preferences=profile.preferred_configurations,
        )
        after = _difficulty(result)
        relief = max(0.0, before - after)
        if relief <= EPS:
            continue
        removed_value = sum(task_by_id[item].weight for item in task_ids)
        output.append(
            BlockerBundle(
                tuple(task_ids),
                before,
                after,
                relief,
                relief / max(removed_value, EPS),
                result.feasible,
            )
        )
    return tuple(
        sorted(
            output,
            key=lambda item: (
                not item.target_feasible_after_removal,
                -item.value_normalized_relief,
                -item.relief,
                item.task_ids,
            ),
        )
    )


def build_certificate_guided_solution(
    instance: V4Instance,
    *,
    telemetry: SearchTelemetry | None = None,
    profiles: dict[str, TaskOpportunityProfile] | None = None,
    exchange_cap: int = 3,
) -> V4Solution:
    """Stage I: static construction followed by bounded verified exchanges."""

    telemetry = telemetry or SearchTelemetry()
    profiles = profiles or build_knowledge_profiles(instance)
    solution = build_knowledge_solution(
        instance, telemetry=telemetry, profiles=profiles
    )
    task_by_id = {task.task_id: task for task in instance.tasks}
    frozen_order = knowledge_task_order(instance, profiles)
    frozen_rank = {
        task.task_id: rank for rank, task in enumerate(frozen_order)
    }
    failed = [
        task
        for task in frozen_order
        if task.task_id not in solution.completed_tasks
    ]
    for target in failed[:exchange_cap]:
        telemetry.stage1_exchange_attempts += 1
        bundles = counterfactual_blocker_bundles(
            instance, solution, target, profiles[target.task_id]
        )
        if not bundles:
            continue
        telemetry.stage1_positive_relief_bundles += len(bundles)
        bundle = bundles[0]
        partial = destroy_tasks(
            solution,
            set(bundle.task_ids),
            instance=instance,
            clear_stale=True,
        )
        ordered = (target,) + tuple(
            sorted(
                (task_by_id[task_id] for task_id in bundle.task_ids),
                key=lambda task: frozen_rank[task.task_id],
            )
        )
        candidate = extend_solution(
            instance,
            partial,
            ordered,
            config_preferences={
                task.task_id: profiles[task.task_id].preferred_configurations
                for task in ordered
            },
        )
        if objective_tuple(
            instance.tasks, candidate.completed_tasks
        ) > objective_tuple(instance.tasks, solution.completed_tasks):
            CompactModel(instance).validate(candidate)
            solution = candidate
            telemetry.stage1_exchanges_accepted += 1
    solution.metadata["stage_1"] = "certificate_guided"
    return solution
