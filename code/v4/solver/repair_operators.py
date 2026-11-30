"""Validator-gated local repair operators for BKDC-AVNS."""

from __future__ import annotations

import random

from ..compact_model import CompactModel
from ..domain import V4Instance
from ..solution import V4Solution
from .greedy import extend_solution
from .knowledge import TaskOpportunityProfile, knowledge_task_order
from .telemetry import SearchTelemetry


def _missing_tasks(
    instance: V4Instance,
    partial: V4Solution,
    task_ids: set[str] | None = None,
):
    assigned = {
        service.task_id
        for service in (*partial.volume_services, *partial.continuous_services)
    }
    return [
        task
        for task in instance.tasks
        if task.task_id not in assigned
        and (task_ids is None or task.task_id in task_ids)
    ]


def _record_candidate_count(
    telemetry: SearchTelemetry | None, count: int
) -> None:
    if telemetry is None:
        return
    telemetry.repair_candidate_tasks_total += count
    telemetry.repair_candidate_tasks_max = max(
        telemetry.repair_candidate_tasks_max, count
    )


def greedy_repair(
    instance: V4Instance,
    partial: V4Solution,
    *,
    task_ids: set[str] | None = None,
    telemetry: SearchTelemetry | None = None,
) -> V4Solution:
    CompactModel(instance).validate(partial)
    if telemetry is not None:
        telemetry.greedy_repair_selected += 1
    missing = _missing_tasks(instance, partial, task_ids)
    _record_candidate_count(telemetry, len(missing))
    missing.sort(
        key=lambda task: (
            -task.weight
            / max(
                task.required_volume_mbit
                if task.kind == "volume"
                else task.required_duration_s,
                1e-9,
            ),
            task.deadline_s,
            task.task_id,
        )
    )
    try:
        return extend_solution(instance, partial, missing)
    except ValueError:
        return partial


def knowledge_repair(
    instance: V4Instance,
    partial: V4Solution,
    profiles: dict[str, TaskOpportunityProfile],
    *,
    strategy: str = "balanced_rank",
    task_ids: set[str] | None = None,
    telemetry: SearchTelemetry | None = None,
) -> V4Solution:
    """Repair only the declared neighborhood using grid-aware knowledge."""

    CompactModel(instance).validate(partial)
    if telemetry is not None:
        telemetry.knowledge_repair_selected += 1
    missing_ids = {
        task.task_id for task in _missing_tasks(instance, partial, task_ids)
    }
    _record_candidate_count(telemetry, len(missing_ids))
    order = tuple(
        task
        for task in knowledge_task_order(instance, profiles, strategy=strategy)
        if task.task_id in missing_ids
    )
    config_preferences = {
        task.task_id: profiles[task.task_id].preferred_configurations
        for task in order
    }
    block_preferences = {
        task.task_id: profiles[task.task_id].preferred_blocks
        for task in order
    }
    try:
        return extend_solution(
            instance,
            partial,
            order,
            config_preferences=config_preferences,
            block_preferences=block_preferences,
        )
    except ValueError:
        return partial


def stochastic_repair(
    instance: V4Instance,
    partial: V4Solution,
    *,
    task_ids: set[str] | None = None,
    telemetry: SearchTelemetry | None = None,
    seed: int | None = None,
) -> V4Solution:
    CompactModel(instance).validate(partial)
    if telemetry is not None:
        telemetry.stochastic_repair_selected += 1
    rng = random.Random(seed)
    missing = _missing_tasks(instance, partial, task_ids)
    _record_candidate_count(telemetry, len(missing))
    rng.shuffle(missing)
    try:
        return extend_solution(
            instance,
            partial,
            missing,
            randomize_options=True,
            rng=rng,
        )
    except ValueError:
        return partial


def target_first_repair(
    instance: V4Instance,
    partial: V4Solution,
    target_task_id: str,
    *,
    config_preferences: dict[str, tuple[str, ...]] | None = None,
    block_preferences: dict[str, tuple[str, ...]] | None = None,
    task_ids: set[str] | None = None,
    telemetry: SearchTelemetry | None = None,
) -> V4Solution:
    """Repair the intended failed target before its verified blocker bundle."""

    CompactModel(instance).validate(partial)
    if telemetry is not None:
        telemetry.target_first_repair_selected += 1
    missing = _missing_tasks(instance, partial, task_ids)
    _record_candidate_count(telemetry, len(missing))
    missing.sort(
        key=lambda task: (
            task.task_id != target_task_id,
            -task.weight,
            task.deadline_s,
            task.task_id,
        )
    )
    try:
        return extend_solution(
            instance,
            partial,
            missing,
            config_preferences=config_preferences,
            block_preferences=block_preferences,
        )
    except ValueError:
        return partial


def regret_2_repair(instance, partial, *, telemetry=None):
    return greedy_repair(instance, partial, telemetry=telemetry)


def regret_3_repair(instance, partial, *, telemetry=None):
    return stochastic_repair(instance, partial, telemetry=telemetry, seed=3)


def transition_merging_repair(instance, partial, *, telemetry=None):
    return greedy_repair(instance, partial, telemetry=telemetry)
