"""Communication-specific destroy operators with task-complete removal."""

from __future__ import annotations

from dataclasses import replace

from ..compact_model import CompactModel
from ..solution import V4Solution
from .telemetry import SearchTelemetry


def _clear_stale_configs(solution: V4Solution) -> V4Solution:
    used_events = {item.event_id for item in solution.volume_services}
    used_events.update(item.event_id for item in solution.continuous_services)
    return replace(
        solution,
        configurations=tuple(
            item
            for item in solution.configurations
            if item.event_id in used_events
        ),
    )


def destroy_tasks(
    solution: V4Solution,
    task_ids: set[str],
    *,
    instance=None,
    clear_stale: bool = False,
    telemetry: SearchTelemetry | None = None,
    counter: str = "configuration_destroy_selected",
) -> V4Solution:
    if telemetry is not None:
        setattr(telemetry, counter, getattr(telemetry, counter) + 1)
    partial = replace(
        solution,
        volume_services=tuple(
            item for item in solution.volume_services if item.task_id not in task_ids
        ),
        continuous_services=tuple(
            item
            for item in solution.continuous_services
            if item.task_id not in task_ids
        ),
        completed_tasks=set(solution.completed_tasks) - task_ids,
    )
    if not clear_stale:
        return partial
    cleaned = _clear_stale_configs(partial)
    if instance is None:
        return cleaned
    try:
        CompactModel(instance).validate(cleaned)
    except ValueError:
        return partial
    return cleaned


def destroy_random(solution, task_ids, *, telemetry=None):
    return destroy_tasks(solution, task_ids, telemetry=telemetry)


def destroy_low_efficiency(solution, task_ids, *, telemetry=None):
    return destroy_tasks(solution, task_ids, telemetry=telemetry)


def destroy_transition_hotspot(solution, task_ids, *, telemetry=None):
    return destroy_tasks(
        solution,
        task_ids,
        telemetry=telemetry,
        counter="transition_destroy_selected",
    )


def destroy_target_completion(solution, task_ids, *, telemetry=None):
    return destroy_tasks(solution, task_ids, telemetry=telemetry)


def destroy_downstream_bottleneck(solution, task_ids, *, telemetry=None):
    return destroy_tasks(solution, task_ids, telemetry=telemetry)


def destroy_continuity_chain(solution, task_ids, *, telemetry=None):
    return destroy_tasks(solution, task_ids, telemetry=telemetry)


def destroy_configuration_episode(
    solution: V4Solution,
    config_id: str,
    *,
    event_id: str | None = None,
    event_order: tuple[str, ...] | None = None,
    instance=None,
    telemetry: SearchTelemetry | None = None,
) -> V4Solution:
    """Remove services in one maximal consecutive configuration episode."""

    episode_events: set[str] | None = None
    if event_id is not None and event_order:
        assignment = {
            item.event_id: item.config_id for item in solution.configurations
        }
        try:
            center = event_order.index(event_id)
        except ValueError:
            center = -1
        if center >= 0 and assignment.get(event_id) == config_id:
            left = center
            right = center
            while (
                left > 0
                and assignment.get(event_order[left - 1]) == config_id
            ):
                left -= 1
            while (
                right + 1 < len(event_order)
                and assignment.get(event_order[right + 1]) == config_id
            ):
                right += 1
            episode_events = set(event_order[left : right + 1])
    affected = {
        item.task_id
        for item in (*solution.volume_services, *solution.continuous_services)
        if item.config_id == config_id
        and (episode_events is None or item.event_id in episode_events)
    }
    return destroy_tasks(
        solution,
        affected,
        instance=instance,
        clear_stale=True,
        telemetry=telemetry,
    )


def destroy_code_frequency_conflict(
    solution: V4Solution,
    *,
    frequency_slice: str,
    block_frequency: dict[str, str],
    code_slot: str | None = None,
    block_code: dict[str, str | None] | None = None,
    telemetry: SearchTelemetry | None = None,
) -> V4Solution:
    """Remove all tasks occupying one congested frequency or grid cell."""

    block_code = block_code or {}
    affected = {
        item.task_id
        for item in (*solution.volume_services, *solution.continuous_services)
        if block_frequency.get(item.block_id) == frequency_slice
        and (code_slot is None or block_code.get(item.block_id) == code_slot)
    }
    return destroy_tasks(
        solution,
        affected,
        telemetry=telemetry,
        counter="code_frequency_destroy_selected",
    )
