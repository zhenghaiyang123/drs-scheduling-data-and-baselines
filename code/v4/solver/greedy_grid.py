"""Transactional insertion and repair under explicit MA grid capacities."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
import random
import time
from typing import Iterable, Mapping

from ..compact_model import CompactModel
from ..domain import MissionTask, V4Instance
from ..resource_rules import (
    continuity_configuration_key,
    is_ma_block,
    ma_capacity_limits,
    numeric_block_available_s,
    task_block_compatible,
)
from ..service_rules import EPS, event_preparation_by_assignment, service_windows, terminal_id
from ..solution import ConfigAssignment, ContinuousService, V4Solution, VolumeService
from .telemetry import SearchTelemetry


@dataclass
class _Usage:
    block_time: dict[tuple[str, str, str], float]
    beam_time: dict[tuple[str, str], float]
    correlator_time: dict[tuple[str, str], float]
    transmitted_mbit: dict[tuple[str, str], float]
    terminal_time: dict[tuple[str, str], float]
    grid_time: dict[tuple[str, str, str, str], float]

    @classmethod
    def empty(cls) -> "_Usage":
        return cls(
            defaultdict(float),
            defaultdict(float),
            defaultdict(float),
            defaultdict(float),
            defaultdict(float),
            defaultdict(float),
        )

    def clone(self) -> "_Usage":
        return _Usage(
            defaultdict(float, self.block_time),
            defaultdict(float, self.beam_time),
            defaultdict(float, self.correlator_time),
            defaultdict(float, self.transmitted_mbit),
            defaultdict(float, self.terminal_time),
            defaultdict(float, self.grid_time),
        )


def _maps(instance: V4Instance):
    antenna_id, library = next(iter(instance.configurations.items()))
    events = sorted(instance.events, key=lambda item: item.start_s)
    return (
        antenna_id,
        library,
        events,
        {event.event_id: event for event in events},
        {config.config_id: config for config in library},
    )


def _selected_map(antenna_id: str, assignments: dict[str, str]):
    return {
        (antenna_id, event_id): config_id
        for event_id, config_id in assignments.items()
    }


def _label_volume_fragments(services, event_by_id, config_by_id):
    grouped = defaultdict(list)
    for index, service in enumerate(services):
        config = config_by_id[service.config_id]
        block = next(
            item for item in config.service_blocks if item.block_id == service.block_id
        )
        grouped[
            (
                service.route_id,
                continuity_configuration_key(service.config_id, block),
                service.block_id,
            )
        ].append((event_by_id[service.event_id], index))
    labeled = list(services)
    for group_key, nodes in grouped.items():
        episode = 0
        previous_event = None
        for event, index in sorted(nodes, key=lambda item: item[0].start_s):
            if (
                previous_event is None
                or event.start_s > previous_event.end_s + EPS
            ):
                episode += 1
            labeled[index] = replace(
                labeled[index],
                fragment_id=(
                    f"{group_key[0] or 'route-free'}|{group_key[1]}|"
                    f"{group_key[2]}|episode:{episode}"
                ),
            )
            previous_event = event
    return labeled


def _state_feasible(
    instance, antenna_id, assignments, usage, event_by_id, config_by_id
) -> bool:
    preparation = event_preparation_by_assignment(
        instance, _selected_map(antenna_id, assignments)
    )
    for event_id, config_id in assignments.items():
        event = event_by_id[event_id]
        config = config_by_id[config_id]
        prep = preparation.get((antenna_id, event_id), 0.0)
        if prep == float("inf"):
            return False
        ma_available = max(0.0, event.duration_s - prep)
        for block in config.service_blocks:
            available = numeric_block_available_s(event.duration_s, prep, block)
            if (
                usage.block_time[(event_id, config_id, block.block_id)]
                > available + EPS
            ):
                return False
        key = (event_id, config_id)
        if usage.beam_time[key] > config.max_beams * ma_available + EPS:
            return False
        if usage.correlator_time[key] > config.max_correlators * ma_available + EPS:
            return False
        if usage.transmitted_mbit[key] > config.aggregate_rate_mbps * ma_available + EPS:
            return False
        for frequency, capacity in config.frequency_capacities.items():
            if (
                usage.grid_time[("frequency", event_id, config_id, frequency)]
                > capacity * ma_available + EPS
            ):
                return False
        for code, capacity in config.code_capacities.items():
            if (
                usage.grid_time[("code", event_id, config_id, code)]
                > capacity * ma_available + EPS
            ):
                return False
        for group, capacity in config.interference_capacities.items():
            if (
                usage.grid_time[("interference", event_id, config_id, group)]
                > capacity * ma_available + EPS
            ):
                return False
    for (_terminal, event_id), load in usage.terminal_time.items():
        if load > event_by_id[event_id].duration_s + EPS:
            return False
    events = sorted(event_by_id.values(), key=lambda item: item.start_s)
    idx = 0
    while idx < len(events):
        config_id = assignments.get(events[idx].event_id)
        if config_id is None:
            idx += 1
            continue
        first_idx = idx
        while (
            idx + 1 < len(events)
            and assignments.get(events[idx + 1].event_id) == config_id
        ):
            idx += 1
        config = config_by_id[config_id]
        usable_episode = sum(
            events[pos].duration_s
            - preparation.get((antenna_id, events[pos].event_id), 0.0)
            for pos in range(first_idx, idx + 1)
        )
        if usable_episode + EPS < config.minimum_dwell_s:
            return False
        idx += 1
    return True


def _assign_with_dwell(
    instance, antenna_id, assignments, event, config, events
):
    trial = dict(assignments)
    locked = trial.get(event.event_id)
    if locked is not None and locked != config.config_id:
        return None
    trial[event.event_id] = config.config_id
    event_index = {item.event_id: idx for idx, item in enumerate(events)}
    center = event_index[event.event_id]
    while True:
        left = center
        while left > 0 and trial.get(events[left - 1].event_id) == config.config_id:
            left -= 1
        right = center
        while (
            right + 1 < len(events)
            and trial.get(events[right + 1].event_id) == config.config_id
        ):
            right += 1
        preparation = event_preparation_by_assignment(
            instance, _selected_map(antenna_id, trial)
        )
        usable = sum(
            events[pos].duration_s
            - preparation.get((antenna_id, events[pos].event_id), 0.0)
            for pos in range(left, right + 1)
        )
        if usable + EPS >= config.minimum_dwell_s:
            return trial
        candidates = []
        if right + 1 < len(events):
            neighbor = events[right + 1]
            if trial.get(neighbor.event_id) in (None, config.config_id):
                candidates.append((0, neighbor))
        if left > 0:
            neighbor = events[left - 1]
            if trial.get(neighbor.event_id) in (None, config.config_id):
                candidates.append((1, neighbor))
        if not candidates:
            return None
        _, neighbor = min(candidates, key=lambda item: item[0])
        trial[neighbor.event_id] = config.config_id


def _max_duration(
    instance,
    antenna_id,
    assignments,
    usage,
    task,
    event,
    config,
    block,
    window_duration,
    effective_rate,
    event_by_id,
    config_by_id,
) -> float:
    events = sorted(event_by_id.values(), key=lambda item: item.start_s)
    trial_assignments = _assign_with_dwell(
        instance, antenna_id, assignments, event, config, events
    )
    if trial_assignments is None:
        return 0.0
    if not _state_feasible(
        instance,
        antenna_id,
        trial_assignments,
        usage,
        event_by_id,
        config_by_id,
    ):
        return 0.0
    preparation = event_preparation_by_assignment(
        instance, _selected_map(antenna_id, trial_assignments)
    )
    prep = preparation.get((antenna_id, event.event_id), 0.0)
    available = numeric_block_available_s(event.duration_s, prep, block)
    key = (event.event_id, config.config_id)
    limits = [
        window_duration,
        available
        - usage.block_time[(event.event_id, config.config_id, block.block_id)],
        event.duration_s
        - usage.terminal_time[(terminal_id(task), event.event_id)],
    ]
    if is_ma_block(block):
        limits.extend(
            (
                (config.max_beams * available - usage.beam_time[key])
                / block.beam_load,
                (config.max_correlators * available - usage.correlator_time[key])
                / block.correlator_load,
                (
                    config.aggregate_rate_mbps * available
                    - usage.transmitted_mbit[key]
                )
                / max(effective_rate, EPS),
            )
        )
        for dimension, identifier, load, capacity in ma_capacity_limits(config, block):
            if load > EPS:
                limits.append(
                    (
                        capacity * available
                        - usage.grid_time[
                            (dimension, event.event_id, config.config_id, identifier)
                        ]
                    )
                    / load
                )
    return max(0.0, min(limits))


def _add_usage(
    usage, task, event_id, config, block, duration, transmitted_mbit
) -> None:
    usage.block_time[(event_id, config.config_id, block.block_id)] += duration
    key = (event_id, config.config_id)
    if is_ma_block(block):
        usage.beam_time[key] += block.beam_load * duration
        usage.correlator_time[key] += block.correlator_load * duration
        usage.transmitted_mbit[key] += transmitted_mbit
        for dimension, identifier, load, _capacity in ma_capacity_limits(config, block):
            usage.grid_time[(dimension, event_id, config.config_id, identifier)] += (
                load * duration
            )
    usage.terminal_time[(terminal_id(task), event_id)] += duration


def _initial_state(instance: V4Instance, partial: V4Solution):
    antenna_id, library, events, event_by_id, config_by_id = _maps(instance)
    task_by_id = {task.task_id: task for task in instance.tasks}
    assignments = {
        item.event_id: item.config_id for item in partial.configurations
    }
    usage = _Usage.empty()
    for service in partial.volume_services:
        task = task_by_id[service.task_id]
        config = config_by_id[service.config_id]
        block = next(
            item for item in config.service_blocks if item.block_id == service.block_id
        )
        _add_usage(
            usage,
            task,
            service.event_id,
            config,
            block,
            service.duration_s,
            service.volume_mbit,
        )
    for service in partial.continuous_services:
        task = task_by_id[service.task_id]
        event = event_by_id[service.event_id]
        config = config_by_id[service.config_id]
        block = next(
            item for item in config.service_blocks if item.block_id == service.block_id
        )
        windows = [
            window
            for window in service_windows(instance, task, event)
            if window.route_id == service.route_id
        ]
        effective_rate = block.rate_mbps * (
            max(windows, key=lambda item: item.duration_s).rate_factor
            if windows
            else 1.0
        )
        _add_usage(
            usage,
            task,
            service.event_id,
            config,
            block,
            service.duration_s,
            effective_rate * service.duration_s,
        )
    return (
        antenna_id,
        library,
        events,
        event_by_id,
        config_by_id,
        assignments,
        usage,
    )


def _block_rank(block_preferences, task_id: str):
    return {
        block_id: rank
        for rank, block_id in enumerate(
            (block_preferences or {}).get(task_id, ())
        )
    }


def extend_solution(
    instance: V4Instance,
    partial: V4Solution,
    tasks: Iterable[MissionTask],
    *,
    randomize_options: bool = False,
    rng: random.Random | None = None,
    config_preferences: Mapping[str, tuple[str, ...]] | None = None,
    block_preferences: Mapping[str, tuple[str, ...]] | None = None,
) -> V4Solution:
    """Insert complete tasks transactionally under all grid constraints."""

    CompactModel(instance).validate(partial)
    rng = rng or random.Random(0)
    (
        antenna_id,
        library,
        events,
        event_by_id,
        config_by_id,
        assignments,
        usage,
    ) = _initial_state(instance, partial)
    volume_services = list(partial.volume_services)
    continuous_services = list(partial.continuous_services)
    completed = set(partial.completed_tasks)

    for task in tasks:
        if task.task_id in completed:
            continue
        preferred_configs = {
            config_id: rank
            for rank, config_id in enumerate(
                (config_preferences or {}).get(task.task_id, ())
            )
        }
        preferred_blocks = _block_rank(block_preferences, task.task_id)
        default_config_rank = len(preferred_configs)
        default_block_rank = len(preferred_blocks)

        if task.kind == "continuous":
            option_groups = defaultdict(list)
            for event in events:
                for window in service_windows(instance, task, event):
                    for config in library:
                        for block in config.service_blocks:
                            if not task_block_compatible(task, config, block):
                                continue
                            effective_rate = block.rate_mbps * window.rate_factor
                            if effective_rate + EPS < task.minimum_rate_mbps:
                                continue
                            option_groups[
                                (
                                    window.route_id,
                                    continuity_configuration_key(
                                        config.config_id, block
                                    ),
                                    block.block_id,
                                )
                            ].append(
                                (event, window, config, block, effective_rate)
                            )
            groups = list(option_groups.values())
            if randomize_options:
                rng.shuffle(groups)
            else:
                groups.sort(
                    key=lambda group: (
                        preferred_blocks.get(
                            group[0][3].block_id, default_block_rank
                        ),
                        preferred_configs.get(
                            group[0][2].config_id, default_config_rank
                        ),
                        -group[0][4],
                        group[0][2].minimum_dwell_s,
                        group[0][2].config_id,
                        group[0][3].block_id,
                    )
                )
            chosen_chain = None
            for group in groups:
                ordered = sorted(group, key=lambda item: item[0].start_s)
                for start in range(len(ordered)):
                    trial_assignments = dict(assignments)
                    trial_usage = usage.clone()
                    trial_services = []
                    remaining_duration = task.required_duration_s
                    previous_window = None
                    for event, window, config, block, effective_rate in ordered[start:]:
                        if (
                            previous_window is not None
                            and window.start_s
                            > previous_window.end_s + task.max_gap_s + EPS
                        ):
                            break
                        cap = _max_duration(
                            instance,
                            antenna_id,
                            trial_assignments,
                            trial_usage,
                            task,
                            event,
                            config,
                            block,
                            window.duration_s,
                            effective_rate,
                            event_by_id,
                            config_by_id,
                        )
                        duration = min(remaining_duration, cap)
                        if duration <= EPS:
                            break
                        candidate_assignments = _assign_with_dwell(
                            instance,
                            antenna_id,
                            trial_assignments,
                            event,
                            config,
                            events,
                        )
                        if candidate_assignments is None:
                            break
                        candidate_usage = trial_usage.clone()
                        _add_usage(
                            candidate_usage,
                            task,
                            event.event_id,
                            config,
                            block,
                            duration,
                            effective_rate * duration,
                        )
                        trial_assignments = candidate_assignments
                        trial_usage = candidate_usage
                        trial_services.append(
                            ContinuousService(
                                task.task_id,
                                antenna_id,
                                event.event_id,
                                config.config_id,
                                block.block_id,
                                duration,
                                window.route_id,
                                0,
                            )
                        )
                        remaining_duration -= duration
                        previous_window = window
                        if remaining_duration <= EPS:
                            chosen_chain = (
                                trial_assignments,
                                trial_usage,
                                trial_services,
                            )
                            break
                    if chosen_chain is not None:
                        break
                if chosen_chain is not None:
                    break
            if chosen_chain is None:
                continue
            assignments, usage = chosen_chain[0], chosen_chain[1]
            continuous_services.extend(chosen_chain[2])
            completed.add(task.task_id)
            continue

        remaining = task.required_volume_mbit
        trial_assignments = dict(assignments)
        trial_usage = usage.clone()
        trial_services: list[VolumeService] = []
        options = []
        for event in events:
            for window in service_windows(instance, task, event):
                for config in library:
                    for block in config.service_blocks:
                        if not task_block_compatible(task, config, block):
                            continue
                        effective_rate = block.rate_mbps * window.rate_factor
                        if effective_rate + EPS >= task.minimum_rate_mbps:
                            options.append(
                                (event, window, config, block, effective_rate)
                            )
        if randomize_options:
            rng.shuffle(options)
        else:
            options.sort(
                key=lambda item: (
                    preferred_blocks.get(item[3].block_id, default_block_rank),
                    preferred_configs.get(item[2].config_id, default_config_rank),
                    -item[4],
                    item[0].end_s,
                    item[2].minimum_dwell_s,
                    item[2].config_id,
                    item[3].block_id,
                )
            )
        for event, window, config, block, effective_rate in options:
            if remaining <= EPS:
                break
            cap = _max_duration(
                instance,
                antenna_id,
                trial_assignments,
                trial_usage,
                task,
                event,
                config,
                block,
                window.duration_s,
                effective_rate,
                event_by_id,
                config_by_id,
            )
            deliverable = min(remaining, cap * effective_rate)
            if deliverable <= EPS:
                continue
            duration = deliverable / effective_rate
            candidate_assignments = _assign_with_dwell(
                instance,
                antenna_id,
                trial_assignments,
                event,
                config,
                events,
            )
            if candidate_assignments is None:
                continue
            candidate_usage = trial_usage.clone()
            _add_usage(
                candidate_usage,
                task,
                event.event_id,
                config,
                block,
                duration,
                deliverable,
            )
            candidate_services = trial_services + [
                VolumeService(
                    task.task_id,
                    antenna_id,
                    event.event_id,
                    config.config_id,
                    block.block_id,
                    duration,
                    deliverable,
                    window.route_id,
                    None,
                )
            ]
            candidate_services = _label_volume_fragments(
                candidate_services, event_by_id, config_by_id
            )
            if len({service.fragment_id for service in candidate_services}) > task.max_fragments:
                continue
            trial_assignments = candidate_assignments
            trial_usage = candidate_usage
            trial_services = candidate_services
            remaining -= deliverable
        if remaining <= EPS:
            assignments, usage = trial_assignments, trial_usage
            volume_services.extend(trial_services)
            completed.add(task.task_id)

    result = V4Solution(
        configurations=tuple(
            ConfigAssignment(antenna_id, event_id, config_id)
            for event_id, config_id in sorted(assignments.items())
        ),
        volume_services=tuple(volume_services),
        continuous_services=tuple(continuous_services),
        completed_tasks=completed,
        metadata=dict(partial.metadata),
    )
    CompactModel(instance).validate(result)
    return result


def build_knowledge_solution(
    instance: V4Instance,
    *,
    telemetry: SearchTelemetry | None = None,
    top_k: int = 4,
    profiles=None,
) -> V4Solution:
    from .knowledge import build_knowledge_profiles, knowledge_task_order

    profile_started = time.perf_counter()
    profiles = profiles or build_knowledge_profiles(instance, top_k=top_k)
    profile_time = time.perf_counter() - profile_started
    config_preferences = {
        task_id: profile.preferred_configurations
        for task_id, profile in profiles.items()
    }
    block_preferences = {
        task_id: profile.preferred_blocks
        for task_id, profile in profiles.items()
        if hasattr(profile, "preferred_blocks")
    }
    try:
        solution = extend_solution(
            instance,
            V4Solution(),
            knowledge_task_order(instance, profiles),
            config_preferences=config_preferences,
            block_preferences=block_preferences,
        )
    except ValueError:
        solution = V4Solution()
    solution.metadata.update(
        {
            "stage_1": "knowledge_opportunity_profile",
            "knowledge_top_k": top_k,
            "profile_count": len(profiles),
        }
    )
    if telemetry is not None:
        telemetry.stage1_profile_time_s += profile_time
        telemetry.stage1_completed_tasks = len(solution.completed_tasks)
    return solution
