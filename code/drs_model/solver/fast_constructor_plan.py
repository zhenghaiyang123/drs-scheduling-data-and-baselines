"""Deadline-safe indexed constructor for an event-level MA-state plan.

Single-task columns do not pay an unconditional antenna setup.  User switching
is sequence-dependent and is enforced when columns are packed together: only
two consecutive services of different user satellites on the same physical
SA/MA antenna incur the declared switching time.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import time
from typing import Iterable, Mapping

from ..compact_model import CompactModel
from ..domain import MissionTask, ServiceBlock, V4Instance
from ..resource_rules import (
    continuity_configuration_key,
    is_ma_block,
    ma_capacity_limits,
    numeric_block_available_s,
    task_block_compatible,
)
from ..service_index import indexed_task_windows
from ..service_rules import EPS, event_preparation_by_assignment, terminal_id
from ..solution import ConfigAssignment, ContinuousService, V4Solution, VolumeService
from .configuration_plan import normalize_plan, ordered_events, plan_switches


_CONTINUOUS_START_LABEL_CAP = 8
_VOLUME_LABEL_BEAM_WIDTH = 12
_VOLUME_LABEL_EPISODE_CAP = 16


def prepare_plan_constructive_context(
    instance: V4Instance,
    configuration_plan: Mapping[str, str],
):
    """Precompute provider-plan structures reused by single-task jobs."""
    events = ordered_events(instance)
    if not events or not instance.configurations:
        return None
    antenna_id, library = next(iter(instance.configurations.items()))
    library = tuple(library)
    config_by_id = {config.config_id: config for config in library}
    plan = normalize_plan(instance, configuration_plan)
    assignments = tuple(
        ConfigAssignment(antenna_id, event.event_id, plan[event.event_id])
        for event in events
    )
    selected = {
        (antenna_id, event.event_id): plan[event.event_id]
        for event in events
    }
    prep_raw = event_preparation_by_assignment(instance, selected)
    preparation = {
        event.event_id: prep_raw.get((antenna_id, event.event_id), 0.0)
        for event in events
    }
    if any(value == float("inf") for value in preparation.values()):
        raise ValueError("configuration plan contains an illegal transition")
    return {
        "events": events,
        "antenna_id": antenna_id,
        "library": library,
        "config_by_id": config_by_id,
        "plan": plan,
        "assignments": assignments,
        "preparation": preparation,
        "block_cost": {
            (config.config_id, block.block_id): _block_cost(config, block)
            for config in library
            for block in config.service_blocks
        },
        "capacity_limits_by_block": {
            (config.config_id, block.block_id): ma_capacity_limits(config, block)
            for config in library
            for block in config.service_blocks
        },
        "terminal_by_task": {
            task.task_id: terminal_id(task) for task in instance.tasks
        },
        "configuration_switches": plan_switches(instance, plan),
    }


class _OverlayMap:
    """Small persistent map used by bounded speculative labels.

    A clone stores only keys changed in that branch. Accepted states are
    materialized, keeping lookup depth bounded by the label-search depth.
    """

    __slots__ = ("parent", "local", "default_factory")

    def __init__(self, parent, default_factory):
        self.parent = parent
        self.local = {}
        self.default_factory = default_factory

    def __getitem__(self, key):
        if key in self.local:
            return self.local[key]
        if isinstance(self.parent, _OverlayMap):
            return self.parent[key]
        return self.parent.get(key, self.default_factory())

    def __setitem__(self, key, value):
        self.local[key] = value

    def copy(self):
        return _OverlayMap(self, self.default_factory)

    def materialize(self):
        chain = []
        current = self
        while isinstance(current, _OverlayMap):
            chain.append(current.local)
            current = current.parent
        result = defaultdict(self.default_factory, current)
        for delta in reversed(chain):
            result.update(delta)
        return result

    def values(self):
        return self.materialize().values()


def configure_label_limits(
    *,
    continuous_start_cap: int = 8,
    volume_beam_width: int = 12,
    volume_episode_cap: int = 16,
) -> None:
    """Set bounded-label limits for controlled sensitivity experiments."""
    global _CONTINUOUS_START_LABEL_CAP
    global _VOLUME_LABEL_BEAM_WIDTH
    global _VOLUME_LABEL_EPISODE_CAP
    _CONTINUOUS_START_LABEL_CAP = max(1, int(continuous_start_cap))
    _VOLUME_LABEL_BEAM_WIDTH = max(1, int(volume_beam_width))
    _VOLUME_LABEL_EPISODE_CAP = max(1, int(volume_episode_cap))


def configure_label_budget(label_budget: int = 12) -> None:
    """Use one public budget for every bounded task-label frontier."""
    budget = max(1, int(label_budget))
    configure_label_limits(
        continuous_start_cap=budget,
        volume_beam_width=budget,
        volume_episode_cap=budget,
    )


@dataclass
class _Usage:
    block_time: dict[tuple[str, str], float]
    beam_time: dict[str, float]
    correlator_time: dict[str, float]
    ma_volume: dict[str, float]
    terminal_time: dict[tuple[str, str], float]
    grid_time: dict[tuple[str, str, str], float]
    sa_setup_time: dict[tuple[str, str], float]
    sa_episode_count: dict[str, int]

    @classmethod
    def empty(cls):
        return cls(
            defaultdict(float),
            defaultdict(float),
            defaultdict(float),
            defaultdict(float),
            defaultdict(float),
            defaultdict(float),
            defaultdict(float),
            defaultdict(int),
        )

    def clone(self):
        return _Usage(
            _OverlayMap(self.block_time, float),
            _OverlayMap(self.beam_time, float),
            _OverlayMap(self.correlator_time, float),
            _OverlayMap(self.ma_volume, float),
            _OverlayMap(self.terminal_time, float),
            _OverlayMap(self.grid_time, float),
            _OverlayMap(self.sa_setup_time, float),
            _OverlayMap(self.sa_episode_count, int),
        )

    def materialize(self):
        def flatten(mapping, factory):
            if isinstance(mapping, _OverlayMap):
                return mapping.materialize()
            return defaultdict(factory, mapping)

        return _Usage(
            flatten(self.block_time, float),
            flatten(self.beam_time, float),
            flatten(self.correlator_time, float),
            flatten(self.ma_volume, float),
            flatten(self.terminal_time, float),
            flatten(self.grid_time, float),
            flatten(self.sa_setup_time, float),
            flatten(self.sa_episode_count, int),
        )


def _expired(deadline):
    return deadline is not None and time.perf_counter() >= deadline


def _cap(
    event,
    window,
    config,
    block,
    usage,
    task,
    effective_rate,
    prep,
    *,
    capacity_limits=None,
    task_terminal=None,
):
    available = numeric_block_available_s(event.duration_s, prep, block)
    block_residual = (
        available
        - usage.block_time[(event.event_id, block.block_id)]
    )
    limits = [
        window.duration_s,
        block_residual,
        event.duration_s
        - usage.terminal_time[
            (
                task_terminal if task_terminal is not None else terminal_id(task),
                event.event_id,
            )
        ],
    ]
    if is_ma_block(block):
        key = event.event_id
        limits.extend(
            [
                (config.max_beams * available - usage.beam_time[key])
                / block.beam_load,
                (config.max_correlators * available - usage.correlator_time[key])
                / block.correlator_load,
                (config.aggregate_rate_mbps * available - usage.ma_volume[key])
                / max(effective_rate, EPS),
            ]
        )
        limits_for_block = (
            capacity_limits
            if capacity_limits is not None
            else ma_capacity_limits(config, block)
        )
        for dimension, identifier, load, capacity in limits_for_block:
            if load > EPS:
                limits.append(
                    (
                        capacity * available
                        - usage.grid_time[(dimension, event.event_id, identifier)]
                    )
                    / load
                )
    return max(0.0, min(limits))


def _reserve_sa_setup(usage: _Usage, event, block: ServiceBlock) -> bool:
    # Kept as a compatibility hook for the bounded label code.  A one-task
    # column has no different-user predecessor, so charging setup here would
    # systematically over-reserve SA time.  The pool-level switching oracle
    # handles the actual predecessor/successor relation.
    return True


def _add(
    usage,
    task,
    event,
    config,
    block,
    duration,
    volume,
    *,
    capacity_limits=None,
    task_terminal=None,
):
    usage.block_time[(event.event_id, block.block_id)] += duration
    usage.terminal_time[
        (
            task_terminal if task_terminal is not None else terminal_id(task),
            event.event_id,
        )
    ] += duration
    if is_ma_block(block):
        usage.beam_time[event.event_id] += block.beam_load * duration
        usage.correlator_time[event.event_id] += block.correlator_load * duration
        usage.ma_volume[event.event_id] += volume
        limits_for_block = (
            capacity_limits
            if capacity_limits is not None
            else ma_capacity_limits(config, block)
        )
        for dimension, identifier, load, _capacity in limits_for_block:
            usage.grid_time[(dimension, event.event_id, identifier)] += load * duration


def _episodes(options, allowed_gap):
    output, current, previous = [], [], None
    for option in sorted(
        options,
        key=lambda x: (x[1].start_s, x[1].end_s, x[0].event_id),
    ):
        window = option[1]
        if previous is not None and window.start_s > previous.end_s + allowed_gap + EPS:
            if current:
                output.append(tuple(current))
            current = []
        current.append(option)
        previous = window
    if current:
        output.append(tuple(current))
    return tuple(output)


def _residual_runs(
    options,
    usage,
    task,
    allowed_gap,
    preparation,
    *,
    capacity_limits_by_block=None,
    task_terminal=None,
):
    output, current, previous_event = [], [], None
    for option in sorted(options, key=lambda x: (x[0].start_s, x[1].start_s)):
        event, window, config, block, effective_rate = option
        cap = _cap(
            event,
            window,
            config,
            block,
            usage,
            task,
            effective_rate,
            preparation.get(event.event_id, 0.0),
            capacity_limits=(
                capacity_limits_by_block[(config.config_id, block.block_id)]
                if capacity_limits_by_block is not None
                else None
            ),
            task_terminal=task_terminal,
        )
        if cap <= EPS:
            continue
        if (
            previous_event is not None
            and event.start_s > previous_event.end_s + allowed_gap + EPS
        ):
            if current:
                output.append(tuple(current))
            current = []
        current.append(option)
        previous_event = event
    if current:
        output.append(tuple(current))
    return tuple(output)


def _block_cost(config, block: ServiceBlock) -> float:
    if not is_ma_block(block):
        return 0.0
    return (
        sum(
            load / max(capacity, EPS)
            for _dimension, _identifier, load, capacity in ma_capacity_limits(
                config, block
            )
        )
        + block.beam_load / max(config.max_beams, 1)
        + block.correlator_load / max(config.max_correlators, 1)
        + block.rate_mbps / max(config.aggregate_rate_mbps, EPS)
    )


def build_plan_constructive_solution(
    instance: V4Instance,
    tasks: Iterable[MissionTask],
    *,
    configuration_plan: Mapping[str, str],
    config_preferences: Mapping[str, tuple[str, ...]] | None = None,
    block_preferences: Mapping[str, tuple[str, ...]] | None = None,
    fragment_selection: str = "preference_first",
    internal_validate: bool = True,
    deadline_s: float | None = None,
    prepared_context=None,
) -> V4Solution:
    """Build a complete schedule under one predeclared event-level state plan."""

    if fragment_selection not in {
        "preference_first",
        "capacity_first",
        "setup_efficiency",
        "earliest_first",
        "latest_first",
    }:
        raise ValueError(
            f"unknown fragment selection strategy {fragment_selection!r}"
        )
    tasks = tuple(tasks)
    context = prepared_context or prepare_plan_constructive_context(
        instance, configuration_plan
    )
    if context is None:
        return V4Solution()
    events = context["events"]
    antenna_id = context["antenna_id"]
    library = context["library"]
    config_by_id = context["config_by_id"]
    block_cost = context["block_cost"]
    capacity_limits_by_block = context["capacity_limits_by_block"]
    terminal_by_task = context["terminal_by_task"]
    plan = context["plan"]
    assignments = context["assignments"]
    preparation = context["preparation"]

    usage = _Usage.empty()
    volume_services, continuous_services, completed = [], [], set()
    tasks_examined = 0
    deadline_hit = False

    for task in tasks:
        if _expired(deadline_s):
            deadline_hit = True
            break
        tasks_examined += 1
        preferred_configs = {
            value: rank
            for rank, value in enumerate(
                (config_preferences or {}).get(task.task_id, ())
            )
        }
        preferred_blocks = {
            value: rank
            for rank, value in enumerate(
                (block_preferences or {}).get(task.task_id, ())
            )
        }
        preferred_routes = {
            value: rank for rank, value in enumerate(task.preferred_route_ids)
        }
        task_terminal = terminal_by_task[task.task_id]
        compatible_blocks = {
            config.config_id: tuple(
                block
                for block in config.service_blocks
                if task_block_compatible(task, config, block)
                and block.rate_mbps + EPS >= task.minimum_rate_mbps
            )
            for config in library
        }
        options = []
        for index, (event, window) in enumerate(indexed_task_windows(instance, task)):
            if index % 32 == 0 and _expired(deadline_s):
                deadline_hit = True
                break
            config = config_by_id[plan[event.event_id]]
            for block in compatible_blocks[config.config_id]:
                effective_rate = block.rate_mbps * window.rate_factor
                if effective_rate + EPS < task.minimum_rate_mbps:
                    continue
                options.append((event, window, config, block, effective_rate))
        if deadline_hit:
            break

        grouped = defaultdict(list)
        for event, window, config, block, rate in options:
            grouped[
                (
                    window.route_id,
                    continuity_configuration_key(config.config_id, block),
                    block.block_id,
                )
            ].append((event, window, config, block, rate))

        if task.kind == "continuous":
            candidates = []
            for key, items in grouped.items():
                for episode in _episodes(items, task.max_gap_s):
                    for run in _residual_runs(
                        episode,
                        usage,
                        task,
                        task.max_gap_s,
                        preparation,
                        capacity_limits_by_block=capacity_limits_by_block,
                        task_terminal=task_terminal,
                    ):
                        caps = [
                            _cap(
                                event,
                                window,
                                config,
                                block,
                                usage,
                                task,
                                rate,
                                preparation[event.event_id],
                                capacity_limits=capacity_limits_by_block[
                                    (config.config_id, block.block_id)
                                ],
                                task_terminal=task_terminal,
                            )
                            for event, window, config, block, rate in run
                        ]
                        potential = sum(caps)
                        if potential <= EPS:
                            continue
                        candidates.append((potential, key, run))
            candidates.sort(
                key=lambda item: (
                    -item[0],
                    preferred_routes.get(item[1][0], len(preferred_routes)),
                    preferred_blocks.get(item[1][2], len(preferred_blocks)),
                    preferred_configs.get(
                        item[2][0][2].config_id, len(preferred_configs)
                    ),
                    block_cost[
                        (
                            item[2][0][2].config_id,
                            item[2][0][3].block_id,
                        )
                    ],
                    str(item[1]),
                )
            )
            chosen = None
            for _potential, _key, run in candidates:
                trial, services, remaining = (
                    usage.clone(),
                    [],
                    task.required_duration_s,
                )
                first_event, _first_window, _first_config, first_block, _first_rate = run[0]
                if not _reserve_sa_setup(trial, first_event, first_block):
                    continue
                for event, window, config, block, rate in run:
                    cap = _cap(
                        event,
                        window,
                        config,
                        block,
                        trial,
                        task,
                        rate,
                        preparation[event.event_id],
                        capacity_limits=capacity_limits_by_block[
                            (config.config_id, block.block_id)
                        ],
                        task_terminal=task_terminal,
                    )
                    if cap <= EPS:
                        break
                    duration = min(remaining, cap)
                    _add(
                        trial,
                        task,
                        event,
                        config,
                        block,
                        duration,
                        rate * duration,
                        capacity_limits=capacity_limits_by_block[
                            (config.config_id, block.block_id)
                        ],
                        task_terminal=task_terminal,
                    )
                    services.append(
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
                    remaining -= duration
                    if remaining <= EPS:
                        chosen = (trial, services)
                        break
                if chosen is not None:
                    break
            if chosen is not None:
                usage = chosen[0].materialize()
                continuous_services.extend(chosen[1])
                completed.add(task.task_id)
            continue

        episodes = []
        for key, items in grouped.items():
            for episode_index, episode in enumerate(_episodes(items, 0.0), start=1):
                potential = sum(item[1].duration_s * item[4] for item in episode)
                episodes.append((potential, key, episode_index, episode))
        def fragment_rank(item):
            potential, key, _episode_index, episode = item
            config, block = episode[0][2], episode[0][3]
            preference = (
                preferred_routes.get(key[0], len(preferred_routes)),
                preferred_blocks.get(key[2], len(preferred_blocks)),
                preferred_configs.get(
                    config.config_id, len(preferred_configs)
                ),
            )
            setup = 0.0
            if fragment_selection == "capacity_first":
                return (
                    -potential,
                    *preference,
                    block_cost[(config.config_id, block.block_id)],
                    str(key),
                )
            if fragment_selection == "setup_efficiency":
                return (
                    setup / max(potential, EPS),
                    -potential,
                    *preference,
                    block_cost[(config.config_id, block.block_id)],
                    str(key),
                )
            episode_start = min(item[1].start_s for item in episode)
            if fragment_selection == "earliest_first":
                return (
                    episode_start,
                    *preference,
                    block_cost[(config.config_id, block.block_id)],
                    -potential,
                    str(key),
                )
            if fragment_selection == "latest_first":
                return (
                    -episode_start,
                    *preference,
                    block_cost[(config.config_id, block.block_id)],
                    -potential,
                    str(key),
                )
            return (
                *preference,
                block_cost[(config.config_id, block.block_id)],
                -potential,
                str(key),
            )

        episodes.sort(key=fragment_rank)
        base_usage = usage.clone()
        trial, services = base_usage.clone(), []
        remaining, used_fragments = task.required_volume_mbit, 0
        for _potential, key, episode_index, episode in episodes:
            if remaining <= EPS or used_fragments >= task.max_fragments:
                break
            for run_index, run in enumerate(
                _residual_runs(
                    episode,
                    trial,
                    task,
                    0.0,
                    preparation,
                    capacity_limits_by_block=capacity_limits_by_block,
                    task_terminal=task_terminal,
                ),
                start=1,
            ):
                if remaining <= EPS or used_fragments >= task.max_fragments:
                    break
                fragment_usage, fragment_services, before = (
                    trial.clone(),
                    [],
                    remaining,
                )
                first_event, _first_window, _first_config, first_block, _first_rate = run[0]
                if not _reserve_sa_setup(fragment_usage, first_event, first_block):
                    continue
                fragment_id = (
                    f"{key[0] or 'route-free'}|{key[1]}|{key[2]}|"
                    f"episode:{episode_index}|run:{run_index}"
                )
                for event, window, config, block, rate in run:
                    cap = _cap(
                        event,
                        window,
                        config,
                        block,
                        fragment_usage,
                        task,
                        rate,
                        preparation[event.event_id],
                        capacity_limits=capacity_limits_by_block[
                            (config.config_id, block.block_id)
                        ],
                        task_terminal=task_terminal,
                    )
                    if cap <= EPS:
                        break
                    deliverable = min(remaining, cap * rate)
                    duration = deliverable / rate
                    _add(
                        fragment_usage,
                        task,
                        event,
                        config,
                        block,
                        duration,
                        deliverable,
                        capacity_limits=capacity_limits_by_block[
                            (config.config_id, block.block_id)
                        ],
                        task_terminal=task_terminal,
                    )
                    fragment_services.append(
                        VolumeService(
                            task.task_id,
                            antenna_id,
                            event.event_id,
                            config.config_id,
                            block.block_id,
                            duration,
                            deliverable,
                            window.route_id,
                            fragment_id,
                        )
                    )
                    remaining -= deliverable
                    if remaining <= EPS:
                        break
                if remaining < before - EPS:
                    trial = fragment_usage
                    services.extend(fragment_services)
                    used_fragments += 1
        # If the ranked greedy path spends the fragment budget without
        # completing the task, explore a small set of alternative episode
        # combinations.  Labels carry the exact residual resource usage, so
        # infeasible overlaps are removed during expansion rather than by a
        # post-hoc validator.  This is deliberately bounded: it is a fallback,
        # not an exponential subset enumeration.
        if remaining > EPS and task.max_fragments > 1:
            label_episodes = episodes[:_VOLUME_LABEL_EPISODE_CAP]
            labels = [(base_usage, [], task.required_volume_mbit, frozenset())]
            completed_label = None
            for depth in range(task.max_fragments):
                expanded_labels = []
                for label_usage, label_services, label_remaining, used in labels:
                    for episode_id, (_potential, key, episode_index, episode) in enumerate(label_episodes):
                        if episode_id in used:
                            continue
                        runs = _residual_runs(
                            episode,
                            label_usage,
                            task,
                            0.0,
                            preparation,
                            capacity_limits_by_block=capacity_limits_by_block,
                            task_terminal=task_terminal,
                        )
                        for run_index, run in enumerate(runs[:2], start=1):
                            next_usage = label_usage.clone()
                            first_event, _first_window, _first_config, first_block, _first_rate = run[0]
                            if not _reserve_sa_setup(next_usage, first_event, first_block):
                                continue
                            next_remaining = label_remaining
                            next_services = list(label_services)
                            fragment_id = (
                                f"{key[0] or 'route-free'}|{key[1]}|{key[2]}|"
                                f"label:{episode_index}|run:{run_index}"
                            )
                            for event, window, config, block, rate in run:
                                cap = _cap(
                                    event,
                                    window,
                                    config,
                                    block,
                                    next_usage,
                                    task,
                                    rate,
                                    preparation[event.event_id],
                                    capacity_limits=capacity_limits_by_block[
                                        (config.config_id, block.block_id)
                                    ],
                                    task_terminal=task_terminal,
                                )
                                if cap <= EPS:
                                    break
                                deliverable = min(next_remaining, cap * rate)
                                duration = deliverable / rate
                                _add(
                                    next_usage,
                                    task,
                                    event,
                                    config,
                                    block,
                                    duration,
                                    deliverable,
                                    capacity_limits=capacity_limits_by_block[
                                        (config.config_id, block.block_id)
                                    ],
                                    task_terminal=task_terminal,
                                )
                                next_services.append(
                                    VolumeService(
                                        task.task_id,
                                        antenna_id,
                                        event.event_id,
                                        config.config_id,
                                        block.block_id,
                                        duration,
                                        deliverable,
                                        window.route_id,
                                        fragment_id,
                                    )
                                )
                                next_remaining -= deliverable
                                if next_remaining <= EPS:
                                    break
                            if next_remaining >= label_remaining - EPS:
                                continue
                            candidate = (
                                next_usage,
                                next_services,
                                next_remaining,
                                used | {episode_id},
                            )
                            if next_remaining <= EPS:
                                completed_label = candidate
                                break
                            expanded_labels.append(candidate)
                        if completed_label is not None:
                            break
                    if completed_label is not None:
                        break
                if completed_label is not None:
                    break
                # Residual-demand dominance with a diversity key for the last
                # occupied event/block pattern.  At most 12 labels survive.
                unique = {}
                for candidate in expanded_labels:
                    candidate_services = candidate[1]
                    tail = tuple(
                        (service.event_id, service.block_id)
                        for service in candidate_services[-3:]
                    )
                    key = (round(candidate[2], 3), tail)
                    previous = unique.get(key)
                    if previous is None or len(candidate_services) < len(previous[1]):
                        unique[key] = candidate
                labels = sorted(
                    unique.values(),
                    key=lambda item: (item[2], len(item[1]), tuple(sorted(item[3]))),
                )[:_VOLUME_LABEL_BEAM_WIDTH]
                if not labels:
                    break
            if completed_label is not None:
                trial, services, remaining, _used = completed_label
        if remaining <= EPS:
            usage = trial.materialize()
            volume_services.extend(services)
            completed.add(task.task_id)

    result = V4Solution(
        configurations=assignments,
        volume_services=tuple(volume_services),
        continuous_services=tuple(continuous_services),
        completed_tasks=completed,
        metadata={
            "constructor": "indexed-event-configuration-plan",
            "construction_task_order_ids": [task.task_id for task in tasks],
            "configuration_plan": dict(plan),
            "configuration_switches": context["configuration_switches"],
            "fragment_selection": fragment_selection,
            "deadline_reached": deadline_hit or _expired(deadline_s),
            "tasks_examined": tasks_examined,
            "indexed_geometry": True,
            "sa_setup_model": "different-user sequence-dependent switching at column packing",
            "sa_setup_episode_count": int(sum(usage.sa_episode_count.values())),
            "sa_setup_reserved_s": float(sum(usage.sa_setup_time.values())),
        },
    )
    if internal_validate:
        CompactModel(instance).validate(result)
    return result
