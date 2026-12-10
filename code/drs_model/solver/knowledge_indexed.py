"""Deadline-aware task knowledge for the explicit MA grid.

Unlike the retired implementation, this module never scans the complete event
set for every task and every grid cell.  Positive task--route--event geometry is
indexed once; event competition is accumulated once; block/configuration
potentials reuse route summaries.
"""

from __future__ import annotations

from collections import OrderedDict, defaultdict
from dataclasses import dataclass
import math
import time
from threading import RLock

from ..domain import MissionTask, V4Instance
from ..resource_rules import (
    continuity_configuration_key,
    is_ma_block,
    task_block_compatible,
)
from ..service_index import indexed_windows_by_route
from ..service_rules import EPS


KNOWLEDGE_STRATEGIES = (
    "continuity_conflict",
    "opportunity_scarcity",
    "time_freedom",
    "value_density",
    "balanced_rank",
)


@dataclass(frozen=True)
class ServiceGroup:
    task_id: str
    route_id: str | None
    config_id: str
    block_id: str
    frequency_slice: str
    code_slot: str | None
    event_ids: tuple[str, ...]
    duration_potential_s: float
    volume_potential_mbit: float

    @property
    def potential(self) -> float:
        return self.volume_potential_mbit or self.duration_potential_s


@dataclass(frozen=True)
class TaskOpportunityProfile:
    task_id: str
    opportunity_count: int
    opportunity_load: float
    configuration_affinity: tuple[tuple[str, float], ...]
    block_affinity: tuple[tuple[str, float], ...]
    groups: tuple[ServiceGroup, ...]
    route_count: int = 0
    event_count: int = 0
    compatible_grid_cells: int = 0
    grid_scarcity: float = 0.0
    conflict_exposure: float = 0.0
    deadline_tightness: float = 0.0
    value_density: float = 0.0
    task_kind: str = ""
    time_freedom: float = 0.0
    profile_complete: bool = True

    @property
    def preferred_configurations(self) -> tuple[str, ...]:
        return tuple(
            config_id
            for config_id, _ in sorted(
                self.configuration_affinity,
                key=lambda item: (-item[1], item[0]),
            )
        )

    @property
    def preferred_blocks(self) -> tuple[str, ...]:
        return tuple(
            block_id
            for block_id, _ in sorted(
                self.block_affinity,
                key=lambda item: (-item[1], item[0]),
            )
        )

    @property
    def route_scarcity(self) -> float:
        return 1.0 / max(self.route_count, 1)


@dataclass
class _KnowledgeCacheEntry:
    tasks: tuple
    events: tuple
    routes: tuple
    configuration_tuples: tuple
    top_k: int
    profiles: dict[str, TaskOpportunityProfile]


_LOCK = RLock()
_CACHE: "OrderedDict[tuple, _KnowledgeCacheEntry]" = OrderedDict()
_MAX_CACHE = 8


def _signature(instance: V4Instance, top_k: int) -> tuple:
    libraries = tuple(instance.configurations.values())
    return (
        id(instance.tasks),
        id(instance.events),
        id(instance.routes),
        tuple(id(item) for item in libraries),
        int(top_k),
    )


def clear_knowledge_profile_caches() -> None:
    with _LOCK:
        _CACHE.clear()


def _demand(task: MissionTask) -> float:
    return (
        task.required_volume_mbit
        if task.kind == "volume"
        else task.required_duration_s
    )


def _deadline_tightness(task: MissionTask, max_rate: float) -> float:
    span = max(task.deadline_s - task.release_s, EPS)
    if task.kind == "continuous":
        return min(1.0, task.required_duration_s / span)
    if max_rate <= EPS:
        return 1.0
    return min(1.0, task.required_volume_mbit / (max_rate * span))


def _time_freedom(
    task: MissionTask,
    *,
    route_count: int,
    event_count: int,
    cell_count: int,
    deadline_tightness: float,
) -> float:
    """Return a dimensionless score where larger means easier to reschedule."""

    application_flexibility = {
        "fixed_slot": 0.0,
        "alternative_windows": 0.35,
        "sliding_window": 0.70,
        "flexible_time": 1.0,
        "unspecified": 0.50,
    }[task.application_mode]
    opportunity_flexibility = (
        math.log1p(route_count)
        + math.log1p(event_count)
        + math.log1p(cell_count)
    ) / 3.0
    slack = max(0.0, 1.0 - deadline_tightness)
    preference_restriction = (
        len(task.preferred_route_ids) + len(task.preferred_block_ids)
    )
    return (
        0.45 * opportunity_flexibility
        + 0.30 * slack
        + 0.25 * application_flexibility
    ) / (1.0 + task.adjustment_penalty + 0.25 * preference_restriction)


def _compatible_cells(instance: V4Instance, task: MissionTask):
    _, library = next(iter(instance.configurations.items()))
    output = []
    for config_index, config in enumerate(library):
        for block in config.service_blocks:
            if not is_ma_block(block) and config_index > 0:
                continue
            if not task_block_compatible(task, config, block):
                continue
            if block.rate_mbps + EPS < task.minimum_rate_mbps:
                continue
            output.append((config, block))
    return tuple(output)


def _fallback_profile(instance: V4Instance, task: MissionTask) -> TaskOpportunityProfile:
    cells = _compatible_cells(instance, task)
    configs: defaultdict[str, float] = defaultdict(float)
    blocks: defaultdict[str, float] = defaultdict(float)
    for config, block in cells:
        if is_ma_block(block):
            configs[config.config_id] += block.rate_mbps
        blocks[block.block_id] += block.rate_mbps
    config_total = sum(configs.values())
    block_total = sum(blocks.values())
    demand = _demand(task)
    max_rate = max((block.rate_mbps for _config, block in cells), default=0.0)
    deadline_tightness = _deadline_tightness(task, max_rate)
    cell_count = len(
        {
            (config.config_id, block.frequency_slice, block.code_slot)
            for config, block in cells
            if is_ma_block(block)
        }
    )
    return TaskOpportunityProfile(
        task_id=task.task_id,
        opportunity_count=0,
        opportunity_load=math.inf,
        configuration_affinity=tuple(
            (key, value / config_total if config_total > EPS else 0.0)
            for key, value in sorted(configs.items())
        ),
        block_affinity=tuple(
            (key, value / block_total if block_total > EPS else 0.0)
            for key, value in sorted(blocks.items())
        ),
        groups=(),
        compatible_grid_cells=cell_count,
        grid_scarcity=1.0 / max(len(cells), 1),
        deadline_tightness=deadline_tightness,
        value_density=task.weight / max(demand, EPS),
        task_kind=task.kind,
        time_freedom=_time_freedom(
            task,
            route_count=0,
            event_count=0,
            cell_count=cell_count,
            deadline_tightness=deadline_tightness,
        ),
        profile_complete=False,
    )


def _route_summaries(instance: V4Instance, task: MissionTask):
    summaries = []
    for route_id, pairs in indexed_windows_by_route(instance, task).items():
        duration = sum(window.duration_s for _event, window in pairs)
        factor_duration = sum(
            window.duration_s * window.rate_factor for _event, window in pairs
        )
        event_ids = tuple(dict.fromkeys(event.event_id for event, _window in pairs))
        if duration > EPS:
            summaries.append((route_id, duration, factor_duration, event_ids))
    return tuple(summaries)


def _build_groups(instance, task, summaries):
    groups = []
    cells = _compatible_cells(instance, task)
    for config, block in cells:
        for route_id, duration, factor_duration, event_ids in summaries:
            effective_volume = block.rate_mbps * factor_duration
            if effective_volume + EPS < task.minimum_rate_mbps * duration:
                continue
            groups.append(
                ServiceGroup(
                    task_id=task.task_id,
                    route_id=route_id,
                    config_id=continuity_configuration_key(config.config_id, block),
                    block_id=block.block_id,
                    frequency_slice=block.frequency_slice,
                    code_slot=block.code_slot,
                    event_ids=event_ids,
                    duration_potential_s=duration,
                    volume_potential_mbit=effective_volume,
                )
            )
    return tuple(groups)


def _profile_from_groups(
    instance,
    task,
    groups,
    event_competition,
    grid_competition,
    *,
    top_k,
):
    demand = _demand(task)
    if task.kind == "volume":
        potentials = [group.volume_potential_mbit for group in groups]
        envelope = sum(
            sorted(potentials, reverse=True)[: min(task.max_fragments, top_k)]
        )
    else:
        potentials = [group.duration_potential_s for group in groups]
        envelope = max(potentials, default=0.0)
    load = math.inf if envelope <= EPS else demand / envelope

    by_config: defaultdict[str, float] = defaultdict(float)
    by_block: defaultdict[str, float] = defaultdict(float)
    for group, potential in zip(groups, potentials):
        contribution = min(potential, demand)
        if group.config_id != "FIXED-SA":
            by_config[group.config_id] += contribution
        by_block[group.block_id] += contribution
    config_total = sum(by_config.values())
    block_total = sum(by_block.values())
    config_affinity = tuple(
        (key, value / config_total if config_total > EPS else 0.0)
        for key, value in sorted(by_config.items())
    )
    block_affinity = tuple(
        (key, value / block_total if block_total > EPS else 0.0)
        for key, value in sorted(by_block.items())
    )

    event_ids = {event_id for group in groups for event_id in group.event_ids}
    routes = {group.route_id for group in groups if group.route_id is not None}
    cells = {
        (group.config_id, group.frequency_slice, group.code_slot)
        for group in groups
        if group.config_id != "FIXED-SA"
    }
    conflict = (
        sum(max(0, event_competition.get(event_id, 1) - 1) for event_id in event_ids)
        / max(len(event_ids), 1)
        / max(len(instance.tasks) - 1, 1)
    )
    grid_pressure = (
        sum(max(0, grid_competition.get(cell, 1) - 1) for cell in cells)
        / max(len(cells), 1)
        / max(len(instance.tasks) - 1, 1)
    )
    max_rate = max(
        (
            group.volume_potential_mbit / max(group.duration_potential_s, EPS)
            for group in groups
        ),
        default=0.0,
    )
    deadline_tightness = _deadline_tightness(task, max_rate)
    return TaskOpportunityProfile(
        task_id=task.task_id,
        opportunity_count=len(groups),
        opportunity_load=load,
        configuration_affinity=config_affinity,
        block_affinity=block_affinity,
        groups=groups,
        route_count=len(routes),
        event_count=len(event_ids),
        compatible_grid_cells=len(cells),
        grid_scarcity=1.0 / max(len(cells), 1) + grid_pressure,
        conflict_exposure=conflict,
        deadline_tightness=deadline_tightness,
        value_density=task.weight / max(demand, EPS),
        task_kind=task.kind,
        time_freedom=_time_freedom(
            task,
            route_count=len(routes),
            event_count=len(event_ids),
            cell_count=len(cells),
            deadline_tightness=deadline_tightness,
        ),
        profile_complete=True,
    )


def build_knowledge_profiles(
    instance: V4Instance,
    *,
    top_k: int = 4,
    deadline_s: float | None = None,
) -> dict[str, TaskOpportunityProfile]:
    if top_k < 1:
        raise ValueError("top_k must be at least one")
    signature = _signature(instance, top_k)
    with _LOCK:
        cached = _CACHE.get(signature)
        if (
            cached is not None
            and cached.tasks is instance.tasks
            and cached.events is instance.events
            and cached.routes is instance.routes
            and cached.configuration_tuples == tuple(instance.configurations.values())
        ):
            _CACHE.move_to_end(signature)
            return cached.profiles

    groups_by_task = {}
    event_competition: defaultdict[str, int] = defaultdict(int)
    grid_competition: defaultdict[tuple[str, str, str | None], int] = defaultdict(int)
    complete = True
    for task in instance.tasks:
        if deadline_s is not None and time.perf_counter() >= deadline_s:
            complete = False
            break
        summaries = _route_summaries(instance, task)
        groups = _build_groups(instance, task, summaries)
        groups_by_task[task.task_id] = groups
        for event_id in {event_id for group in groups for event_id in group.event_ids}:
            event_competition[event_id] += 1
        for cell in {
            (group.config_id, group.frequency_slice, group.code_slot)
            for group in groups
        }:
            grid_competition[cell] += 1

    profiles = {}
    for task in instance.tasks:
        groups = groups_by_task.get(task.task_id)
        if groups is None:
            profiles[task.task_id] = _fallback_profile(instance, task)
        else:
            profiles[task.task_id] = _profile_from_groups(
                instance,
                task,
                groups,
                event_competition,
                grid_competition,
                top_k=top_k,
            )

    if complete:
        entry = _KnowledgeCacheEntry(
            instance.tasks,
            instance.events,
            instance.routes,
            tuple(instance.configurations.values()),
            top_k,
            profiles,
        )
        with _LOCK:
            _CACHE[signature] = entry
            _CACHE.move_to_end(signature)
            while len(_CACHE) > _MAX_CACHE:
                _CACHE.popitem(last=False)
    return profiles


def build_opportunity_profile(
    instance: V4Instance,
    task: MissionTask,
    *,
    top_k: int = 4,
) -> TaskOpportunityProfile:
    return build_knowledge_profiles(instance, top_k=top_k)[task.task_id]


def _finite(value: float, fallback: float = 1e12) -> float:
    return value if math.isfinite(value) else fallback


def _rank_map(tasks: tuple[MissionTask, ...], key) -> dict[str, int]:
    ordered = sorted(tasks, key=lambda task: (*key(task), task.task_id))
    return {task.task_id: rank for rank, task in enumerate(ordered)}


def knowledge_task_order(
    instance: V4Instance,
    profiles: dict[str, TaskOpportunityProfile],
    *,
    strategy: str = "balanced_rank",
) -> tuple[MissionTask, ...]:
    if strategy not in KNOWLEDGE_STRATEGIES:
        raise ValueError(f"unsupported knowledge strategy {strategy!r}")
    tasks = tuple(instance.tasks)
    if strategy == "continuity_conflict":
        key = lambda task: (
            task.kind != "continuous",
            -profiles[task.task_id].conflict_exposure,
            -profiles[task.task_id].grid_scarcity,
            -_finite(profiles[task.task_id].opportunity_load),
            -profiles[task.task_id].deadline_tightness,
            -profiles[task.task_id].value_density,
            task.deadline_s,
        )
        return tuple(sorted(tasks, key=lambda task: (*key(task), task.task_id)))
    if strategy == "opportunity_scarcity":
        key = lambda task: (
            -_finite(profiles[task.task_id].opportunity_load),
            -profiles[task.task_id].grid_scarcity,
            -profiles[task.task_id].route_scarcity,
            -profiles[task.task_id].conflict_exposure,
            -profiles[task.task_id].value_density,
            task.deadline_s,
        )
        return tuple(sorted(tasks, key=lambda task: (*key(task), task.task_id)))
    if strategy == "time_freedom":
        key = lambda task: (
            profiles[task.task_id].time_freedom,
            -profiles[task.task_id].value_density,
            -profiles[task.task_id].conflict_exposure,
            task.deadline_s,
        )
        return tuple(sorted(tasks, key=lambda task: (*key(task), task.task_id)))
    if strategy == "value_density":
        key = lambda task: (
            -profiles[task.task_id].value_density,
            -profiles[task.task_id].deadline_tightness,
            -profiles[task.task_id].grid_scarcity,
            -_finite(profiles[task.task_id].opportunity_load),
            task.deadline_s,
        )
        return tuple(sorted(tasks, key=lambda task: (*key(task), task.task_id)))
    ranks = (
        _rank_map(tasks, lambda task: (-profiles[task.task_id].value_density,)),
        _rank_map(
            tasks,
            lambda task: (-_finite(profiles[task.task_id].opportunity_load),),
        ),
        _rank_map(tasks, lambda task: (-profiles[task.task_id].grid_scarcity,)),
        _rank_map(tasks, lambda task: (-profiles[task.task_id].conflict_exposure,)),
        _rank_map(tasks, lambda task: (-profiles[task.task_id].deadline_tightness,)),
    )
    return tuple(
        sorted(
            tasks,
            key=lambda task: (
                sum(rank[task.task_id] for rank in ranks),
                task.kind != "continuous",
                task.deadline_s,
                task.task_id,
            ),
        )
    )
