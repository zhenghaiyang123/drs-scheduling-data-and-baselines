"""Shared feasibility rules used by heuristics, exact models, and validation."""

from __future__ import annotations

from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from threading import RLock
from typing import Iterable, Mapping

from .domain import EventInterval, MissionTask, RelayRoute, V4Instance
from .solution import ContinuousService, VolumeService

# Numerical tolerance used for feasibility comparisons.  Continuous service
# nodes use a separate floor so a MILP cannot activate an intermediate event
# with an epsilon-duration marker and thereby bridge a real tracking gap.
EPS = 1e-9
MIN_REAL_CONTINUOUS_SERVICE_S = 1e-3
# A positive service segment is an operational episode, not a numerical
# epsilon.  One second is the disclosed planning granularity used by the
# strict joint model; smaller pieces are rejected rather than used to bridge
# a window or fragmentation gap.
MIN_REAL_VOLUME_SERVICE_S = 1.0


@dataclass(frozen=True)
class ServiceWindow:
    route_id: str | None
    start_s: float
    end_s: float
    rate_factor: float = 1.0
    relay_id: str | None = None
    window_id: str | None = None
    path_kind: str = "relay_access"

    @property
    def duration_s(self) -> float:
        return max(0.0, self.end_s - self.start_s)


@dataclass
class _StaticServiceCache:
    """Read-only instance geometry shared by KDC candidates and repairs.

    Payload-policy variants preserve the task, event, and route tuples, so they
    can safely reuse this cache even when their configuration libraries differ.
    Only nonempty task/event intersections are memoized; empty intersections are
    cheap after task-level route indexing and are intentionally not retained.
    """

    tasks: tuple[MissionTask, ...]
    events: tuple[EventInterval, ...]
    routes: tuple[RelayRoute, ...]
    routes_required: bool
    routes_by_task: dict[str, tuple[RelayRoute, ...]]
    nonempty_windows: dict[tuple[str, str], tuple[ServiceWindow, ...]]


_CACHE_LOCK = RLock()
# Three publication groups may run concurrently.  Bounding the cache prevents
# old large instances from accumulating during the 4320-row suite.
_STATIC_CACHES: "OrderedDict[tuple[int, int, int, bool], _StaticServiceCache]" = OrderedDict()
_MAX_STATIC_CACHES = 4
_PREPARATION_CACHES = OrderedDict()
_MAX_PREPARATION_CACHES = 16


def _static_cache(instance: V4Instance) -> _StaticServiceCache:
    signature = (
        id(instance.tasks),
        id(instance.events),
        id(instance.routes),
        bool(instance.routes_required),
    )
    with _CACHE_LOCK:
        cached = _STATIC_CACHES.get(signature)
        if (
            cached is not None
            and cached.tasks is instance.tasks
            and cached.events is instance.events
            and cached.routes is instance.routes
            and cached.routes_required == instance.routes_required
        ):
            _STATIC_CACHES.move_to_end(signature)
            return cached

        indexed: defaultdict[str, list[RelayRoute]] = defaultdict(list)
        for route in instance.routes:
            indexed[route.task_id].append(route)
        routes_by_task = {
            task_id: tuple(
                sorted(
                    routes,
                    key=lambda item: (item.start_s, item.end_s, item.route_id),
                )
            )
            for task_id, routes in indexed.items()
        }
        cached = _StaticServiceCache(
            tasks=instance.tasks,
            events=instance.events,
            routes=instance.routes,
            routes_required=instance.routes_required,
            routes_by_task=routes_by_task,
            nonempty_windows={},
        )
        _STATIC_CACHES[signature] = cached
        _STATIC_CACHES.move_to_end(signature)
        while len(_STATIC_CACHES) > _MAX_STATIC_CACHES:
            _STATIC_CACHES.popitem(last=False)
        return cached


def clear_service_rule_caches() -> None:
    """Clear bounded static caches for deterministic memory-sensitive tests."""

    with _CACHE_LOCK:
        _STATIC_CACHES.clear()
        _PREPARATION_CACHES.clear()


def terminal_id(task: MissionTask) -> str:
    """Return the physical user-terminal key used by the single-link constraint."""

    return task.user_id.strip() or task.task_id


def service_windows(
    instance: V4Instance,
    task: MissionTask,
    event: EventInterval,
) -> tuple[ServiceWindow, ...]:
    base_start = max(event.start_s, task.release_s)
    base_end = min(event.end_s, task.deadline_s)
    if base_end <= base_start + EPS:
        return ()
    if not instance.routes:
        if instance.routes_required:
            return ()
        return (ServiceWindow(None, base_start, base_end, 1.0),)

    cache = _static_cache(instance)
    cache_key = (task.task_id, event.event_id)
    cached_windows = cache.nonempty_windows.get(cache_key)
    if cached_windows is not None:
        return cached_windows

    output: list[ServiceWindow] = []
    for route in cache.routes_by_task.get(task.task_id, ()):
        # Routes are ordered; these guards avoid needless clipping arithmetic.
        if route.end_s <= base_start + EPS:
            continue
        if route.start_s >= base_end - EPS:
            break
        start = max(base_start, route.start_s)
        end = min(base_end, route.end_s)
        if end > start + EPS:
            output.append(
                ServiceWindow(
                    route.route_id,
                    start,
                    end,
                    route.rate_factor,
                    route.relay_id,
                    route.window_id,
                    route.path_kind,
                )
            )
    if not output:
        return ()
    result = tuple(output)
    # Distinct KDC candidates and AVNS repairs reuse positive intersections.
    cache.nonempty_windows[cache_key] = result
    return result


def transition_preparation_s(
    instance: V4Instance,
    old_config: str | None,
    new_config: str | None,
) -> float | None:
    if old_config is None or new_config is None or old_config == new_config:
        return 0.0
    for transition in instance.transitions:
        if (
            transition.from_config == old_config
            and transition.to_config == new_config
        ):
            return transition.preparation_s
    return None


def event_preparation_by_assignment(
    instance: V4Instance,
    assignments,
) -> dict[tuple[str, str], float]:
    # Frozen provider plans are reused by hundreds of catalogue columns.  Key
    # the bounded cache by object identity while retaining strong references
    # in the value, which prevents Python id reuse from returning stale data.
    cache_key = (id(instance), id(assignments))
    with _CACHE_LOCK:
        cached = _PREPARATION_CACHES.get(cache_key)
        if (
            cached is not None
            and cached[0] is instance
            and cached[1] is assignments
        ):
            _PREPARATION_CACHES.move_to_end(cache_key)
            return cached[2]
    original_assignments = assignments
    if not isinstance(assignments, Mapping):
        assignments = {
            (item.antenna_id, item.event_id): item.config_id
            for item in assignments
        }
    events = sorted(instance.events, key=lambda item: item.start_s)
    preparation: dict[tuple[str, str], float] = {}
    for antenna_id in instance.configurations:
        idx = 0
        while idx < len(events):
            event = events[idx]
            current = assignments.get((antenna_id, event.event_id))
            if current is None:
                idx += 1
                continue
            previous = (
                assignments.get((antenna_id, events[idx - 1].event_id))
                if idx > 0
                else None
            )
            # A configuration entered from the planning-horizon initial
            # state or after an idle gap still needs the declared
            # idle-to-configuration preparation.  Treating ``None`` as a
            # zero-cost transition made the constructive/search path more
            # permissive than the strict joint validator and Gurobi model.
            if previous is None:
                prep = max(
                    (
                        float(item.preparation_s)
                        for item in instance.transitions
                        if item.to_config == current
                    ),
                    default=0.0,
                )
            else:
                prep = transition_preparation_s(instance, previous, current)
            if prep is None:
                preparation[(antenna_id, event.event_id)] = float("inf")
                idx += 1
                continue
            remaining = prep
            cursor = idx
            while (
                cursor < len(events)
                and assignments.get((antenna_id, events[cursor].event_id))
                == current
            ):
                consumed = min(events[cursor].duration_s, remaining)
                preparation[(antenna_id, events[cursor].event_id)] = consumed
                remaining -= consumed
                cursor += 1
            idx = cursor
    with _CACHE_LOCK:
        _PREPARATION_CACHES[cache_key] = (
            instance,
            original_assignments,
            preparation,
        )
        _PREPARATION_CACHES.move_to_end(cache_key)
        while len(_PREPARATION_CACHES) > _MAX_PREPARATION_CACHES:
            _PREPARATION_CACHES.popitem(last=False)
    return preparation


def completed_from_services(
    instance: V4Instance,
    volume_services: Iterable[VolumeService],
    continuous_services: Iterable[ContinuousService],
) -> set[str]:
    tasks = {task.task_id: task for task in instance.tasks}
    delivered: defaultdict[str, float] = defaultdict(float)
    duration: defaultdict[str, float] = defaultdict(float)
    fragments: defaultdict[str, set[str]] = defaultdict(set)
    continuous_chains: defaultdict[str, set[tuple]] = defaultdict(set)
    for service in volume_services:
        delivered[service.task_id] += service.volume_mbit
        fragments[service.task_id].add(
            service.fragment_id
            or service.route_id
            or f"event:{service.event_id}"
        )
    for service in continuous_services:
        duration[service.task_id] += service.duration_s
        continuous_chains[service.task_id].add(
            (
                service.chain_index,
                service.route_id,
                service.antenna_id,
                service.config_id,
                service.block_id,
            )
        )
    completed: set[str] = set()
    for task_id, task in tasks.items():
        if task.kind == "volume":
            if (
                len(fragments[task_id]) <= task.max_fragments
                and delivered[task_id] + EPS >= task.required_volume_mbit
            ):
                completed.add(task_id)
        elif (
            len(continuous_chains[task_id]) <= task.max_handovers + 1
            and duration[task_id] + EPS >= task.required_duration_s
        ):
            completed.add(task_id)
    return completed


def fragment_count(services: Iterable[VolumeService], task_id: str) -> int:
    return len(
        {
            service.fragment_id
            or service.route_id
            or f"event:{service.event_id}"
            for service in services
            if service.task_id == task_id
        }
    )
