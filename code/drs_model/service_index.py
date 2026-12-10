"""Indexed task--event service geometry for scalable scheduling search.

The event grid contains boundaries induced by every task.  Scanning every event
for every task therefore creates an avoidable O(|T||E|) loop.  This module
intersects each task's own routes with the sorted event grid by binary search and
caches only positive intersections.  The feasible set is unchanged.
"""

from __future__ import annotations

from bisect import bisect_right
from collections import OrderedDict, defaultdict
from dataclasses import dataclass
from threading import RLock

from .domain import EventInterval, MissionTask, RelayRoute, V4Instance
from .service_rules import EPS, ServiceWindow


@dataclass
class _IndexedGeometry:
    tasks: tuple[MissionTask, ...]
    events: tuple[EventInterval, ...]
    routes: tuple[RelayRoute, ...]
    routes_required: bool
    ordered_events: tuple[EventInterval, ...]
    event_end_times: tuple[float, ...]
    routes_by_task: dict[str, tuple[RelayRoute, ...]]
    windows_by_task: dict[
        str, tuple[tuple[EventInterval, ServiceWindow], ...]
    ]


_LOCK = RLock()
_CACHES: "OrderedDict[tuple[int, int, int, bool], _IndexedGeometry]" = OrderedDict()
_MAX_CACHES = 8


def _geometry(instance: V4Instance) -> _IndexedGeometry:
    signature = (
        id(instance.tasks),
        id(instance.events),
        id(instance.routes),
        bool(instance.routes_required),
    )
    with _LOCK:
        cached = _CACHES.get(signature)
        if (
            cached is not None
            and cached.tasks is instance.tasks
            and cached.events is instance.events
            and cached.routes is instance.routes
            and cached.routes_required == instance.routes_required
        ):
            _CACHES.move_to_end(signature)
            return cached

        ordered_events = tuple(
            sorted(instance.events, key=lambda item: (item.start_s, item.end_s, item.event_id))
        )
        indexed: defaultdict[str, list[RelayRoute]] = defaultdict(list)
        for route in instance.routes:
            indexed[route.task_id].append(route)
        routes_by_task = {
            task_id: tuple(
                sorted(items, key=lambda item: (item.start_s, item.end_s, item.route_id))
            )
            for task_id, items in indexed.items()
        }
        cached = _IndexedGeometry(
            tasks=instance.tasks,
            events=instance.events,
            routes=instance.routes,
            routes_required=instance.routes_required,
            ordered_events=ordered_events,
            event_end_times=tuple(event.end_s for event in ordered_events),
            routes_by_task=routes_by_task,
            windows_by_task={},
        )
        _CACHES[signature] = cached
        _CACHES.move_to_end(signature)
        while len(_CACHES) > _MAX_CACHES:
            _CACHES.popitem(last=False)
        return cached


def clear_service_index_caches() -> None:
    with _LOCK:
        _CACHES.clear()


def routes_for_task(
    instance: V4Instance, task: MissionTask
) -> tuple[RelayRoute, ...]:
    return _geometry(instance).routes_by_task.get(task.task_id, ())


def _append_interval(
    output: list[tuple[EventInterval, ServiceWindow]],
    geometry: _IndexedGeometry,
    *,
    route_id: str | None,
    window_id: str | None,
    start_s: float,
    end_s: float,
    rate_factor: float,
) -> None:
    if end_s <= start_s + EPS or not geometry.ordered_events:
        return
    index = bisect_right(geometry.event_end_times, start_s + EPS)
    events = geometry.ordered_events
    while index < len(events):
        event = events[index]
        if event.start_s >= end_s - EPS:
            break
        start = max(start_s, event.start_s)
        end = min(end_s, event.end_s)
        if end > start + EPS:
            output.append(
                (
                    event,
                    ServiceWindow(
                        route_id=route_id,
                        start_s=start,
                        end_s=end,
                        rate_factor=rate_factor,
                        window_id=window_id,
                    ),
                )
            )
        index += 1


def indexed_task_windows(
    instance: V4Instance, task: MissionTask
) -> tuple[tuple[EventInterval, ServiceWindow], ...]:
    """Return only positive task--route--event intersections.

    The returned pairs are sorted chronologically and retain route identity.
    Unrelated event cells are never visited by callers after this index is built.
    """

    geometry = _geometry(instance)
    with _LOCK:
        cached = geometry.windows_by_task.get(task.task_id)
    if cached is not None:
        return cached

    output: list[tuple[EventInterval, ServiceWindow]] = []
    routes = geometry.routes_by_task.get(task.task_id, ())
    if routes:
        for route in routes:
            start = max(task.release_s, route.start_s)
            end = min(task.deadline_s, route.end_s)
            _append_interval(
                output,
                geometry,
                route_id=route.route_id,
                window_id=route.window_id,
                start_s=start,
                end_s=end,
                rate_factor=route.rate_factor,
            )
    elif not instance.routes_required:
        _append_interval(
            output,
            geometry,
            route_id=None,
            window_id=None,
            start_s=task.release_s,
            end_s=task.deadline_s,
            rate_factor=1.0,
        )

    result = tuple(
        sorted(
            output,
            key=lambda item: (
                item[0].start_s,
                item[0].end_s,
                str(item[1].route_id),
                item[1].start_s,
                item[1].end_s,
            ),
        )
    )
    with _LOCK:
        geometry.windows_by_task.setdefault(task.task_id, result)
        return geometry.windows_by_task[task.task_id]


def indexed_windows_by_route(
    instance: V4Instance, task: MissionTask
) -> dict[str | None, tuple[tuple[EventInterval, ServiceWindow], ...]]:
    grouped: defaultdict[
        str | None, list[tuple[EventInterval, ServiceWindow]]
    ] = defaultdict(list)
    for event, window in indexed_task_windows(instance, task):
        grouped[window.route_id].append((event, window))
    return {route_id: tuple(items) for route_id, items in grouped.items()}
