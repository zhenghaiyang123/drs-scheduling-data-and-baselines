"""Build non-equidistant event intervals from operational boundaries."""

from __future__ import annotations

from .domain import EventInterval


def build_event_grid(
    boundaries_s: list[float] | tuple[float, ...],
    *,
    link_state: str = "available",
) -> tuple[EventInterval, ...]:
    points = sorted(set(float(value) for value in boundaries_s))
    if len(points) < 2:
        raise ValueError("at least two distinct event boundaries are required")
    if any(value < 0 for value in points):
        raise ValueError("event boundaries must be nonnegative")
    return tuple(
        EventInterval(f"E{idx:04d}", start, end, link_state)
        for idx, (start, end) in enumerate(zip(points, points[1:]))
        if end > start
    )
