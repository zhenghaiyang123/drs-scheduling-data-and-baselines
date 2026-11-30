"""Single source of truth for V4 lexicographic evaluation."""

from __future__ import annotations

from typing import Iterable

from .domain import MissionTask


def objective_tuple(
    tasks: Iterable[MissionTask],
    completed: set[str],
    *,
    high_priority_continuous: int = 0,
    configuration_switches: int = 0,
    handovers: int = 0,
    occupied_time_s: float = 0.0,
) -> tuple[float, int, int, int, float]:
    """Return the canonical maximization tuple.

    Higher weighted completion and high-priority continuous completion are
    better; fewer switches, handovers, and occupied seconds are better.
    """
    weight = sum(task.weight for task in tasks if task.task_id in completed)
    return (
        weight,
        high_priority_continuous,
        -configuration_switches,
        -handovers,
        -occupied_time_s,
    )


def better(left: tuple[float, int, int, int, float], right: tuple[float, int, int, int, float]) -> bool:
    return left > right
