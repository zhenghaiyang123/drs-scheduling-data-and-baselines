"""Formal fast constructors used by publication runners."""

from __future__ import annotations

import time

from ..domain import V4Instance
from ..solution import V4Solution
from .configuration_selection import select_fixed_config_id
from .fast_constructor import build_fast_constructive_solution


def greedy_task_order(instance: V4Instance):
    continuous = sorted(
        (task for task in instance.tasks if task.kind == "continuous"),
        key=lambda task: (
            -task.weight / max(task.required_duration_s, 1e-9),
            task.deadline_s,
            task.task_id,
        ),
    )
    volume = sorted(
        (task for task in instance.tasks if task.kind == "volume"),
        key=lambda task: (
            -task.weight / max(task.required_volume_mbit, 1e-9),
            task.deadline_s,
            task.task_id,
        ),
    )
    return tuple((*continuous, *volume))


def build_fast_greedy_solution(
    instance: V4Instance,
    *,
    time_limit_s: float | None = None,
) -> V4Solution:
    deadline = (
        None
        if time_limit_s is None
        else time.perf_counter() + max(0.0, time_limit_s)
    )
    return build_fast_constructive_solution(
        instance,
        greedy_task_order(instance),
        deadline_s=deadline,
        fixed_config_id=select_fixed_config_id(instance),
    )
