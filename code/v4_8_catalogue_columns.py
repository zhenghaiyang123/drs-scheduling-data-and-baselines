"""Diagnose V4.8 catalogue coverage with columns extracted from feasible solutions."""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import fields
from pathlib import Path

from build_v4_4_instance_from_data import build_instance
from v4_8_plan_signature import (
    PlanColumn,
    _build_catalogue,
    _column_loads,
    _combine,
    _signature,
)
from v4.objective import objective_tuple
from v4.solution import (
    ConfigAssignment,
    ContinuousService,
    V4Solution,
    VolumeService,
)
from v4.validator import validate_solution


def _records(cls, values):
    names = {item.name for item in fields(cls)}
    return tuple(cls(**{key: value for key, value in row.items() if key in names}) for row in values)


def _read_solution(path: Path) -> V4Solution:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return V4Solution(
        configurations=_records(ConfigAssignment, payload["configurations"]),
        volume_services=_records(VolumeService, payload["volume_services"]),
        continuous_services=_records(
            ContinuousService, payload["continuous_services"]
        ),
        completed_tasks=set(payload["completed_tasks"]),
        metadata=payload.get("metadata", {}),
    )


def _extract_columns(
    instance,
    source: str,
    solution: V4Solution,
    *,
    validate_source: bool = True,
    validate_columns: bool = True,
):
    if validate_source:
        errors = validate_solution(instance, solution)
        if errors:
            raise RuntimeError(f"invalid source {source}: {' | '.join(errors)}")
    columns = []
    for task_id in sorted(solution.completed_tasks):
        task_solution = V4Solution(
            configurations=solution.configurations,
            volume_services=tuple(
                item for item in solution.volume_services if item.task_id == task_id
            ),
            continuous_services=tuple(
                item
                for item in solution.continuous_services
                if item.task_id == task_id
            ),
            completed_tasks={task_id},
            metadata={"source": source},
        )
        if validate_columns:
            errors = validate_solution(instance, task_solution)
            if errors:
                raise RuntimeError(
                    f"invalid extracted column {source}/{task_id}: "
                    f"{' | '.join(errors)}"
                )
        columns.append(
            PlanColumn(
                f"{source}:{task_id}",
                task_id,
                task_solution,
                _column_loads(instance, task_solution),
            )
        )
    return columns


def _deduplicate(columns):
    seen = set()
    output = []
    for column in columns:
        key = (column.task_id, _signature(column.solution))
        if key not in seen:
            seen.add(key)
            output.append(column)
    return output

