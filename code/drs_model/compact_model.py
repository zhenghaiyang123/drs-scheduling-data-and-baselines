"""Tiny solver-independent compact model facade used by tests and adapters."""

from __future__ import annotations

from dataclasses import dataclass

from .domain import V4Instance
from .objective import objective_tuple
from .solution import V4Solution
from .validator import validate_solution


@dataclass(frozen=True)
class CompactModel:
    instance: V4Instance

    def validate(self, solution: V4Solution) -> None:
        errors = validate_solution(self.instance, solution)
        if errors:
            raise ValueError("invalid V4 solution: " + " | ".join(errors))

    def objective(self, solution: V4Solution) -> tuple[float, int, int, int, float]:
        self.validate(solution)
        return objective_tuple(self.instance.tasks, solution.completed_tasks)
