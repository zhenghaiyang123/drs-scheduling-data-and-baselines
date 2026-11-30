"""Reuse a strict audit only for unchanged immutable service records."""
from .joint_validator import validate_joint_solution
from copy import deepcopy


class StrictAudit:
    def __init__(self):
        self.instance = None
        self.state = None
        self.errors = None
        self.hits = 0
        self.calls = 0

    def validate(self, instance, solution):
        # Service/configuration records are frozen dataclasses. Keep their
        # tuples, and copy the mutable completion set into the audit seal.
        state = (tuple(solution.configurations), tuple(solution.volume_services),
                 tuple(solution.continuous_services), frozenset(solution.completed_tasks), deepcopy(solution.metadata))
        if self.instance is instance and self.state == state:
            self.hits += 1
            return list(self.errors)
        errors = list(validate_joint_solution(instance, solution))
        self.instance, self.state, self.errors = instance, state, tuple(errors)
        self.calls += 1
        return errors
