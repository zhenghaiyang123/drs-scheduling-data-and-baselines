"""Full-context completion-pattern catalog for multi-relay scheduling."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

from instance_builder import build_instance
from catalogue_columns import _deduplicate, _extract_columns
from plan_signature import _combine, _signature
from drs_model.objective import objective_tuple
from drs_model.resource_rules import is_ma_block
from drs_model.solver.configuration_plan import fixed_plan
from drs_model.solver.fast_constructor_plan import build_plan_constructive_solution
from drs_model.solver.knowledge_indexed import (
    KNOWLEDGE_STRATEGIES,
    build_knowledge_profiles,
    knowledge_task_order,
)
from plan_signature import _capacities
from drs_model.validator import validate_solution


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _json_hash(value) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _solution_payload(solution):
    return {
        "configurations": [asdict(item) for item in solution.configurations],
        "volume_services": [asdict(item) for item in solution.volume_services],
        "continuous_services": [
            asdict(item) for item in solution.continuous_services
        ],
        "completed_tasks": sorted(solution.completed_tasks),
        "metadata": solution.metadata,
    }


def _git_sha() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def _orders(
    instance,
    count: int,
    seed: int,
    knowledge_strategies: tuple[str, ...] = (),
):
    tasks = list(instance.tasks)
    route_count = {
        task.task_id: sum(route.task_id == task.task_id for route in instance.routes)
        for task in tasks
    }
    deterministic = [
        tasks,
        sorted(tasks, key=lambda task: (-task.weight, task.deadline_s, task.task_id)),
        sorted(tasks, key=lambda task: (task.deadline_s, -task.weight, task.task_id)),
        sorted(
            tasks,
            key=lambda task: (
                task.deadline_s - task.release_s,
                -task.weight,
                task.task_id,
            ),
        ),
        sorted(
            tasks,
            key=lambda task: (
                route_count[task.task_id],
                -task.weight,
                task.deadline_s,
                task.task_id,
            ),
        ),
    ]
    knowledge_orders = []
    if knowledge_strategies:
        profiles = build_knowledge_profiles(instance, top_k=4)
        knowledge_orders = [
            knowledge_task_order(instance, profiles, strategy=strategy)
            for strategy in knowledge_strategies
        ]
    base_count = max(0, count - len(knowledge_orders))
    output = list(deterministic[:base_count])
    rng = random.Random(seed)
    while len(output) < base_count:
        randomized = list(tasks)
        rng.shuffle(randomized)
        # Random keys retain a priority bias while changing congestion order.
        jitter = {task.task_id: rng.random() for task in randomized}
        randomized.sort(
            key=lambda task: (
                -(task.weight + 2.5 * jitter[task.task_id]),
                task.deadline_s,
                jitter[task.task_id],
            )
        )
        output.append(randomized)
    return [*output, *knowledge_orders][:count]
