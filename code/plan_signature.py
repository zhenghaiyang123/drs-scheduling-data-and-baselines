"""Exact resource signatures and catalog-column helpers."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

from instance_builder import build_instance
from drs_model.objective import objective_tuple
from drs_model.resource_rules import is_ma_block, ma_capacity_limits
from drs_model.service_rules import EPS, service_windows, terminal_id
from drs_model.solution import V4Solution
from drs_model.solver.configuration_plan import fixed_plan
from drs_model.solver.fast_constructor_plan import build_plan_constructive_solution
from drs_model.validator import validate_solution


@dataclass(frozen=True)
class PlanColumn:
    plan_id: str
    task_id: str
    solution: V4Solution
    loads: dict[tuple, float]


def _signature(solution: V4Solution) -> tuple:
    return tuple(
        sorted(
            (
                type(service).__name__,
                service.event_id,
                service.config_id,
                service.block_id,
                service.route_id,
                round(service.duration_s, 9),
                round(getattr(service, "volume_mbit", 0.0), 9),
            )
            for service in (
                *solution.volume_services,
                *solution.continuous_services,
            )
        )
    )


def _column_loads(instance, solution: V4Solution) -> dict[tuple, float]:
    events = {event.event_id: event for event in instance.events}
    tasks = {task.task_id: task for task in instance.tasks}
    configs = {
        config.config_id: config
        for library in instance.configurations.values()
        for config in library
    }
    blocks = {
        (config.config_id, block.block_id): block
        for config in configs.values()
        for block in config.service_blocks
    }
    loads: defaultdict[tuple, float] = defaultdict(float)
    for service in (*solution.volume_services, *solution.continuous_services):
        task = tasks[service.task_id]
        block = blocks[(service.config_id, service.block_id)]
        config = configs[service.config_id]
        duration = service.duration_s
        loads[("block", service.event_id, service.block_id)] += duration
        loads[("terminal", terminal_id(task), service.event_id)] += duration
        if is_ma_block(block):
            loads[("beam", service.event_id)] += block.beam_load * duration
            loads[("correlator", service.event_id)] += (
                block.correlator_load * duration
            )
            transmitted = getattr(service, "volume_mbit", None)
            if transmitted is None:
                matching = [
                    window
                    for window in service_windows(
                        instance, task, events[service.event_id]
                    )
                    if window.route_id == service.route_id
                ]
                if not matching:
                    raise RuntimeError(
                        f"missing route window for catalogue load {service.task_id}"
                    )
                rate_factor = max(
                    matching, key=lambda window: window.duration_s
                ).rate_factor
                transmitted = block.rate_mbps * rate_factor * duration
            loads[("aggregate", service.event_id)] += transmitted
            for dimension, identifier, load, _capacity in ma_capacity_limits(
                config, block
            ):
                loads[(dimension, service.event_id, identifier)] += load * duration
        # Switching is not an additive per-column load.  It depends on the
        # adjacent selected user's identity and is checked by the global
        # selection oracle after exact intervals are materialized.
    return dict(loads)


def _capacities(instance, config_id: str) -> dict[tuple, float]:
    events = {event.event_id: event for event in instance.events}
    config = next(
        config
        for library in instance.configurations.values()
        for config in library
        if config.config_id == config_id
    )
    capacities = {}
    for event in events.values():
        for block in config.service_blocks:
            capacities[("block", event.event_id, block.block_id)] = event.duration_s
        capacities[("beam", event.event_id)] = config.max_beams * event.duration_s
        capacities[("correlator", event.event_id)] = (
            config.max_correlators * event.duration_s
        )
        capacities[("aggregate", event.event_id)] = (
            config.aggregate_rate_mbps * event.duration_s
        )
        for identifier, value in config.frequency_capacities.items():
            capacities[("frequency", event.event_id, identifier)] = (
                value * event.duration_s
            )
        for identifier, value in config.code_capacities.items():
            capacities[("code", event.event_id, identifier)] = (
                value * event.duration_s
            )
        for identifier, value in config.interference_capacities.items():
            capacities[("interference", event.event_id, identifier)] = (
                value * event.duration_s
            )
    for task in instance.tasks:
        for event in events.values():
            capacities[("terminal", terminal_id(task), event.event_id)] = (
                event.duration_s
            )
    return capacities


def _build_catalogue(instance, config_id: str) -> list[PlanColumn]:
    plan = fixed_plan(instance, config_id)
    config = next(
        config
        for library in instance.configurations.values()
        for config in library
        if config.config_id == config_id
    )
    sa_blocks = tuple(
        block.block_id for block in config.service_blocks if not is_ma_block(block)
    )
    ma_blocks = tuple(
        block.block_id for block in config.service_blocks if is_ma_block(block)
    )
    preferences = (
        (),
        (*sa_blocks, *ma_blocks),
        (*ma_blocks, *sa_blocks),
    )
    columns = []
    for task in instance.tasks:
        seen = set()
        for variant, block_order in enumerate(preferences):
            solution = build_plan_constructive_solution(
                instance,
                (task,),
                configuration_plan=plan,
                block_preferences={task.task_id: block_order},
            )
            if task.task_id not in solution.completed_tasks:
                continue
            errors = validate_solution(instance, solution)
            if errors:
                raise RuntimeError(
                    f"invalid single-task plan {task.task_id}: {' | '.join(errors)}"
                )
            signature = _signature(solution)
            if signature in seen:
                continue
            seen.add(signature)
            columns.append(
                PlanColumn(
                    f"{config_id}:{task.task_id}:{variant}",
                    task.task_id,
                    solution,
                    _column_loads(instance, solution),
                )
            )
    return columns


def _combine(instance, config_id: str, columns, selected) -> V4Solution:
    plan = fixed_plan(instance, config_id)
    template = build_plan_constructive_solution(
        instance, (), configuration_plan=plan
    )
    chosen = [columns[index].solution for index in selected]
    return V4Solution(
        configurations=template.configurations,
        volume_services=tuple(
            service for solution in chosen for service in solution.volume_services
        ),
        continuous_services=tuple(
            service
            for solution in chosen
            for service in solution.continuous_services
        ),
        completed_tasks={
            task_id for solution in chosen for task_id in solution.completed_tasks
        },
        metadata={
            "method": "cp-ans-pattern-catalogue",
            "fixed_config_id": config_id,
            "selected_plan_count": len(selected),
        },
    )
