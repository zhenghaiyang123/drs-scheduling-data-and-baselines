"""Evaluate a dynamic event-configuration skeleton through a plan catalogue."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import asdict
import json
import random
from pathlib import Path

from instance_builder import build_instance
from context_catalogue import _orders
from catalogue_columns import _deduplicate, _extract_columns
from plan_signature import _capacities
from drs_model.objective import objective_tuple
from drs_model.resource_rules import (
    is_ma_block,
    numeric_block_available_s,
    task_block_compatible,
)
from drs_model.service_index import indexed_task_windows
from drs_model.service_rules import EPS
from drs_model.solution import V4Solution
from drs_model.solver.configuration_plan import demand_aware_plan, normalize_plan
from drs_model.solver.fast_constructor_plan import build_plan_constructive_solution
from drs_model.service_rules import event_preparation_by_assignment
from drs_model.validator import validate_solution


def _dynamic_capacities(instance, plan):
    by_config = {
        config_id: _capacities(instance, config_id)
        for config_id in {
            config.config_id
            for library in instance.configurations.values()
            for config in library
        }
    }
    capacities = {}
    antenna_id = next(iter(instance.configurations))
    preparation = event_preparation_by_assignment(
        instance,
        {
            (antenna_id, event_id): config_id
            for event_id, config_id in plan.items()
        },
    )
    config_objects = {
        config.config_id: config
        for library in instance.configurations.values()
        for config in library
    }
    event_ids = {event.event_id for event in instance.events}
    blocks = {
        (config.config_id, block.block_id): block
        for config in config_objects.values()
        for block in config.service_blocks
    }
    # Index sparse capacity keys once. Previously every event scanned every key
    # for its chosen configuration, which was quadratic in the event count.
    capacity_by_config_event = {}
    for config_id, values in by_config.items():
        grouped = defaultdict(list)
        for key, value in values.items():
            if len(key) >= 2 and key[-1] in event_ids:
                grouped[key[-1]].append((key, value, True))
            elif len(key) >= 2 and key[1] in event_ids:
                grouped[key[1]].append((key, value, False))
        capacity_by_config_event[config_id] = grouped
    for event in instance.events:
        config_id = plan[event.event_id]
        prep = preparation.get((antenna_id, event.event_id), 0.0)
        ma_available = max(0.0, event.duration_s - prep)
        for key, value, direct in capacity_by_config_event[config_id].get(
            event.event_id, ()
        ):
            if direct:
                capacities[key] = value
            else:
                if key[0] == "block":
                    block = blocks[(config_id, key[2])]
                    capacities[key] = numeric_block_available_s(
                        event.duration_s, prep, block
                    )
                else:
                    capacities[key] = (
                        value * ma_available / max(event.duration_s, 1e-9)
                    )
    return capacities


def _combine(instance, plan, columns, selected):
    template = build_plan_constructive_solution(
        instance, (), configuration_plan=plan, internal_validate=False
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
            "method": "dynamic-configuration-plan-catalogue",
            "selected_plan_count": len(selected),
            "configuration_plan": dict(plan),
        },
    )


def _oracle_plan(instance, solution_path):
    payload = json.loads(Path(solution_path).read_text(encoding="utf-8"))
    raw = {
        item["event_id"]: item["config_id"]
        for item in payload["configurations"]
    }
    return normalize_plan(instance, raw)


def _smoothed_demand_plan(instance, width):
    base = demand_aware_plan(instance)
    events = tuple(sorted(instance.events, key=lambda item: (item.start_s, item.event_id)))
    raw = {}
    for start in range(0, len(events), max(1, width)):
        segment = events[start : start + max(1, width)]
        counts = defaultdict(int)
        for event in segment:
            counts[base[event.event_id]] += 1
        chosen = max(counts, key=lambda item: (counts[item], item))
        for event in segment:
            raw[event.event_id] = chosen
    return normalize_plan(instance, raw)


def _capacity_aware_plan(instance, width):
    events = tuple(sorted(instance.events, key=lambda item: (item.start_s, item.event_id)))
    library = next(iter(instance.configurations.values()))
    utilities = defaultdict(list)
    for task in instance.tasks:
        demand = (
            task.required_volume_mbit
            if task.kind == "volume"
            else task.required_duration_s
        )
        for event, window in indexed_task_windows(instance, task):
            for config in library:
                rates = [
                    block.rate_mbps
                    for block in config.service_blocks
                    if is_ma_block(block)
                    and task_block_compatible(task, config, block)
                    and block.rate_mbps * window.rate_factor + EPS
                    >= task.minimum_rate_mbps
                ]
                if not rates:
                    continue
                potential = (
                    window.duration_s
                    if task.kind == "continuous"
                    else window.duration_s * max(rates) * window.rate_factor
                )
                utilities[(event.event_id, config.config_id)].append(
                    task.weight * min(1.0, potential / max(demand, EPS))
                )
    raw = {}
    for event in events:
        best = None
        for config in library:
            parallelism = max(
                1,
                min(
                    config.max_beams,
                    config.max_correlators,
                    sum(is_ma_block(block) for block in config.service_blocks),
                ),
            )
            values = sorted(
                utilities[(event.event_id, config.config_id)], reverse=True
            )
            score = sum(values[:parallelism])
            candidate = (score, parallelism, config.aggregate_rate_mbps, config.config_id)
            if best is None or candidate > best:
                best = candidate
        raw[event.event_id] = best[-1]
    if width > 1:
        smoothed = {}
        for start in range(0, len(events), width):
            segment = events[start : start + width]
            counts = defaultdict(int)
            for event in segment:
                counts[raw[event.event_id]] += 1
            chosen = max(counts, key=lambda item: (counts[item], item))
            for event in segment:
                smoothed[event.event_id] = chosen
        raw = smoothed
    return normalize_plan(instance, raw)
