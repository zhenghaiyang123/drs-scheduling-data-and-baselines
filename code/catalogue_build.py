"""Validate two-segment beam search with compatible catalogue-column reuse."""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import math
import multiprocessing
import random
from pathlib import Path

from instance_builder import build_instance
from context_catalogue import _orders
from catalogue_columns import _deduplicate, _extract_columns
from drs_model.objective import objective_tuple
from drs_model.resource_rules import is_ma_block
from drs_model.solver.configuration_plan import (
    configuration_ids,
    fixed_plan,
    mutate_segment,
    normalize_plan,
    plan_switches,
)
from drs_model.solver.fast_constructor_plan import build_plan_constructive_solution
from drs_model.solver.knowledge_indexed import build_knowledge_profiles
from drs_model.validator import validate_solution


_CATALOGUE_WORKER_INSTANCE = None
_CATALOGUE_WORKER_PLAN = None
_CATALOGUE_WORKER_SPECS = None


def _init_catalogue_worker(instance, plan, specs):
    global _CATALOGUE_WORKER_INSTANCE, _CATALOGUE_WORKER_PLAN
    global _CATALOGUE_WORKER_SPECS
    _CATALOGUE_WORKER_INSTANCE = instance
    _CATALOGUE_WORKER_PLAN = plan
    _CATALOGUE_WORKER_SPECS = specs


def _build_catalogue_source(spec_id):
    order_id, order, preferences, strategy = _CATALOGUE_WORKER_SPECS[spec_id]
    solution = build_plan_constructive_solution(
        _CATALOGUE_WORKER_INSTANCE,
        order,
        configuration_plan=_CATALOGUE_WORKER_PLAN,
        block_preferences=preferences,
        fragment_selection=strategy,
        internal_validate=False,
    )
    return order_id, strategy, solution


def _preferences(instance):
    configs = [
        config
        for library in instance.configurations.values()
        for config in library
    ]
    all_blocks = sorted(
        {block.block_id for config in configs for block in config.service_blocks}
    )
    sa_first = sorted(
        {
            block.block_id
            for config in configs
            for block in config.service_blocks
            if not is_ma_block(block)
        }
    ) + sorted(
        {
            block.block_id
            for config in configs
            for block in config.service_blocks
            if is_ma_block(block)
        }
    )
    return all_blocks, sa_first


def _unified_priority_orders(instance, count, seed, terms, jitter_weight):
    """Generate one family of rank-composite orders with fixed random keys."""
    tasks = tuple(instance.tasks)
    profiles = build_knowledge_profiles(instance, top_k=4)

    def ranks(key):
        ordered = sorted(tasks, key=lambda task: (key(task), task.task_id))
        denominator = max(len(ordered) - 1, 1)
        return {
            task.task_id: rank / denominator
            for rank, task in enumerate(ordered)
        }

    term_ranks = {}
    if "value" in terms:
        term_ranks["value"] = ranks(
            lambda task: -profiles[task.task_id].value_density
        )
    if "opportunity" in terms:
        term_ranks["opportunity"] = ranks(
            lambda task: (
                -profiles[task.task_id].opportunity_load
                if math.isfinite(profiles[task.task_id].opportunity_load)
                else -1e12
            )
        )
    if "conflict" in terms:
        term_ranks["conflict"] = ranks(
            lambda task: -profiles[task.task_id].conflict_exposure
        )
    if not term_ranks and "perturbation" not in terms:
        raise ValueError("unified priority requires at least one active term")

    orders = []
    for start_id in range(count):
        rng = random.Random(seed + 104729 * start_id)
        jitter = {task.task_id: rng.random() for task in tasks}

        def score(task):
            structural = sum(
                values[task.task_id] for values in term_ranks.values()
            ) / max(len(term_ranks), 1)
            perturbation = (
                jitter_weight * jitter[task.task_id]
                if "perturbation" in terms
                else 0.0
            )
            return (
                structural + perturbation,
                task.deadline_s,
                task.task_id,
            )

        orders.append(tuple(sorted(tasks, key=score)))
    return orders


def _catalogue(
    instance,
    plan,
    count,
    seed,
    source,
    *,
    return_best_solution=False,
    return_source_solutions=False,
    excluded_order_families=(),
    order_family_mode="mixed",
    unified_terms=("value", "opportunity", "conflict", "perturbation"),
    unified_jitter_weight=0.75,
    knowledge_strategies=(
        "continuity_conflict",
        "opportunity_scarcity",
        "time_freedom",
        "value_density",
        "balanced_rank",
    ),
    fragment_strategies=(
        "preference_first",
        "capacity_first",
        "setup_efficiency",
    ),
    workers=1,
):
    knowledge_strategies = tuple(knowledge_strategies)
    if order_family_mode == "mixed":
        orders = _orders(
            instance, count, 880000 + seed, knowledge_strategies
        )
    elif order_family_mode == "random_only":
        # Generate five deterministic anchors plus `count` randomized orders,
        # then discard the anchors so the comparison keeps an equal budget.
        orders = _orders(instance, count + 5, 880000 + seed, ())[5:]
    elif order_family_mode == "deterministic_random":
        orders = _orders(instance, count, 880000 + seed, ())
    elif order_family_mode == "knowledge_random":
        random_count = max(0, count - len(knowledge_strategies))
        random_orders = _orders(
            instance, random_count + 5, 880000 + seed, ()
        )[5:]
        knowledge_orders = _orders(
            instance,
            min(count, len(knowledge_strategies)),
            880000 + seed,
            knowledge_strategies,
        )
        orders = [*random_orders, *knowledge_orders][:count]
    elif order_family_mode == "unified_priority":
        orders = _unified_priority_orders(
            instance,
            count,
            880000 + seed,
            tuple(unified_terms),
            unified_jitter_weight,
        )
    else:
        raise ValueError(f"unknown order_family_mode: {order_family_mode}")
    if order_family_mode == "mixed":
        knowledge_count = min(count, len(knowledge_strategies))
        base_count = count - knowledge_count
        deterministic_count = min(base_count, 5)
        excluded = set(excluded_order_families)
        orders = [
            order
            for order_id, order in enumerate(orders)
            if not (
                ("deterministic" in excluded and order_id < deterministic_count)
                or (
                    "random_priority" in excluded
                    and deterministic_count <= order_id < base_count
                )
                or ("knowledge" in excluded and order_id >= base_count)
            )
        ]
    if not orders:
        raise ValueError("catalogue ablation removed every order family")
    if not fragment_strategies:
        raise ValueError("at least one fragment strategy is required")
    all_blocks, sa_first = _preferences(instance)
    specs = []
    for order_id, order in enumerate(orders):
        rng = random.Random(990000 + 101 * seed + order_id)
        if order_id % 3 == 0:
            preferences = {task.task_id: sa_first for task in order}
        elif order_id % 3 == 1:
            preferences = {task.task_id: list(reversed(sa_first)) for task in order}
        else:
            preferences = {}
            for task in order:
                shuffled = list(all_blocks)
                rng.shuffle(shuffled)
                preferences[task.task_id] = shuffled
        for strategy in fragment_strategies:
            specs.append((order_id, order, preferences, strategy))
    if workers > 1 and len(specs) > 1:
        # Each construction is independent. executor.map preserves input order,
        # so parallel execution produces the identical ordered candidate set.
        context = multiprocessing.get_context("fork")
        with ProcessPoolExecutor(
            max_workers=min(int(workers), len(specs)),
            mp_context=context,
            initializer=_init_catalogue_worker,
            initargs=(instance, plan, specs),
        ) as executor:
            built = list(executor.map(_build_catalogue_source, range(len(specs))))
    else:
        _init_catalogue_worker(instance, plan, specs)
        built = [_build_catalogue_source(index) for index in range(len(specs))]

    columns = []
    best_source = 0.0
    best_solution = None
    source_solutions = []
    for order_id, strategy, solution in built:
        errors = validate_solution(instance, solution)
        if errors:
            raise RuntimeError("invalid catalogue source: " + " | ".join(errors[:3]))
        source_objective = objective_tuple(
            instance.tasks, solution.completed_tasks
        )[0]
        source_solutions.append((source_objective, solution))
        if source_objective > best_source:
            best_source = source_objective
            best_solution = solution
        columns.extend(
            _extract_columns(
                instance,
                f"{source}:{order_id}:{strategy}",
                solution,
                validate_source=False,
                validate_columns=False,
            )
        )
    result = (_deduplicate(columns), best_source)
    if return_best_solution:
        result = (*result, best_solution)
    if return_source_solutions:
        result = (
            *result,
            tuple(
                solution
                for _objective, solution in sorted(
                    source_solutions, key=lambda item: item[0], reverse=True
                )
            ),
        )
    return result


def _compatible(column, child_plan):
    return all(
        child_plan.get(service.event_id) == service.config_id
        for service in (
            *column.solution.volume_services,
            *column.solution.continuous_services,
        )
    )
