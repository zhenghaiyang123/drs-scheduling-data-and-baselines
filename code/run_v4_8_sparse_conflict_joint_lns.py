"""Sparse-conflict-graph configuration-task joint LNS smoke."""

from __future__ import annotations

import argparse
import json
import random
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

from build_v4_4_instance_from_data import build_instance
from v4_8_solution_utils import _combine, _dynamic_capacities
from v4_8_catalogue_columns import (
    _deduplicate,
    _extract_columns,
    _read_solution,
)
from v4_8_catalogue_build import (
    _catalogue,
    _compatible,
    _preferences,
)
from d0_gap_attribution.shared_certificate_catalogue import write_shared_catalogue
from v4_8_lns_operators import (
    _greedy_select,
    _ruin_recreate,
)
from v4_8_plan_signature import _signature
from v4.solver.configuration_plan import (
    configuration_ids,
    demand_aware_plan,
    fixed_plan,
    normalize_plan,
    ordered_events,
    plan_switches,
)
from v4.solver.fast_constructor_plan import (
    build_plan_constructive_solution,
    configure_label_budget,
)
from v4.solver.knowledge_indexed import build_knowledge_profiles
from v4.validator import validate_solution
from v4.joint_validator import validate_joint_solution
from v4.resource_rules import is_ma_block
from v4.new_algorithm_parameters import (
    BASE_PLAN_MODE_SEARCH_VALUES,
    DEFAULT_CATALOGUE_BREADTH,
    DEFAULT_BASE_PLAN_MODE,
    DEFAULT_GRAPH_MODE,
    DEFAULT_LABEL_BUDGET,
    DEFAULT_NEIGHBORHOOD_SIZE,
    GRAPH_MODE_SEARCH_VALUES,
    STRICT_MAX_FRAGMENTS,
    validate_algorithm_parameters,
)


def _pattern_vote_plan(instance):
    """Coordinate global states using only complete single-task patterns."""
    events = ordered_events(instance)
    configs = configuration_ids(instance)
    block_by_key = {
        (config.config_id, block.block_id): block
        for library in instance.configurations.values()
        for config in library
        for block in config.service_blocks
    }
    task_patterns = defaultdict(list)
    for task in instance.tasks:
        for config_id in configs:
            plan = fixed_plan(instance, config_id)
            solution = build_plan_constructive_solution(
                instance,
                (task,),
                configuration_plan=plan,
                fragment_selection="capacity_first",
                internal_validate=False,
            )
            if task.task_id not in solution.completed_tasks:
                continue
            ma_events = {
                service.event_id
                for service in (
                    *solution.volume_services,
                    *solution.continuous_services,
                )
                if is_ma_block(
                    block_by_key[(service.config_id, service.block_id)]
                )
            }
            if ma_events:
                task_patterns[task.task_id].append((config_id, ma_events))
    task_by_id = {task.task_id: task for task in instance.tasks}
    score = defaultdict(float)
    for task_id, patterns in task_patterns.items():
        # A task feasible in every state should not dominate a state-specific
        # task merely because it casts the same vote several times.
        scarcity_weight = float(task_by_id[task_id].weight) / len(patterns)
        for config_id, event_ids in patterns:
            share = scarcity_weight / max(len(event_ids), 1)
            for event_id in event_ids:
                score[(event_id, config_id)] += share
    raw = {}
    previous = "CF-2X3" if "CF-2X3" in configs else configs[0]
    for event in events:
        chosen = max(
            configs,
            key=lambda config_id: (
                score[(event.event_id, config_id)],
                config_id == previous,
                config_id == "CF-2X3",
                config_id,
            ),
        )
        raw[event.event_id] = chosen
        previous = chosen
    return normalize_plan(instance, raw), len(task_patterns)


def _initial_search(
    instance,
    plan,
    columns,
    seed,
    ruin_iterations,
    *,
    neighborhood_size=16,
    max_fragments=STRICT_MAX_FRAGMENTS,
    checkpoint=None,
    greedy_only=False,
):
    capacities = _dynamic_capacities(instance, plan)
    selected, objective, _orders = _greedy_select(
        instance, columns, capacities, seed
    )
    # Always publish the first feasible incumbent before entering any
    # optional improvement search.  The parent process may terminate this
    # worker at its wall-clock deadline; this checkpoint is therefore the
    # minimum durable result for a valid run.
    if checkpoint is not None:
        checkpoint(selected, objective, "post_greedy")
    if greedy_only:
        # Stage I pure construction: greedy column packing only. All further
        # improvement is delegated to Stage II (unified + re-selection).
        return tuple(selected), float(objective)
    for ruin_size in sorted(
        {
            max(4, min(64, round(len(instance.tasks) / divisor)))
            for divisor in (32, 16, 8)
        }
    ):
        candidate, candidate_objective, _accepted = _ruin_recreate(
            instance,
            columns,
            capacities,
            selected,
            iterations=ruin_iterations,
            ruin_size=ruin_size,
            seed=seed,
        )
        if candidate_objective > objective:
            selected, objective = candidate, candidate_objective
            if checkpoint is not None:
                checkpoint(selected, objective, f"ruin_{ruin_size}")
    return tuple(selected), float(objective)


def _atomic_json(path: Path, payload) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    temporary.replace(path)


def _write_initial_checkpoint(output, instance, plan, columns, selected, objective, stage):
    solution = _combine(instance, plan, columns, selected)
    errors = validate_solution(instance, solution)
    if errors:
        return
    solution_payload = {
        "configurations": [asdict(item) for item in solution.configurations],
        "volume_services": [asdict(item) for item in solution.volume_services],
        "continuous_services": [asdict(item) for item in solution.continuous_services],
        "completed_tasks": sorted(solution.completed_tasks),
        "metadata": solution.metadata,
    }
    _atomic_json(output / "final_plan.json", plan)
    _atomic_json(output / "final_solution.json", solution_payload)
    _atomic_json(
        output / "summary.json",
        {
            "schema": "v4.8-sparse-conflict-joint-lns-checkpoint-0.1",
            "publication_evidence": False,
            "checkpoint": True,
            "checkpoint_stage": stage,
            "initial_search_objective": float(objective),
            "search_objective": float(objective),
            "selected_objective": float(objective),
            "gain_over_incumbent": 0.0,
            "accepted_joint_moves": 0,
            "feasible": True,
            "errors": [],
            "iterations_requested": 0,
            "iterations_completed": 0,
            "rows": [],
        },
    )


def _load_event_id(key) -> str | None:
    """Extract the event id from a catalogue load/capacity key.

    ``_column_loads``/``_capacities`` use a heterogeneous key layout: the
    terminal dimension stores ``("terminal", terminal_id, event_id)`` while
    block/beam/correlator/aggregate/frequency/code/interference all place the
    event id at index 1.  Treating ``key[1]`` as the event id unconditionally
    mis-routes terminal loads to the user id and silently drops that
    dimension's pressure.
    """
    if not key:
        return None
    dimension = key[0]
    if dimension == "terminal":
        return key[2] if len(key) >= 3 else None
    if dimension in (
        "block",
        "beam",
        "correlator",
        "aggregate",
        "frequency",
        "code",
        "interference",
    ):
        return key[1] if len(key) >= 2 else None
    return None


def _event_graph(instance, columns, selected, capacities):
    weights = {task.task_id: float(task.weight) for task in instance.tasks}
    loads = defaultdict(float)
    pressure = defaultdict(float)
    adjacency = defaultdict(lambda: defaultdict(float))
    tasks_by_event = defaultdict(set)
    for column_id in selected:
        column = columns[column_id]
        event_ids = sorted(
            {
                service.event_id
                for service in (
                    *column.solution.volume_services,
                    *column.solution.continuous_services,
                )
            }
        )
        for event_id in event_ids:
            tasks_by_event[event_id].add(column.task_id)
        for left_index, left in enumerate(event_ids):
            for right in event_ids[left_index + 1 :]:
                adjacency[left][right] += weights[column.task_id]
                adjacency[right][left] += weights[column.task_id]
        for key, amount in column.loads.items():
            loads[key] += amount
    for key, amount in loads.items():
        event_id = _load_event_id(key)
        if event_id is None:
            continue
        pressure[event_id] = max(
            pressure[event_id], amount / max(float(capacities[key]), 1e-9)
        )
    edge_count = sum(len(items) for items in adjacency.values()) // 2
    return pressure, adjacency, tasks_by_event, edge_count


def _counterfactual_graph(
    instance, plan, columns, selected, *, completion_aware=False
):
    """Score alternative-config events from unfinished-task opportunity gain."""
    tasks = {task.task_id: task for task in instance.tasks}
    selected_tasks = {columns[column_id].task_id for column_id in selected}
    profiles = build_knowledge_profiles(instance, top_k=4)
    event_order = {
        event.event_id: index
        for index, event in enumerate(ordered_events(instance))
    }
    opportunity = defaultdict(float)
    adjacency = defaultdict(lambda: defaultdict(float))
    tasks_by_event = defaultdict(set)
    alternative_score = defaultdict(lambda: defaultdict(float))
    unfinished = [
        task for task in instance.tasks if task.task_id not in selected_tasks
    ]
    for task in unfinished:
        demand = (
            task.required_volume_mbit
            if task.kind == "volume"
            else task.required_duration_s
        )
        groups_by_config = defaultdict(list)
        for group in profiles[task.task_id].groups:
            groups_by_config[group.config_id].append(group)
        for config_id, config_groups in groups_by_config.items():
            event_potential = defaultdict(float)
            for group in config_groups:
                changed_events = [
                    event_id
                    for event_id in group.event_ids
                    if plan.get(event_id) != config_id
                ]
                if not changed_events:
                    continue
                per_event_potential = group.potential / max(
                    len(group.event_ids), 1
                )
                for event_id in changed_events:
                    event_potential[event_id] = max(
                        event_potential[event_id], per_event_potential
                    )
            total_potential = sum(event_potential.values())
            coverage = min(1.0, total_potential / max(float(demand), 1e-9))
            if completion_aware and coverage < 0.35:
                continue
            completion_factor = coverage * coverage if completion_aware else 1.0
            ordered = sorted(event_potential, key=event_order.get)
            for event_id in ordered:
                share = event_potential[event_id] / max(total_potential, 1e-9)
                value = float(task.weight) * completion_factor * share
                opportunity[event_id] += value
                alternative_score[event_id][config_id] += value
                tasks_by_event[event_id].add(task.task_id)
            edge_value = float(task.weight) * completion_factor
            for left, right in zip(ordered, ordered[1:]):
                if event_order[right] - event_order[left] > 8:
                    continue
                adjacency[left][right] += edge_value
                adjacency[right][left] += edge_value
        if completion_aware:
            continue
        for group in profiles[task.task_id].groups:
            changed_events = [
                event_id
                for event_id in group.event_ids
                if plan.get(event_id) != group.config_id
            ]
            if not changed_events:
                continue
            normalized_gain = min(
                1.0, group.potential / max(float(demand), 1e-9)
            )
            value = float(task.weight) * normalized_gain
            per_event = value / max(len(changed_events), 1)
            ordered = sorted(changed_events, key=event_order.get)
            for event_id in ordered:
                opportunity[event_id] += per_event
                alternative_score[event_id][group.config_id] += per_event
                tasks_by_event[event_id].add(task.task_id)
            # Sparse temporal edges connect nearby opportunities for the same
            # unfinished task without materializing a dense clique.
            for left, right in zip(ordered, ordered[1:]):
                if event_order[right] - event_order[left] > 8:
                    continue
                adjacency[left][right] += value
                adjacency[right][left] += value
    edge_count = sum(len(items) for items in adjacency.values()) // 2
    return (
        opportunity,
        adjacency,
        tasks_by_event,
        edge_count,
        alternative_score,
        len(unfinished),
    )


def _task_first_episode(
    instance, plan, columns, selected, configs, cap, blocked
):
    """Choose a small configuration episode that can nearly finish one task.

    Unlike the event-first graph scores, this selector first commits to an
    unfinished task/configuration pair and only then exposes its minimum set of
    service groups.  A light incumbent-disruption penalty prevents selecting a
    nominally valuable episode that obviously destroys many completed tasks.
    """
    tasks = {task.task_id: task for task in instance.tasks}
    selected_tasks = {columns[column_id].task_id for column_id in selected}
    profiles = build_knowledge_profiles(instance, top_k=4)
    event_order = {
        event.event_id: index
        for index, event in enumerate(ordered_events(instance))
    }
    candidates = []
    for task in instance.tasks:
        if task.task_id in selected_tasks:
            continue
        demand = float(
            task.required_volume_mbit
            if task.kind == "volume"
            else task.required_duration_s
        )
        groups_by_config = defaultdict(list)
        for group in profiles[task.task_id].groups:
            if group.config_id in configs:
                groups_by_config[group.config_id].append(group)
        for config_id, groups in groups_by_config.items():
            usable = []
            for group in groups:
                changed = {
                    event_id
                    for event_id in group.event_ids
                    if plan.get(event_id) != config_id
                    and event_id not in blocked
                }
                if changed:
                    usable.append((float(group.potential), changed))
            usable.sort(key=lambda item: (-item[0], len(item[1])))
            episode = set()
            potential = 0.0
            for group_potential, group_events in usable:
                merged = episode | group_events
                if len(merged) > cap:
                    continue
                episode = merged
                potential += group_potential
                if potential >= demand:
                    break
            coverage = min(1.0, potential / max(demand, 1e-9))
            if coverage < 0.8 or not episode:
                continue
            child_plan, changed_events = _mutate_cluster(
                instance, plan, list(episode), config_id
            )
            displaced = {
                columns[column_id].task_id
                for column_id in selected
                if any(
                    service.event_id in changed_events
                    for service in (
                        *columns[column_id].solution.volume_services,
                        *columns[column_id].solution.continuous_services,
                    )
                )
            }
            compatible_tasks = {
                column.task_id
                for column in columns
                if column.task_id in displaced and _compatible(column, child_plan)
            }
            unrecoverable = displaced - compatible_tasks
            disruption = sum(
                float(tasks[item].weight) for item in unrecoverable
            )
            score = (
                float(task.weight) * coverage * coverage
                - disruption
                - 0.02 * len(episode)
            )
            candidates.append(
                (
                    score,
                    coverage,
                    -len(episode),
                    task.task_id,
                    config_id,
                    sorted(episode, key=event_order.get),
                    len(unrecoverable),
                )
            )
    if not candidates:
        return [], None, 0.0, None, 0.0, 0
    best = max(candidates)
    return best[5], best[4], best[0], best[3], best[1], best[6]


def _cluster(events, pressure, adjacency, cap, blocked):
    available = [event.event_id for event in events if event.event_id not in blocked]
    if not available:
        return []
    seed = max(available, key=lambda event_id: (pressure[event_id], event_id))
    chosen = [seed]
    chosen_set = {seed}
    while len(chosen) < cap:
        candidates = {
            neighbor
            for event_id in chosen
            for neighbor in adjacency[event_id]
            if neighbor not in chosen_set and neighbor not in blocked
        }
        if not candidates:
            break
        next_event = max(
            candidates,
            key=lambda event_id: (
                sum(adjacency[event_id].get(item, 0.0) for item in chosen),
                pressure[event_id],
                event_id,
            ),
        )
        chosen.append(next_event)
        chosen_set.add(next_event)
    return chosen


def _mutate_cluster(instance, plan, cluster, config_id):
    events = ordered_events(instance)
    index = {event.event_id: i for i, event in enumerate(events)}
    expanded = set()
    for event_id in cluster:
        center = index[event_id]
        for offset in (-1, 0, 1):
            position = center + offset
            if 0 <= position < len(events):
                expanded.add(events[position].event_id)
    raw = dict(plan)
    for event_id in expanded:
        raw[event_id] = config_id
    child = normalize_plan(instance, raw)
    changed = {
        event.event_id
        for event in events
        if child[event.event_id] != plan[event.event_id]
    }
    return child, changed


def _opportunity_tasks(instance, changed_events, selected_tasks, task_cap):
    profiles = build_knowledge_profiles(instance, top_k=4)
    affected = set(selected_tasks)
    for task in instance.tasks:
        profile_events = {
            event_id
            for group in profiles[task.task_id].groups
            for event_id in group.event_ids
        }
        if profile_events & changed_events:
            affected.add(task.task_id)
    tasks = {task.task_id: task for task in instance.tasks}
    return sorted(
        affected,
        key=lambda task_id: (
            -tasks[task_id].weight,
            -profiles[task_id].grid_scarcity,
            -profiles[task_id].conflict_exposure,
            task_id,
        ),
    )[:task_cap]


def _conditional_columns(instance, plan, task_ids, seed):
    tasks = {task.task_id: task for task in instance.tasks}
    profiles = build_knowledge_profiles(instance, top_k=4)
    base = [tasks[task_id] for task_id in task_ids]
    rng = random.Random(seed)
    jitter = {task.task_id: rng.random() for task in base}
    orders = [
        sorted(base, key=lambda task: (-task.weight, task.deadline_s, task.task_id)),
        sorted(
            base,
            key=lambda task: (
                -profiles[task.task_id].grid_scarcity,
                -profiles[task.task_id].conflict_exposure,
                -task.weight,
                task.task_id,
            ),
        ),
        sorted(
            base,
            key=lambda task: (
                -profiles[task.task_id].opportunity_load,
                -task.weight,
                task.task_id,
            ),
        ),
        sorted(base, key=lambda task: (-task.weight, jitter[task.task_id])),
    ]
    all_blocks, sa_first = _preferences(instance)
    columns = []
    for order_id, order in enumerate(orders):
        if order_id % 2 == 0:
            preferences = {task.task_id: sa_first for task in order}
        else:
            preferences = {}
            local_rng = random.Random(seed + order_id)
            for task in order:
                blocks = list(all_blocks)
                local_rng.shuffle(blocks)
                preferences[task.task_id] = blocks
        for strategy in ("preference_first", "capacity_first"):
            solution = build_plan_constructive_solution(
                instance,
                order,
                configuration_plan=plan,
                block_preferences=preferences,
                fragment_selection=strategy,
                internal_validate=False,
            )
            errors = validate_solution(instance, solution)
            if errors:
                raise RuntimeError(
                    "invalid conditional source: " + " | ".join(errors[:3])
                )
            columns.extend(
                _extract_columns(
                    instance,
                    f"conditional:{order_id}:{strategy}",
                    solution,
                    validate_source=False,
                    validate_columns=False,
                )
            )
    return _deduplicate(columns)


def _map_selected(old_columns, old_selected, new_columns, destroyed_tasks):
    index = {
        (column.task_id, _signature(column.solution)): column_id
        for column_id, column in enumerate(new_columns)
    }
    mapped = []
    for column_id in old_selected:
        column = old_columns[column_id]
        if column.task_id in destroyed_tasks:
            continue
        replacement = index.get((column.task_id, _signature(column.solution)))
        if replacement is not None:
            mapped.append(replacement)
    return tuple(mapped)


def _repair(
    instance,
    plan,
    columns,
    initial,
    seed,
    ruin_size,
    *,
    neighborhood_size=16,
    max_fragments=STRICT_MAX_FRAGMENTS,
):
    capacities = _dynamic_capacities(instance, plan)
    selected, objective, _accepted = _ruin_recreate(
        instance,
        columns,
        capacities,
        initial,
        iterations=120,
        ruin_size=ruin_size,
        seed=seed,
    )
    solution = _combine(instance, plan, columns, selected)
    errors = validate_solution(instance, solution)
    return tuple(selected), float(objective), solution, errors, 0, 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task-path", required=True)
    parser.add_argument("--resource-id", required=True)
    parser.add_argument("--task-count", type=int, required=True)
    parser.add_argument("--incumbent-objective", type=float, required=True)
    parser.add_argument("--iterations", type=int, default=2)
    parser.add_argument("--greedy-only", action="store_true",
                        help="Stage I pure construction: greedy column packing only "
                             "(skip ruin--recreate; improvement delegated to Stage II)")
    parser.add_argument(
        "--direct-constructive",
        action="store_true",
        help="Stage I uses the bounded constructive solver directly and skips the full catalogue",
    )
    parser.add_argument("--ruin-iterations", type=int, default=300,
                        help="ruin-and-recreate passes in the initial bounded search")
    parser.add_argument(
        "--graph-mode",
        choices=GRAPH_MODE_SEARCH_VALUES,
        default=DEFAULT_GRAPH_MODE,
    )
    parser.add_argument("--data-seed", type=int, default=42)
    parser.add_argument("--catalogue-workers", type=int, default=1)
    parser.add_argument("--warm-plan")
    parser.add_argument("--warm-solution")
    # Strict normalized benchmark default; F=1/2/4 are explicit sensitivity
    # cases and must not be mixed with the F=3 baseline.
    parser.add_argument("--max-fragments", type=int, default=STRICT_MAX_FRAGMENTS)
    parser.add_argument("--label-budget", type=int, default=DEFAULT_LABEL_BUDGET)
    parser.add_argument("--catalogue-breadth", type=int, default=DEFAULT_CATALOGUE_BREADTH)
    parser.add_argument("--neighborhood-size", type=int, default=DEFAULT_NEIGHBORHOOD_SIZE)
    parser.add_argument(
        "--base-plan-mode",
        choices=BASE_PLAN_MODE_SEARCH_VALUES,
        default=DEFAULT_BASE_PLAN_MODE,
    )
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    validate_algorithm_parameters(
        max_fragments=args.max_fragments,
        label_budget=args.label_budget,
        catalogue_breadth=args.catalogue_breadth,
        neighborhood_size=args.neighborhood_size,
    )
    configure_label_budget(args.label_budget)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    instance = build_instance(
        window_path=Path("data/access_windows_seconds.csv"),
        task_path=Path(args.task_path),
        max_tasks=args.task_count,
        seed=args.data_seed,
        max_volume_fragments=args.max_fragments,
        resource_id=args.resource_id,
        strict_task_count=True,
        payload_profile="two_sa_50_ma15",
    )
    if bool(args.warm_plan) != bool(args.warm_solution):
        raise ValueError("--warm-plan and --warm-solution must be provided together")
    pattern_vote_tasks = 0
    if args.warm_plan:
        current_plan = normalize_plan(
            instance,
            json.loads(Path(args.warm_plan).read_text(encoding="utf-8")),
        )
    elif args.base_plan_mode == "demand_aware":
        current_plan = demand_aware_plan(instance)
    elif args.base_plan_mode == "pattern_vote":
        current_plan, pattern_vote_tasks = _pattern_vote_plan(instance)
    else:
        current_plan = fixed_plan(instance, "CF-2X3")
    initial_plan_switches = plan_switches(instance, current_plan)

    direct_constructive = bool(args.direct_constructive and not args.warm_solution)
    fallback_columns = []
    fallback_selected = ()
    fallback_objective = 0.0
    if direct_constructive:
        # Validation variant: construct a feasible set of complete patterns
        # directly.  This is the genuinely fast Stage-I path; Stage II may
        # still enrich the resulting incumbent through the shared catalogue.
        try:
            fallback_solution = build_plan_constructive_solution(
                instance,
                instance.tasks,
                configuration_plan=current_plan,
                fragment_selection="capacity_first",
                internal_validate=True,
                # The constructor expects an absolute perf_counter deadline.
                deadline_s=time.perf_counter() + 30.0,
            )
            fallback_errors = validate_solution(instance, fallback_solution)
            if fallback_errors:
                raise RuntimeError("direct constructive solution is invalid")
            fallback_columns = _extract_columns(
                instance,
                "stage1-direct-constructive",
                fallback_solution,
                validate_source=False,
                validate_columns=True,
            )
            fallback_selected = tuple(range(len(fallback_columns)))
            weights = {task.task_id: float(task.weight) for task in instance.tasks}
            fallback_objective = sum(
                weights[task_id] for task_id in fallback_solution.completed_tasks
            )
            _write_initial_checkpoint(
                output,
                instance,
                current_plan,
                fallback_columns,
                fallback_selected,
                fallback_objective,
                "direct_constructive",
            )
        except Exception:
            _write_initial_checkpoint(
                output,
                instance,
                current_plan,
                [],
                (),
                0.0,
                "direct_constructive_empty",
            )
    else:
        # Publish a feasible constructive incumbent before building the
        # potentially expensive completion catalogue.  This closes the
        # wall-clock failure mode in which a worker is terminated during
        # catalogue construction and leaves no auditable solution.
        try:
            fallback_solution = build_plan_constructive_solution(
                instance,
                instance.tasks,
                configuration_plan=current_plan,
                fragment_selection="capacity_first",
                internal_validate=True,
                deadline_s=time.perf_counter() + 15.0,
            )
            fallback_errors = validate_solution(instance, fallback_solution)
            if fallback_errors:
                raise RuntimeError("constructive fallback is invalid")
            fallback_columns = _extract_columns(
                instance,
                "stage1-fallback",
                fallback_solution,
                validate_source=False,
                validate_columns=True,
            )
            fallback_selected = tuple(range(len(fallback_columns)))
            weights = {task.task_id: float(task.weight) for task in instance.tasks}
            fallback_objective = sum(
                weights[task_id] for task_id in fallback_solution.completed_tasks
            )
            _write_initial_checkpoint(
                output,
                instance,
                current_plan,
                fallback_columns,
                fallback_selected,
                fallback_objective,
                "fallback_constructive",
            )
        except Exception:
            _write_initial_checkpoint(
                output,
                instance,
                current_plan,
                [],
                (),
                0.0,
                "fallback_empty",
            )
        current_columns, _source = _catalogue(
            instance,
            current_plan,
            args.catalogue_breadth,
            args.data_seed,
            "joint-lns-parent",
            fragment_strategies=("preference_first", "capacity_first"),
            workers=args.catalogue_workers,
        )
    warm_start_used = False
    if args.warm_solution:
        warm_solution = _read_solution(Path(args.warm_solution))
        warm_errors = validate_solution(instance, warm_solution)
        if warm_errors:
            raise ValueError("invalid warm solution: " + " | ".join(warm_errors[:5]))
        warm_columns = _extract_columns(
            instance,
            "warm-incumbent",
            warm_solution,
            validate_source=False,
            validate_columns=True,
        )
        current_columns = _deduplicate([*current_columns, *warm_columns])
        column_index = {
            (column.task_id, _signature(column.solution)): column_id
            for column_id, column in enumerate(current_columns)
        }
        current_selected = tuple(
            column_index[(column.task_id, _signature(column.solution))]
            for column in warm_columns
        )
        weights = {task.task_id: float(task.weight) for task in instance.tasks}
        current_objective = sum(
            weights[task_id] for task_id in warm_solution.completed_tasks
        )
        warm_start_used = True
    elif direct_constructive:
        current_columns = fallback_columns
        current_selected = fallback_selected
        current_objective = fallback_objective
    else:
        current_selected, current_objective = _initial_search(
            instance,
            current_plan,
            current_columns,
            args.data_seed,
            args.ruin_iterations,
            neighborhood_size=args.neighborhood_size,
            max_fragments=args.max_fragments,
            greedy_only=getattr(args, "greedy_only", False),
            checkpoint=lambda selected, objective, stage: _write_initial_checkpoint(
                output,
                instance,
                current_plan,
                current_columns,
                selected,
                objective,
                stage,
            ),
        )
    initial_search_objective = current_objective
    incumbent_floor = args.incumbent_objective
    configs = [
        config_id
        for config_id in configuration_ids(instance)
        if config_id != "CF-2X3"
    ][:2]
    blocked = set()
    rows = []
    accepted_moves = 0
    for iteration in range(args.iterations):
        capacities = _dynamic_capacities(instance, current_plan)
        episode_target_config = None
        episode_target_task = None
        episode_coverage = 0.0
        episode_displaced_tasks = 0
        if args.graph_mode == "task_first_completion_episode":
            (
                cluster,
                episode_target_config,
                episode_score,
                episode_target_task,
                episode_coverage,
                episode_displaced_tasks,
            ) = _task_first_episode(
                instance,
                current_plan,
                current_columns,
                current_selected,
                configs,
                args.neighborhood_size,
                blocked,
            )
            pressure = defaultdict(float)
            adjacency = defaultdict(lambda: defaultdict(float))
            tasks_by_event = defaultdict(set)
            alternative_score = defaultdict(lambda: defaultdict(float))
            for event_id in cluster:
                pressure[event_id] = episode_score
                tasks_by_event[event_id].add(episode_target_task)
                alternative_score[event_id][episode_target_config] = (
                    episode_score / max(len(cluster), 1)
                )
            edge_count = max(0, len(cluster) - 1)
            unfinished_tasks = len(instance.tasks) - len(
                {current_columns[item].task_id for item in current_selected}
            )
        elif args.graph_mode in (
            "counterfactual_opportunity",
            "counterfactual_completion",
        ):
            (
                pressure,
                adjacency,
                tasks_by_event,
                edge_count,
                alternative_score,
                unfinished_tasks,
            ) = _counterfactual_graph(
                instance,
                current_plan,
                current_columns,
                current_selected,
                completion_aware=args.graph_mode
                == "counterfactual_completion",
            )
        else:
            pressure, adjacency, tasks_by_event, edge_count = _event_graph(
                instance, current_columns, current_selected, capacities
            )
            alternative_score = defaultdict(lambda: defaultdict(float))
            unfinished_tasks = len(instance.tasks) - len(
                {current_columns[item].task_id for item in current_selected}
            )
        if args.graph_mode != "task_first_completion_episode":
            cluster = _cluster(
                ordered_events(instance),
                pressure,
                adjacency,
                args.neighborhood_size,
                blocked,
            )
        if not cluster:
            break
        blocked.update(cluster)
        selected_tasks_in_cluster = {
            task_id for event_id in cluster for task_id in tasks_by_event[event_id]
        }
        cluster_config_scores = {
            config_id: sum(
                alternative_score[event_id].get(config_id, 0.0)
                for event_id in cluster
            )
            for config_id in configs
        }
        candidate_configs = sorted(
            configs,
            key=lambda config_id: (
                cluster_config_scores[config_id], config_id
            ),
            reverse=True,
        )
        if episode_target_config is not None:
            candidate_configs = [episode_target_config]
        iteration_rows = []
        for config_id in candidate_configs:
            child_plan, changed_events = _mutate_cluster(
                instance, current_plan, cluster, config_id
            )
            if not changed_events:
                continue
            destroyed_tasks = {
                current_columns[column_id].task_id
                for column_id in current_selected
                if any(
                    service.event_id in changed_events
                    for service in (
                        *current_columns[column_id].solution.volume_services,
                        *current_columns[column_id].solution.continuous_services,
                    )
                )
            }
            affected_tasks = _opportunity_tasks(
                instance,
                changed_events,
                destroyed_tasks | selected_tasks_in_cluster,
                4 * args.neighborhood_size,
            )
            reusable = [
                column
                for column in current_columns
                if _compatible(column, child_plan)
                and column.task_id not in destroyed_tasks
            ]
            fresh = _conditional_columns(
                instance,
                child_plan,
                affected_tasks,
                args.data_seed + 100 * iteration + len(iteration_rows),
            )
            combined = _deduplicate([*reusable, *fresh])
            mapped = _map_selected(
                current_columns,
                current_selected,
                combined,
                destroyed_tasks,
            )
            selected, objective, solution, errors, moves, evaluated = _repair(
                instance,
                child_plan,
                combined,
                mapped,
                args.data_seed + iteration,
                max(4, min(32, len(affected_tasks) // 2)),
                neighborhood_size=args.neighborhood_size,
                max_fragments=args.max_fragments,
            )
            iteration_rows.append(
                {
                    "iteration": iteration,
                    "config_id": config_id,
                    "graph_nodes": len(pressure),
                    "graph_edges": edge_count,
                    "graph_mode": args.graph_mode,
                    "unfinished_tasks": unfinished_tasks,
                    "counterfactual_cluster_score": cluster_config_scores[
                        config_id
                    ],
                    "episode_target_task": episode_target_task,
                    "episode_coverage": episode_coverage,
                    "episode_displaced_tasks": episode_displaced_tasks,
                    "cluster_events": cluster,
                    "changed_events": len(changed_events),
                    "destroyed_tasks": len(destroyed_tasks),
                    "affected_tasks": len(affected_tasks),
                    "reused_columns": len(reusable),
                    "fresh_conditional_columns": len(fresh),
                    "combined_columns": len(combined),
                    "reuse_rate": len(reusable) / max(1, len(current_columns)),
                    "objective": objective,
                    "feasible": not errors,
                    "errors": errors[:5],
                    "compound_moves": moves,
                    "evaluated_pairs": evaluated,
                    "_state": (child_plan, combined, selected),
                }
            )
        feasible = [row for row in iteration_rows if row["feasible"]]
        best = max(feasible, key=lambda row: row["objective"], default=None)
        accepted = best is not None and best["objective"] > current_objective
        for row in iteration_rows:
            row["accepted"] = accepted and row is best
            row.pop("_state", None) if not row["accepted"] else None
        if accepted:
            current_plan, current_columns, current_selected = best.pop("_state")
            current_objective = best["objective"]
            accepted_moves += 1
        rows.extend(iteration_rows)
    solution = _combine(instance, current_plan, current_columns, current_selected)
    solution.metadata.update({
        "joint_solution": True,
        "strict_joint_semantics": True,
    })
    final_errors = validate_joint_solution(instance, solution)
    summary = {
        "schema": "v4.8-sparse-conflict-joint-lns-0.1",
        "publication_evidence": False,
        "incumbent_floor": incumbent_floor,
        "initial_search_objective": initial_search_objective,
        "search_objective": current_objective,
        "selected_objective": current_objective,
        "gain_over_incumbent": current_objective - incumbent_floor,
        "accepted_joint_moves": accepted_moves,
        "feasible": not final_errors,
        "errors": final_errors[:5],
        "catalogue_workers": args.catalogue_workers,
        "graph_mode": args.graph_mode,
        "base_plan_mode": args.base_plan_mode,
        "pattern_vote_tasks": pattern_vote_tasks,
        "initial_plan_switches": initial_plan_switches,
        "parameters": {
            "max_fragments_F": args.max_fragments,
            "label_budget_B": args.label_budget,
            "catalogue_breadth_C": args.catalogue_breadth,
            "neighborhood_size_K": args.neighborhood_size,
        },
        "warm_start_used": warm_start_used,
        "iterations_requested": args.iterations,
        "iterations_completed": len({row["iteration"] for row in rows}),
        "rows": rows,
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    (output / "final_plan.json").write_text(
        json.dumps(current_plan, indent=2), encoding="utf-8"
    )
    solution_payload = {
        "configurations": [asdict(item) for item in solution.configurations],
        "volume_services": [asdict(item) for item in solution.volume_services],
        "continuous_services": [
            asdict(item) for item in solution.continuous_services
        ],
        "completed_tasks": sorted(solution.completed_tasks),
        "metadata": solution.metadata,
    }
    (output / "final_solution.json").write_text(
        json.dumps(solution_payload, indent=2), encoding="utf-8"
    )
    # Publish the exact post-Stage-I catalogue so the unified stage can reuse
    # it instead of rebuilding the same breadth-C catalogue in a subprocess.
    # The artifact carries hashes for the task file, plan, and incumbent and is
    # validated again by the shared-stage loader before use.
    base_catalogue_path = output / "base_catalogue.json"
    try:
        write_shared_catalogue(
            base_catalogue_path,
            plan=current_plan,
            baseline_plan=output / "final_plan.json",
            baseline_solution=output / "final_solution.json",
            task_path=args.task_path,
            seed=args.data_seed,
            resource_id=args.resource_id,
            task_count=args.task_count,
            max_fragments=args.max_fragments,
            catalogue_breadth=args.catalogue_breadth,
            base_columns=current_columns,
            certificate_columns=[],
            certificate_rows=[],
            generation_s=0.0,
        )
    except Exception:
        # The feasible incumbent remains valid even if artifact publication
        # fails; the outer runner will fall back to the legacy shared build.
        base_catalogue_path = None
    summary["base_catalogue_path"] = (
        str(base_catalogue_path) if base_catalogue_path is not None else None
    )
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
