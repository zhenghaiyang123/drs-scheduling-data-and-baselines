"""Solver-free trajectory-catalogue search operators."""

from __future__ import annotations

import math
import random
import time
from collections import defaultdict
from itertools import combinations

def _greedy_select(
    instance,
    columns,
    capacities,
    seed,
    random_starts=0,
    selection_feasible=None,
    disabled_rankings=(),
):
    """Return the best of several solver-free greedy column packings."""
    tasks = {task.task_id: task for task in instance.tasks}
    normalized_load = []
    for column in columns:
        load = sum(
            amount / max(float(capacities[key]), 1e-9)
            for key, amount in column.loads.items()
        )
        peak = max(
            (
                amount / max(float(capacities[key]), 1e-9)
                for key, amount in column.loads.items()
            ),
            default=0.0,
        )
        normalized_load.append((load, peak))

    rng = random.Random(seed)
    jitter = [rng.random() for _ in columns]
    orderings = [
        sorted(
            range(len(columns)),
            key=lambda i: (
                -tasks[columns[i].task_id].weight,
                normalized_load[i][0],
                normalized_load[i][1],
                columns[i].task_id,
            ),
        ),
        sorted(
            range(len(columns)),
            key=lambda i: (
                -tasks[columns[i].task_id].weight
                / max(normalized_load[i][0], 1e-9),
                -tasks[columns[i].task_id].weight,
                normalized_load[i][1],
            ),
        ),
        sorted(
            range(len(columns)),
            key=lambda i: (
                normalized_load[i][1],
                -tasks[columns[i].task_id].weight,
                normalized_load[i][0],
            ),
        ),
        sorted(
            range(len(columns)),
            key=lambda i: (
                -tasks[columns[i].task_id].weight,
                jitter[i],
                normalized_load[i][0],
            ),
        ),
    ]
    ranking_names = ("weight_first", "weight_to_burden", "low_peak_burden", "randomized_weight")
    if set(disabled_rankings) - set(ranking_names):
        raise ValueError("unknown initial ranking")
    orderings = [order for name, order in zip(ranking_names, orderings) if name not in disabled_rankings]
    betas = (0.0, 0.5, 1.0, 2.0)
    temperatures = (0.05, 0.15, 0.30)
    for start in range(random_starts):
        local_rng = random.Random(seed * 1009 + start)
        beta = betas[start % len(betas)]
        temperature = temperatures[(start // len(betas)) % len(temperatures)]
        noise = [local_rng.gammavariate(1.0, 1.0) for _ in columns]
        orderings.append(
            sorted(
                range(len(columns)),
                key=lambda i: -(
                    math.log1p(tasks[columns[i].task_id].weight)
                    - beta * math.log1p(normalized_load[i][0])
                    + temperature * noise[i]
                ),
            )
        )
    best = ()
    best_objective = -1.0
    best_count = -1
    for order in orderings:
        selected = []
        selected_tasks = set()
        loads = defaultdict(float)
        for column_id in order:
            column = columns[column_id]
            if column.task_id in selected_tasks:
                continue
            if any(
                loads[key] + amount > capacities[key] + 1e-8
                for key, amount in column.loads.items()
            ):
                continue
            if selection_feasible is not None and not selection_feasible(
                (*selected, column_id)
            ):
                continue
            selected.append(column_id)
            selected_tasks.add(column.task_id)
            for key, amount in column.loads.items():
                loads[key] += amount
        objective = sum(tasks[columns[i].task_id].weight for i in selected)
        if (
            objective > best_objective + 1e-9
            or (abs(objective - best_objective) <= 1e-9 and len(selected) > best_count)
        ):
            best_objective = objective
            best_count = len(selected)
            best = tuple(selected)
    return best, float(best_objective), len(orderings)


def _ejection_search(
    instance,
    columns,
    capacities,
    initial_selected,
    *,
    max_ejections,
    conflict_cap,
    max_iterations,
    deadline=None,
    selection_feasible=None,
    pair_conflicts=None,
):
    """Insert a pattern by removing a bounded set of lower-value conflicts."""
    tasks = {task.task_id: task for task in instance.tasks}
    weights = {task_id: float(task.weight) for task_id, task in tasks.items()}
    selected = set(map(int, initial_selected))
    normalized = [
        sum(
            amount / max(float(capacities[key]), 1e-9)
            for key, amount in column.loads.items()
        )
        for column in columns
    ]
    def selected_state():
        loads = defaultdict(float)
        by_task = {}
        by_key = defaultdict(set)
        for column_id in selected:
            column = columns[column_id]
            by_task[column.task_id] = column_id
            for key, amount in column.loads.items():
                loads[key] += amount
                if amount > 0:
                    by_key[key].add(column_id)
        return loads, by_task, by_key

    accepted = 0
    evaluated_moves = 0
    for _iteration in range(max_iterations):
        if deadline is not None and time.monotonic() >= deadline:
            break
        loads, by_task, by_key = selected_state()
        best_move = None
        best_gain = 1e-9
        for add_id, column in enumerate(columns):
            if deadline is not None and time.monotonic() >= deadline:
                break
            if add_id in selected:
                continue
            # Single-pattern ejection inserts an unfinished task.  Replacing
            # the selected pattern of an already completed task has zero task
            # value gain (and belongs to the alternative-shift operator), so
            # evaluating those moves only repeats expensive switching checks.
            if column.task_id in by_task:
                continue
            conflict_ids = set()
            for key, amount in column.loads.items():
                if loads[key] + amount > capacities[key] + 1e-8:
                    conflict_ids.update(by_key[key])
            if pair_conflicts is not None:
                conflict_ids.update(
                    column_id
                    for column_id in pair_conflicts[add_id]
                    if column_id in selected
                )
            optional = sorted(
                conflict_ids,
                key=lambda column_id: (
                    weights[columns[column_id].task_id],
                    -sum(
                        min(columns[column_id].loads.get(key, 0.0), amount)
                        for key, amount in column.loads.items()
                    ),
                    column_id,
                ),
            )[:conflict_cap]
            depth_limit = min(max_ejections, len(optional))
            for remove_count in range(0, depth_limit + 1):
                if deadline is not None and time.monotonic() >= deadline:
                    break
                for extra in combinations(optional, remove_count):
                    if deadline is not None and time.monotonic() >= deadline:
                        break
                    removed = set(extra)
                    evaluated_moves += 1
                    if any(
                        loads[key]
                        - sum(
                            columns[column_id].loads.get(key, 0.0)
                            for column_id in removed
                        )
                        + amount
                        > capacities[key] + 1e-8
                        for key, amount in column.loads.items()
                    ):
                        continue
                    gain = weights[column.task_id] - sum(
                        weights[columns[column_id].task_id]
                        for column_id in removed
                    )
                    # The gain test is independent of switching feasibility
                    # and is substantially cheaper.  Applying it first is an
                    # exact dominance filter, not a change to the neighborhood.
                    if gain <= best_gain:
                        continue
                    candidate_selected = (selected - removed) | {add_id}
                    if (
                        selection_feasible is not None
                        and not selection_feasible(candidate_selected)
                    ):
                        continue
                    best_gain = gain
                    best_move = (add_id, removed)
        if best_move is None:
            break
        add_value, removed = best_move
        selected.difference_update(removed)
        if isinstance(add_value, tuple):
            selected.update(add_value)
        else:
            selected.add(add_value)
        accepted += 1
    objective = sum(weights[columns[i].task_id] for i in selected)
    return tuple(sorted(selected)), objective, accepted, evaluated_moves

def _alternative_shift_search(
    instance,
    columns,
    capacities,
    initial_selected,
    *,
    conflict_cap,
    max_iterations,
    deadline=None,
    selection_feasible=None,
    pair_conflicts=None,
):
    """Solver-free insertion where a conflicting blocker is shifted to an
    alternative catalogue column of the same task instead of ejected.

    The classic ejection move keeps the two-task atomic resource model but
    resolves an insertion conflict by *removing* the blocker.  This operator
    first tries to *re-slot* the blocker onto a different strict column of the
    same task (a different time placement or completion pattern already in the
    catalogue).  The blocker's task stays served while its resource footprint
    changes, so the insert gains weight without sacrificing the blocker.
    Only strictly positive gains are accepted; a pure re-slot that does not
    admit a new task is deliberately rejected (no churn).
    """
    tasks = {task.task_id: task for task in instance.tasks}
    weights = {
        task_id: float(task.weight) for task_id, task in tasks.items()
    }
    selected = set(map(int, initial_selected))
    by_task_cols = defaultdict(list)
    for column_id, column in enumerate(columns):
        by_task_cols[column.task_id].append(column_id)

    accepted = 0
    evaluated = 0
    for _iteration in range(max_iterations):
        if deadline is not None and time.monotonic() >= deadline:
            break
        loads = defaultdict(float)
        by_task = {}
        by_key = defaultdict(set)
        for column_id in selected:
            column = columns[column_id]
            by_task[column.task_id] = column_id
            for key, amount in column.loads.items():
                loads[key] += amount
                if amount > 0:
                    by_key[key].add(column_id)
        best_move = None
        best_gain = 1e-9
        for add_id, column in enumerate(columns):
            if deadline is not None and time.monotonic() >= deadline:
                break
            if add_id in selected:
                continue
            if column.task_id in by_task:
                continue
            conflict_ids = set()
            for key, amount in column.loads.items():
                if loads[key] + amount > capacities[key] + 1e-8:
                    conflict_ids.update(by_key[key])
            if pair_conflicts is not None:
                conflict_ids.update(
                    column_id
                    for column_id in pair_conflicts[add_id]
                    if column_id in selected
                )
            if not conflict_ids:
                continue
            core = sorted(
                conflict_ids,
                key=lambda column_id: (
                    weights[columns[column_id].task_id],
                    column_id,
                ),
            )[:conflict_cap]
            for blocker_id in core:
                if deadline is not None and time.monotonic() >= deadline:
                    break
                blocker = columns[blocker_id]
                for alt_id in by_task_cols[blocker.task_id]:
                    if deadline is not None and time.monotonic() >= deadline:
                        break
                    if alt_id == blocker_id or alt_id in selected:
                        continue
                    evaluated += 1
                    alt = columns[alt_id]
                    feasible = True
                    keys = set(column.loads) | set(alt.loads)
                    for key in keys:
                        residual = (
                            loads[key]
                            - blocker.loads.get(key, 0.0)
                            + alt.loads.get(key, 0.0)
                        )
                        if residual + column.loads.get(key, 0.0) > capacities[key] + 1e-8:
                            feasible = False
                            break
                    if not feasible:
                        continue
                    candidate_selected = (
                        selected - {blocker_id}
                    ) | {alt_id, add_id}
                    if (
                        selection_feasible is not None
                        and not selection_feasible(candidate_selected)
                    ):
                        continue
                    gain = weights[column.task_id]
                    if gain > best_gain:
                        best_gain = gain
                        best_move = (add_id, blocker_id, alt_id)
        if best_move is None:
            break
        add_id, blocker_id, alt_id = best_move
        selected.difference_update((blocker_id,))
        selected.add(alt_id)
        selected.add(add_id)
        accepted += 1
    objective = sum(weights[columns[i].task_id] for i in selected)
    return tuple(sorted(selected)), objective, accepted, evaluated


def _ruin_recreate(
    instance,
    columns,
    capacities,
    initial_selected,
    *,
    iterations,
    ruin_size,
    seed,
    deadline=None,
    selection_feasible=None,
):
    """Solver-free iterated greedy search with sparse ruin and reconstruction."""
    weights = {task.task_id: float(task.weight) for task in instance.tasks}
    normalized = [
        sum(
            amount / max(float(capacities[key]), 1e-9)
            for key, amount in column.loads.items()
        )
        for column in columns
    ]
    reconstruction_footprint = normalized
    rng = random.Random(700001 + seed + 31 * ruin_size)

    def objective(selected):
        return sum(weights[columns[i].task_id] for i in selected)

    current = set(map(int, initial_selected))
    current_objective = objective(current)
    best = set(current)
    best_objective = current_objective
    accepted = 0
    for iteration in range(iterations):
        if deadline is not None and time.monotonic() >= deadline:
            break
        candidate = set(current)
        if not candidate:
            break
        removable = list(candidate)
        if iteration % 3 == 0:
            removable.sort(
                key=lambda i: (
                    weights[columns[i].task_id]
                    / max(reconstruction_footprint[i], 1e-9),
                    rng.random(),
                )
            )
            removed = removable[: min(ruin_size, len(removable))]
        else:
            removed = rng.sample(
                removable, min(ruin_size, len(removable))
            )
        candidate.difference_update(removed)
        loads = defaultdict(float)
        selected_tasks = set()
        for column_id in candidate:
            column = columns[column_id]
            selected_tasks.add(column.task_id)
            for key, amount in column.loads.items():
                loads[key] += amount
        beta = (0.0, 0.5, 1.0, 2.0)[iteration % 4]
        temperature = (0.08, 0.20, 0.40)[iteration % 3]
        order = sorted(
            range(len(columns)),
            key=lambda i: -(
                math.log1p(weights[columns[i].task_id])
                - beta * math.log1p(reconstruction_footprint[i])
                + temperature * rng.gammavariate(1.0, 1.0)
            ),
        )
        for column_id in order:
            if deadline is not None and time.monotonic() >= deadline:
                break
            column = columns[column_id]
            if column.task_id in selected_tasks:
                continue
            if any(
                loads[key] + amount > capacities[key] + 1e-8
                for key, amount in column.loads.items()
            ):
                continue
            if selection_feasible is not None and not selection_feasible(
                candidate | {column_id}
            ):
                continue
            candidate.add(column_id)
            selected_tasks.add(column.task_id)
            for key, amount in column.loads.items():
                loads[key] += amount
        candidate_objective = objective(candidate)
        anneal = max(0.25, 8.0 * (1.0 - iteration / max(iterations, 1)))
        accept = candidate_objective >= current_objective
        if not accept:
            accept = rng.random() < math.exp(
                (candidate_objective - current_objective) / anneal
            )
        if accept:
            current = candidate
            current_objective = candidate_objective
            accepted += 1
        if candidate_objective > best_objective:
            best = candidate
            best_objective = candidate_objective
    return tuple(sorted(best)), best_objective, accepted
