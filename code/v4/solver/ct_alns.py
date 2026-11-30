"""Configuration-transition-aware adaptive large-neighborhood search."""

from __future__ import annotations

import copy
import math
import random
import time

from ..compact_model import CompactModel
from ..domain import V4Instance
from ..objective import objective_tuple
from ..solution import V4Solution
from .destroy_operators import (
    destroy_code_frequency_conflict,
    destroy_configuration_episode,
    destroy_random,
    destroy_tasks,
    destroy_transition_hotspot,
)
from .certificates import (
    build_certificate_guided_solution,
    counterfactual_blocker_bundles,
)
from .exact_repair import (
    ExactRepairGate,
    exact_repair_allowed,
    restricted_dvt_exact_repair,
    select_exact_neighborhood,
)
from .knowledge import build_knowledge_profiles
from .repair_operators import (
    greedy_repair,
    stochastic_repair,
    target_first_repair,
)
from .telemetry import SearchTelemetry


def solve_ct_alns(
    instance: V4Instance,
    *,
    max_iterations: int = 500,
    seed: int = 42,
    time_limit_s: float = 60.0,
    patience_s: float | None = None,
    use_exact_repair: bool = True,
    initial_solution: V4Solution | None = None,
    telemetry: SearchTelemetry | None = None,
) -> tuple[V4Solution, SearchTelemetry]:
    """Solve one V4.1 instance under a wall-clock budget with early-stop.

    ``time_limit_s`` is the hard upper bound.  ``patience_s`` (default ``None``
    disables early-stop) quits the search when no improving best has been found
    for at least that many wall-clock seconds; the search also exits immediately
    if an optimal solution (all tasks completed) is reached.

    ``use_exact_repair=False`` is the publication ablation.  The group runner
    may supply the same fresh initial solution to both variants; this function
    deep-copies it so one search cannot mutate the other's starting state.
    """
    if time_limit_s < 0:
        raise ValueError("time_limit_s must be nonnegative")
    if patience_s is not None and patience_s <= 0:
        raise ValueError("patience_s must be positive when provided")
    telemetry = telemetry or SearchTelemetry()
    started = time.perf_counter()
    deadline = started + time_limit_s
    profile_started = time.perf_counter()
    profiles = build_knowledge_profiles(instance)
    telemetry.stage1_profile_time_s += time.perf_counter() - profile_started
    initial = (
        copy.deepcopy(initial_solution)
        if initial_solution is not None
        else build_certificate_guided_solution(
            instance, telemetry=telemetry, profiles=profiles
        )
    )
    CompactModel(instance).validate(initial)
    initial_objective = objective_tuple(instance.tasks, initial.completed_tasks)
    best_solution = current = initial
    best_objective = current_objective = initial_objective
    best_time = 0.0
    rng = random.Random(seed)
    stagnation = 0
    temperature = 1.0
    destroy_weights = {
        "certificate": 1.0,
        "configuration": 1.0,
        "transition": 1.0,
        "frequency": 1.0,
        "random": 1.0,
    }
    repair_weights = {
        "target_first": 1.0,
        "stochastic": 1.0,
        "greedy": 1.0,
    }
    block_frequency = {
        block.block_id: block.frequency_slice
        for library in instance.configurations.values()
        for config in library
        for block in config.service_blocks
    }
    frequencies = sorted(set(block_frequency.values()))
    for _ in range(max(0, max_iterations - 1)):
        elapsed = time.perf_counter() - started
        if elapsed >= time_limit_s:
            telemetry.early_stop_reason = "time_limit"
            break
        # All tasks completed – the positive-weight completion objective cannot improve.
        if len(best_solution.completed_tasks) == len(instance.tasks):
            telemetry.early_stop_reason = "optimal"
            break
        # Patience-based early stop: no global improvement for patience_s.
        exact_opportunity_observed = (
            not use_exact_repair or telemetry.exact_attempts > 0
        )
        if (
            patience_s is not None
            and exact_opportunity_observed
            and elapsed - best_time >= patience_s
        ):
            telemetry.early_stop_reason = "patience"
            break
        telemetry.iterations += 1
        if stagnation >= 100:
            current = copy.deepcopy(initial)
            current_objective = initial_objective
            stagnation = 0
            temperature = 1.0
        task_ids = sorted(current.completed_tasks)
        removed: set[str] = set()
        destroy_name = "random"
        repair_name = "greedy"
        if task_ids:
            remove_count = max(1, min(len(task_ids), max(1, len(task_ids) // 3)))
            removed = set(rng.sample(task_ids, remove_count))
            destroy_name = rng.choices(
                list(destroy_weights), weights=list(destroy_weights.values()), k=1
            )[0]
            target_task_id = None
            if destroy_name == "certificate":
                missing = [
                    task
                    for task in instance.tasks
                    if task.task_id not in current.completed_tasks
                ]
                missing.sort(
                    key=lambda task: (
                        -task.weight,
                        -profiles[task.task_id].opportunity_load,
                        task.task_id,
                    )
                )
                target = missing[0] if missing else None
                telemetry.certificate_attempts += int(target is not None)
                bundles = (
                    counterfactual_blocker_bundles(
                        instance,
                        current,
                        target,
                        profiles[target.task_id],
                        candidate_cap=max(4, min(8, remove_count * 2)),
                        deadline=deadline,
                    )
                    if target is not None
                    else ()
                )
                if bundles:
                    telemetry.certificate_positive_relief += 1
                    removed = set(bundles[0].task_ids)
                    telemetry.certificate_removed_tasks += len(removed)
                    target_task_id = target.task_id
                    candidate = destroy_tasks(
                        current,
                        removed,
                        instance=instance,
                        clear_stale=True,
                        telemetry=telemetry,
                        counter="configuration_destroy_selected",
                    )
                    repair_name = "target_first"
                    preferences = {
                        task_id: profile.preferred_configurations
                        for task_id, profile in profiles.items()
                    }
                    candidate = target_first_repair(
                        instance,
                        candidate,
                        target_task_id,
                        config_preferences=preferences,
                        task_ids=removed | {target_task_id},
                        telemetry=telemetry,
                    )
                    telemetry.certificate_target_recovered += int(
                        target_task_id in candidate.completed_tasks
                    )
                else:
                    destroy_name = "random"
                    candidate = destroy_random(
                        current, removed, telemetry=telemetry
                    )
            elif destroy_name == "configuration" and current.configurations:
                selected_assignment = rng.choice(list(current.configurations))
                candidate = destroy_configuration_episode(
                    current,
                    selected_assignment.config_id,
                    event_id=selected_assignment.event_id,
                    event_order=tuple(
                        event.event_id
                        for event in sorted(
                            instance.events, key=lambda item: item.start_s
                        )
                    ),
                    instance=instance,
                    telemetry=telemetry,
                )
            elif destroy_name == "transition":
                candidate = destroy_transition_hotspot(
                    current, removed, telemetry=telemetry
                )
            elif destroy_name == "frequency" and frequencies:
                candidate = destroy_code_frequency_conflict(
                    current,
                    frequency_slice=rng.choice(frequencies),
                    block_frequency=block_frequency,
                    telemetry=telemetry,
                )
            else:
                destroy_name = "random"
                candidate = destroy_random(current, removed, telemetry=telemetry)
            if target_task_id is None:
                ordinary_repairs = ("stochastic", "greedy")
                repair_name = rng.choices(
                    ordinary_repairs,
                    weights=[repair_weights[name] for name in ordinary_repairs],
                    k=1,
                )[0]
                if repair_name == "stochastic":
                    candidate = stochastic_repair(
                        instance,
                        candidate,
                        telemetry=telemetry,
                        seed=rng.randint(0, 2**31 - 1),
                    )
                else:
                    candidate = greedy_repair(
                        instance, candidate, telemetry=telemetry
                    )
        else:
            candidate = copy.deepcopy(initial)
        candidate_objective = objective_tuple(instance.tasks, candidate.completed_tasks)
        score = 0.0
        if candidate_objective > best_objective:
            best_solution, best_objective = candidate, candidate_objective
            current, current_objective = candidate, candidate_objective
            telemetry.accepted_moves += 1
            telemetry.improving_moves += 1
            telemetry.best_improvements += 1
            stagnation = 0
            best_time = time.perf_counter() - started
            score = 5.0
        elif candidate_objective > current_objective:
            current, current_objective = candidate, candidate_objective
            telemetry.accepted_moves += 1
            stagnation = 0
            score = 2.0
        elif candidate_objective == current_objective:
            current = candidate
            telemetry.accepted_moves += 1
            stagnation += 1
            score = 0.5
        else:
            stagnation += 1
            temperature = max(0.001, temperature * 0.995)
            delta = (candidate_objective[0] - current_objective[0]) / max(
                abs(current_objective[0]), 1.0
            )
            if rng.random() < math.exp(delta / temperature):
                current, current_objective = candidate, candidate_objective
                telemetry.accepted_moves += 1
                score = 0.1
        destroy_weights[destroy_name] = (
            0.8 * destroy_weights[destroy_name] + 0.2 * max(score, 0.1)
        )
        repair_weights[repair_name] = (
            0.8 * repair_weights[repair_name] + 0.2 * max(score, 0.1)
        )
        if use_exact_repair:
            neighborhood_task_ids, neighborhood_event_ids = select_exact_neighborhood(
                instance, best_solution, removed, task_cap=40, event_cap=200
            )
            candidate_weights = tuple(
                task.weight
                for task in instance.tasks
                if task.task_id in neighborhood_task_ids
                and task.task_id not in best_solution.completed_tasks
            )
            gate = ExactRepairGate(
                stagnation_iterations=stagnation,
                remaining_time_s=max(
                    0.0, time_limit_s - (time.perf_counter() - started)
                ),
                neighborhood_tasks=len(neighborhood_task_ids),
                neighborhood_events=len(neighborhood_event_ids),
                incumbent=best_objective[0],
                candidate_weights=candidate_weights,
            )
            if exact_repair_allowed(gate, telemetry=telemetry):
                repaired = restricted_dvt_exact_repair(
                    instance,
                    best_solution,
                    neighborhood_task_ids,
                    candidate_event_ids=neighborhood_event_ids,
                    time_limit_s=min(2.0, 0.25 * gate.remaining_time_s),
                    telemetry=telemetry,
                )
                stagnation = 0
                if repaired is not None:
                    repaired_objective = objective_tuple(
                        instance.tasks, repaired.completed_tasks
                    )
                    if repaired_objective > best_objective:
                        best_solution, best_objective = repaired, repaired_objective
                        current, current_objective = repaired, repaired_objective
                        telemetry.exact_improving += 1
                        telemetry.best_improvements += 1
                        stagnation = 0
                        best_time = time.perf_counter() - started
    else:
        telemetry.early_stop_reason = "max_iterations"
    if telemetry.early_stop_reason is None:
        # Defensive fallback for future loop exit paths.
        telemetry.early_stop_reason = "max_iterations"
    telemetry.time_to_best = best_time
    best_solution.metadata.update(
        {
            "destroy_weights": destroy_weights,
            "repair_weights": repair_weights,
            "max_iterations": max_iterations,
            "time_limit_s": time_limit_s,
            "patience_s": patience_s,
            "early_stop_reason": telemetry.early_stop_reason,
            "use_exact_repair": use_exact_repair,
            "algorithm_version": "v4.3-certificate-ct-alns-prototype-0.1",
            "initial_objective": initial_objective[0],
        }
    )
    CompactModel(instance).validate(best_solution)
    return best_solution, telemetry
