"""Stage II: knowledge-driven adaptive variable neighborhood search (KDC-AVNS)."""

from __future__ import annotations

import copy
import math
import random
import time
from collections import defaultdict

from ..compact_model import CompactModel
from ..domain import MissionTask, V4Instance
from ..objective import objective_tuple
from ..service_rules import EPS, fragment_count
from ..solution import V4Solution
from .certificates import counterfactual_blocker_bundles
from .destroy_operators import (
    destroy_code_frequency_conflict,
    destroy_configuration_episode,
    destroy_tasks,
)
from .exact_repair import (
    ExactRepairGate,
    exact_repair_allowed,
    restricted_dvt_exact_repair,
    select_exact_neighborhood,
)
from .kdc import build_kdc_solution
from .knowledge import TaskOpportunityProfile, build_knowledge_profiles
from .repair_operators import (
    greedy_repair,
    knowledge_repair,
    stochastic_repair,
    target_first_repair,
)
from .telemetry import SearchTelemetry


DESTROY_OPERATORS = (
    "certificate",
    "configuration_episode",
    "transition_hotspot",
    "fragment_chain",
    "low_efficiency",
    "frequency_conflict",
    "random",
)
REPAIR_OPERATORS = ("knowledge", "stochastic", "greedy")
DEFAULT_NEIGHBORHOOD_FRACTIONS = (0.05, 0.10, 0.20, 0.30)
ALGORITHM_VERSION = "kdc-avns-20260727-v1"



def _service_maps(solution: V4Solution):
    duration: defaultdict[str, float] = defaultdict(float)
    events: defaultdict[str, set[str]] = defaultdict(set)
    blocks: defaultdict[str, set[str]] = defaultdict(set)
    for service in (*solution.volume_services, *solution.continuous_services):
        duration[service.task_id] += service.duration_s
        events[service.task_id].add(service.event_id)
        blocks[service.task_id].add(service.block_id)
    return duration, events, blocks



def _random_ids(task_ids: list[str], count: int, rng: random.Random) -> set[str]:
    if not task_ids:
        return set()
    return set(rng.sample(task_ids, min(count, len(task_ids))))



def _low_efficiency_ids(
    instance: V4Instance, solution: V4Solution, count: int
) -> set[str]:
    task_map = {task.task_id: task for task in instance.tasks}
    duration, _, _ = _service_maps(solution)
    ranked = sorted(
        solution.completed_tasks,
        key=lambda task_id: (
            task_map[task_id].weight / max(duration[task_id], EPS),
            task_map[task_id].weight,
            task_id,
        ),
    )
    return set(ranked[:count])



def _fragment_chain_ids(
    instance: V4Instance, solution: V4Solution, count: int
) -> set[str]:
    task_map = {task.task_id: task for task in instance.tasks}
    _, events, _ = _service_maps(solution)
    volume = [
        task_id
        for task_id in solution.completed_tasks
        if task_map[task_id].kind == "volume"
    ]
    if not volume:
        return _low_efficiency_ids(instance, solution, count)
    target = max(
        volume,
        key=lambda task_id: (
            fragment_count(solution.volume_services, task_id),
            len(events[task_id]),
            -task_map[task_id].weight,
            task_id,
        ),
    )
    overlapping = sorted(
        (task_id for task_id in solution.completed_tasks if events[task_id] & events[target]),
        key=lambda task_id: (
            task_id != target,
            task_map[task_id].weight,
            task_id,
        ),
    )
    return set(overlapping[:count])



def _transition_hotspot_ids(
    instance: V4Instance, solution: V4Solution, count: int
) -> set[str]:
    event_order = {
        event.event_id: index
        for index, event in enumerate(sorted(instance.events, key=lambda item: item.start_s))
    }
    assignments = sorted(
        solution.configurations,
        key=lambda item: event_order.get(item.event_id, 10**9),
    )
    transition_map = {
        (item.from_config, item.to_config): item.preparation_s
        for item in instance.transitions
    }
    _, task_events, _ = _service_maps(solution)
    candidates: list[tuple[float, str, str]] = []
    for left, right in zip(assignments, assignments[1:]):
        if left.config_id == right.config_id:
            continue
        preparation = transition_map.get((left.config_id, right.config_id), 0.0)
        load = sum(
            left.event_id in events or right.event_id in events
            for events in task_events.values()
        )
        candidates.append((preparation + load, left.event_id, right.event_id))
    if not candidates:
        return _low_efficiency_ids(instance, solution, count)
    _, left_event, right_event = max(candidates)
    task_map = {task.task_id: task for task in instance.tasks}
    affected = sorted(
        (
            task_id
            for task_id in solution.completed_tasks
            if {left_event, right_event} & task_events[task_id]
        ),
        key=lambda task_id: (task_map[task_id].weight, task_id),
    )
    return set(affected[:count])



def _critical_missing_tasks(
    instance: V4Instance,
    solution: V4Solution,
    profiles: dict[str, TaskOpportunityProfile],
) -> list[MissionTask]:
    return sorted(
        (
            task
            for task in instance.tasks
            if task.task_id not in solution.completed_tasks
        ),
        key=lambda task: (
            -task.weight,
            -(
                profiles[task.task_id].opportunity_load
                if math.isfinite(profiles[task.task_id].opportunity_load)
                else 1e12
            ),
            -profiles[task.task_id].conflict_exposure,
            task.deadline_s,
            task.task_id,
        ),
    )



def solve_kdc_avns(
    instance: V4Instance,
    *,
    max_iterations: int = 500,
    seed: int = 42,
    time_limit_s: float = 60.0,
    patience_s: float | None = None,
    use_exact_repair: bool = True,
    initial_solution: V4Solution | None = None,
    telemetry: SearchTelemetry | None = None,
    neighborhood_fractions: tuple[float, ...] = DEFAULT_NEIGHBORHOOD_FRACTIONS,
    level_patience: int = 20,
) -> tuple[V4Solution, SearchTelemetry]:
    """Improve a KDC incumbent with adaptive operators and variable sizes."""

    if time_limit_s < 0:
        raise ValueError("time_limit_s must be nonnegative")
    if patience_s is not None and patience_s <= 0:
        raise ValueError("patience_s must be positive when provided")
    if not neighborhood_fractions or any(
        fraction <= 0 or fraction > 1 for fraction in neighborhood_fractions
    ):
        raise ValueError("neighborhood fractions must be in (0, 1]")
    if level_patience < 1:
        raise ValueError("level_patience must be positive")

    telemetry = telemetry or SearchTelemetry()
    started = time.perf_counter()
    deadline = started + time_limit_s
    profile_started = time.perf_counter()
    profiles = build_knowledge_profiles(instance)
    telemetry.stage1_profile_time_s += time.perf_counter() - profile_started
    initial = (
        copy.deepcopy(initial_solution)
        if initial_solution is not None
        else build_kdc_solution(instance, telemetry=telemetry, profiles=profiles)
    )
    CompactModel(instance).validate(initial)

    best_solution = copy.deepcopy(initial)
    current = copy.deepcopy(initial)
    best_objective = objective_tuple(instance.tasks, best_solution.completed_tasks)
    current_objective = best_objective
    best_time = 0.0
    rng = random.Random(seed)
    temperature = 1.0
    level = 0
    level_stagnation = 0
    global_stagnation = 0
    destroy_weights = {name: 1.0 for name in DESTROY_OPERATORS}
    repair_weights = {name: 1.0 for name in REPAIR_OPERATORS}
    block_frequency = {
        block.block_id: block.frequency_slice
        for library in instance.configurations.values()
        for config in library
        for block in config.service_blocks
    }
    frequencies = sorted(set(block_frequency.values()))
    preferences = {
        task_id: profile.preferred_configurations
        for task_id, profile in profiles.items()
    }

    for _ in range(max_iterations):
        elapsed = time.perf_counter() - started
        if elapsed >= time_limit_s:
            telemetry.early_stop_reason = "time_limit"
            break
        if len(best_solution.completed_tasks) == len(instance.tasks):
            telemetry.early_stop_reason = "optimal"
            break
        if patience_s is not None and elapsed - best_time >= patience_s:
            telemetry.early_stop_reason = "patience"
            break

        telemetry.iterations += 1
        telemetry.neighborhood_level = level
        task_ids = sorted(current.completed_tasks)
        remove_count = max(
            1,
            math.ceil(neighborhood_fractions[level] * max(len(task_ids), 1)),
        )
        destroy_name = rng.choices(
            list(destroy_weights), weights=list(destroy_weights.values()), k=1
        )[0]
        repair_name = "knowledge"
        target_task_id: str | None = None
        removed: set[str] = set()

        if destroy_name == "certificate":
            telemetry.certificate_destroy_selected += 1
            missing = _critical_missing_tasks(instance, current, profiles)
            target = missing[0] if missing else None
            telemetry.certificate_attempts += int(target is not None)
            bundles = (
                counterfactual_blocker_bundles(
                    instance,
                    current,
                    target,
                    profiles[target.task_id],
                    candidate_cap=max(4, min(12, remove_count * 2)),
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
                    telemetry=None,
                )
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
                repair_name = "target_first"
            else:
                destroy_name = "low_efficiency"

        if target_task_id is None:
            if destroy_name == "configuration_episode" and current.configurations:
                telemetry.configuration_destroy_selected += 1
                selected = rng.choice(list(current.configurations))
                candidate = destroy_configuration_episode(
                    current,
                    selected.config_id,
                    event_id=selected.event_id,
                    event_order=tuple(
                        event.event_id
                        for event in sorted(instance.events, key=lambda item: item.start_s)
                    ),
                    instance=instance,
                    telemetry=None,
                )
                removed = set(current.completed_tasks) - set(candidate.completed_tasks)
            elif destroy_name == "transition_hotspot":
                telemetry.transition_destroy_selected += 1
                removed = _transition_hotspot_ids(instance, current, remove_count)
                candidate = destroy_tasks(
                    current, removed, instance=instance, clear_stale=True, telemetry=None
                )
            elif destroy_name == "fragment_chain":
                telemetry.fragment_destroy_selected += 1
                removed = _fragment_chain_ids(instance, current, remove_count)
                candidate = destroy_tasks(
                    current, removed, instance=instance, clear_stale=True, telemetry=None
                )
            elif destroy_name == "low_efficiency":
                telemetry.low_efficiency_destroy_selected += 1
                removed = _low_efficiency_ids(instance, current, remove_count)
                candidate = destroy_tasks(
                    current, removed, instance=instance, clear_stale=True, telemetry=None
                )
            elif destroy_name == "frequency_conflict" and frequencies:
                telemetry.code_frequency_destroy_selected += 1
                candidate = destroy_code_frequency_conflict(
                    current,
                    frequency_slice=rng.choice(frequencies),
                    block_frequency=block_frequency,
                    telemetry=None,
                )
                removed = set(current.completed_tasks) - set(candidate.completed_tasks)
            else:
                destroy_name = "random"
                telemetry.random_destroy_selected += 1
                removed = _random_ids(task_ids, remove_count, rng)
                candidate = destroy_tasks(
                    current, removed, instance=instance, clear_stale=True, telemetry=None
                )

            repair_name = rng.choices(
                list(repair_weights), weights=list(repair_weights.values()), k=1
            )[0]
            if repair_name == "knowledge":
                candidate = knowledge_repair(
                    instance,
                    candidate,
                    profiles,
                    strategy="balanced_rank",
                    telemetry=telemetry,
                )
            elif repair_name == "stochastic":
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

        CompactModel(instance).validate(candidate)
        candidate_objective = objective_tuple(
            instance.tasks, candidate.completed_tasks
        )
        score = 0.0
        improved_best = candidate_objective > best_objective
        if improved_best:
            best_solution = copy.deepcopy(candidate)
            best_objective = candidate_objective
            current = candidate
            current_objective = candidate_objective
            telemetry.accepted_moves += 1
            telemetry.improving_moves += 1
            telemetry.best_improvements += 1
            level = 0
            level_stagnation = 0
            global_stagnation = 0
            telemetry.neighborhood_resets += 1
            best_time = time.perf_counter() - started
            score = 5.0
        elif candidate_objective > current_objective:
            current = candidate
            current_objective = candidate_objective
            telemetry.accepted_moves += 1
            level_stagnation = 0
            global_stagnation = 0
            score = 2.0
        elif candidate_objective == current_objective:
            current = candidate
            telemetry.accepted_moves += 1
            level_stagnation += 1
            global_stagnation += 1
            score = 0.5
        else:
            level_stagnation += 1
            global_stagnation += 1
            temperature = max(0.001, temperature * 0.995)
            delta = (candidate_objective[0] - current_objective[0]) / max(
                abs(current_objective[0]), 1.0
            )
            if rng.random() < math.exp(delta / temperature):
                current = candidate
                current_objective = candidate_objective
                telemetry.accepted_moves += 1
                score = 0.1

        destroy_weights[destroy_name] = (
            0.8 * destroy_weights[destroy_name] + 0.2 * max(score, 0.1)
        )
        if repair_name in repair_weights:
            repair_weights[repair_name] = (
                0.8 * repair_weights[repair_name] + 0.2 * max(score, 0.1)
            )

        if level_stagnation >= level_patience:
            if level + 1 < len(neighborhood_fractions):
                level += 1
                telemetry.neighborhood_expansions += 1
            else:
                current = copy.deepcopy(best_solution)
                current_objective = best_objective
                level = 0
                temperature = 1.0
                telemetry.neighborhood_restarts += 1
            level_stagnation = 0

        if use_exact_repair and global_stagnation >= 8:
            neighborhood_task_ids, neighborhood_event_ids = select_exact_neighborhood(
                instance,
                best_solution,
                removed,
                task_cap=40,
                event_cap=200,
            )
            candidate_weights = tuple(
                task.weight
                for task in instance.tasks
                if task.task_id in neighborhood_task_ids
                and task.task_id not in best_solution.completed_tasks
            )
            gate = ExactRepairGate(
                stagnation_iterations=global_stagnation,
                remaining_time_s=max(0.0, deadline - time.perf_counter()),
                neighborhood_tasks=len(neighborhood_task_ids),
                neighborhood_events=len(neighborhood_event_ids),
                incumbent=best_objective[0],
                candidate_weights=candidate_weights,
                threshold=8,
                minimum_budget_s=2.0,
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
                global_stagnation = 0
                if repaired is not None:
                    repaired_objective = objective_tuple(
                        instance.tasks, repaired.completed_tasks
                    )
                    if repaired_objective > best_objective:
                        best_solution = copy.deepcopy(repaired)
                        current = repaired
                        best_objective = repaired_objective
                        current_objective = repaired_objective
                        telemetry.exact_improving += 1
                        telemetry.best_improvements += 1
                        level = 0
                        level_stagnation = 0
                        telemetry.neighborhood_resets += 1
                        best_time = time.perf_counter() - started
    else:
        telemetry.early_stop_reason = "max_iterations"

    if telemetry.early_stop_reason is None:
        telemetry.early_stop_reason = "max_iterations"
    telemetry.time_to_best = best_time
    best_solution.metadata.update(
        {
            "stage_2": "adaptive_variable_neighborhood_search",
            "algorithm_version": ALGORITHM_VERSION,
            "destroy_weights": destroy_weights,
            "repair_weights": repair_weights,
            "neighborhood_fractions": list(neighborhood_fractions),
            "level_patience": level_patience,
            "max_iterations": max_iterations,
            "time_limit_s": time_limit_s,
            "patience_s": patience_s,
            "use_exact_repair": use_exact_repair,
            "initial_objective": objective_tuple(
                instance.tasks, initial.completed_tasks
            )[0],
            "early_stop_reason": telemetry.early_stop_reason,
        }
    )
    CompactModel(instance).validate(best_solution)
    return best_solution, telemetry
