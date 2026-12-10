"""Event-level MA-state plans for configuration-aware construction and search."""

from __future__ import annotations

from collections import defaultdict
import time
from typing import Mapping

from ..domain import V4Instance
from ..resource_rules import is_ma_block, task_block_compatible
from ..service_index import indexed_task_windows
from ..service_rules import EPS, transition_preparation_s


def ordered_events(instance: V4Instance):
    return tuple(sorted(instance.events, key=lambda item: (item.start_s, item.event_id)))


def configuration_ids(instance: V4Instance) -> tuple[str, ...]:
    _antenna, library = next(iter(instance.configurations.items()))
    return tuple(config.config_id for config in library)


def fixed_plan(instance: V4Instance, config_id: str) -> dict[str, str]:
    if config_id not in configuration_ids(instance):
        raise ValueError(f"unknown configuration {config_id!r}")
    return {event.event_id: config_id for event in ordered_events(instance)}


def plan_switches(instance: V4Instance, plan: Mapping[str, str]) -> int:
    events = ordered_events(instance)
    return sum(
        plan.get(left.event_id) != plan.get(right.event_id)
        for left, right in zip(events, events[1:])
    )


def _runs(instance: V4Instance, plan: Mapping[str, str]):
    events = ordered_events(instance)
    if not events:
        return []
    output = []
    start = 0
    current = plan[events[0].event_id]
    for index in range(1, len(events)):
        value = plan[events[index].event_id]
        if value != current:
            output.append((start, index, current))
            start = index
            current = value
    output.append((start, len(events), current))
    return output


def normalize_plan(instance: V4Instance, raw: Mapping[str, str]) -> dict[str, str]:
    """Fill a plan and remove illegal or sub-dwell state episodes."""

    events = ordered_events(instance)
    ids = configuration_ids(instance)
    if not events or not ids:
        return {}
    config_by_id = {
        config.config_id: config
        for library in instance.configurations.values()
        for config in library
    }
    plan = {}
    previous: str | None = None
    for event in events:
        fallback = previous if previous is not None else ids[0]
        value = str(raw.get(event.event_id, fallback))
        if value not in config_by_id:
            value = fallback
        # The first event has no predecessor and may start in any declared state.
        # For later events, a missing transition entry means the switch is forbidden.
        if (
            previous is not None
            and value != previous
            and transition_preparation_s(instance, previous, value) is None
        ):
            value = previous
        plan[event.event_id] = value
        previous = value

    for _ in range(max(1, len(events) * 2)):
        changed = False
        runs = _runs(instance, plan)
        for run_index, (left, right, config_id) in enumerate(runs):
            config = config_by_id[config_id]
            duration = sum(event.duration_s for event in events[left:right])
            previous_id = runs[run_index - 1][2] if run_index > 0 else None
            raw_prep = transition_preparation_s(instance, previous_id, config_id)
            if previous_id is not None and previous_id != config_id and raw_prep is None:
                replacement = previous_id
                for event in events[left:right]:
                    plan[event.event_id] = replacement
                changed = True
                break
            prep = raw_prep or 0.0
            if duration + EPS >= config.minimum_dwell_s + prep:
                continue
            candidates = []
            if run_index > 0:
                p_left, p_right, p_id = runs[run_index - 1]
                p_duration = sum(event.duration_s for event in events[p_left:p_right])
                candidates.append((p_duration, p_id))
            if run_index + 1 < len(runs):
                n_left, n_right, n_id = runs[run_index + 1]
                n_duration = sum(event.duration_s for event in events[n_left:n_right])
                candidates.append((n_duration, n_id))
            replacement = max(
                candidates, default=(0.0, ids[0]), key=lambda item: (item[0], item[1])
            )[1]
            for event in events[left:right]:
                plan[event.event_id] = replacement
            changed = True
            break
        if not changed:
            return plan
    return plan


def demand_aware_plan(instance: V4Instance) -> dict[str, str]:
    """Select a state per event from compatible weighted demand pressure."""

    events = ordered_events(instance)
    _antenna, library = next(iter(instance.configurations.items()))
    score: defaultdict[tuple[str, str], float] = defaultdict(float)
    for task in instance.tasks:
        demand = (
            task.required_volume_mbit
            if task.kind == "volume"
            else task.required_duration_s
        )
        windows = indexed_task_windows(instance, task)
        if not windows:
            continue
        compatible_configs = []
        for config in library:
            blocks = [
                block
                for block in config.service_blocks
                if is_ma_block(block)
                and task_block_compatible(task, config, block)
                and block.rate_mbps + EPS >= task.minimum_rate_mbps
            ]
            if blocks:
                compatible_configs.append(
                    (config, max(block.rate_mbps for block in blocks))
                )
        scarcity = 1.0 / max(len(compatible_configs), 1)
        for event, window in windows:
            urgency = 1.0 / max(task.deadline_s - event.start_s, 1.0)
            for config, max_rate in compatible_configs:
                potential = (
                    window.duration_s
                    if task.kind == "continuous"
                    else window.duration_s * max_rate
                )
                contribution = min(demand, potential) / max(demand, EPS)
                score[(event.event_id, config.config_id)] += (
                    task.weight
                    * contribution
                    * (1.0 + scarcity)
                    * (1.0 + urgency)
                )
    raw = {}
    previous = library[0].config_id
    for event in events:
        best = max(
            library,
            key=lambda config: (
                score[(event.event_id, config.config_id)],
                config.aggregate_rate_mbps,
                config.config_id == previous,
                config.config_id,
            ),
        )
        raw[event.event_id] = best.config_id
        previous = best.config_id
    return normalize_plan(instance, raw)


def select_provider_plan(
    instance: V4Instance,
    *,
    time_limit_s: float | None = 1.0,
    seed: int = 42,
    task_cap: int | None = None,
) -> tuple[dict[str, str], str, dict[str, float]]:
    """Select one valid provider plan from a small declared plan portfolio.

    The global search still uses one plan per provider after this selection,
    which keeps the existing pattern/component operators unchanged.  Unlike
    the former hard-coded demand-aware choice, the selected plan is evaluated
    by a short feasible construction under the actual task set.  Fixed-state
    plans are included as safeguards for scenarios where a single MA state is
    preferable to frequent switching. Keep the demand-aware plan when both
    completed weight and task count tie.
    """
    if time_limit_s is not None and time_limit_s < 0:
        raise ValueError("time_limit_s must be nonnegative")
    base = demand_aware_plan(instance)
    candidates = [("demand_aware", base)]
    candidates.extend(
        (f"fixed:{config_id}", fixed_plan(instance, config_id))
        for config_id in configuration_ids(instance)
    )
    if time_limit_s is not None and time_limit_s <= EPS:
        return base, "demand_aware", {"demand_aware": 0.0}

    # Import lazily to avoid a module cycle at import time.
    from .fast_constructor_plan import build_plan_constructive_solution

    tasks = tuple(
        sorted(
            instance.tasks,
            key=lambda task: (-float(task.weight), task.deadline_s, task.task_id),
        )
    )
    if task_cap is not None:
        if task_cap <= 0:
            raise ValueError("task_cap must be positive when supplied")
        tasks = tasks[: int(task_cap)]
    deadline = (
        None
        if time_limit_s is None
        else time.perf_counter() + float(time_limit_s)
    )
    weights = {task.task_id: float(task.weight) for task in instance.tasks}
    best_key = (float("-inf"), -1, False, "")
    best_plan, best_label = base, "demand_aware"
    scores: dict[str, float] = {}
    for index, (label, plan) in enumerate(candidates):
        now = time.perf_counter()
        if deadline is not None and now >= deadline:
            break
        # Give every remaining portfolio member a bounded share instead of
        # allowing the first constructive solve to consume the whole budget.
        # This makes the advertised selector a real portfolio under short
        # (one-second) limits while retaining one common hard deadline.
        if deadline is None:
            candidate_deadline = None
        else:
            remaining_candidates = len(candidates) - index
            candidate_deadline = min(
                deadline,
                now + max(1e-3, (deadline - now) / remaining_candidates),
            )
        candidate = build_plan_constructive_solution(
            instance,
            tasks,
            configuration_plan=plan,
            internal_validate=False,
            deadline_s=candidate_deadline,
        )
        score = sum(weights.get(task_id, 0.0) for task_id in candidate.completed_tasks)
        scores[label] = score
        key = (score, len(candidate.completed_tasks), label == "demand_aware", label)
        if key > best_key:
            best_key = key
            best_plan, best_label = plan, label
    return best_plan, best_label, scores


def mutate_segment(
    instance: V4Instance,
    plan: Mapping[str, str],
    *,
    start: int,
    width: int,
    config_id: str,
) -> dict[str, str]:
    events = ordered_events(instance)
    output = dict(plan)
    for event in events[max(0, start) : min(len(events), start + max(1, width))]:
        output[event.event_id] = config_id
    return normalize_plan(instance, output)
