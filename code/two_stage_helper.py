"""Run the original two-stage catalogue/LNS core on a global relay scene.

This compatibility entry point keeps the existing catalogue, greedy insertion,
and ruin--recreate operator.  The only new layer is input coordination: the same
global task file is evaluated against each relay's local configuration plan,
and the resulting complete-task columns are packed jointly.  It is not a new
heuristic and is intentionally separate from the Gurobi MIP reference path.
"""

from __future__ import annotations

import argparse
import bisect
import itertools
import json
import time
from dataclasses import asdict
from pathlib import Path

from instance_builder import build_instance
from joint_lns_helper import (
    _greedy_select,
    _ruin_recreate,
)
from drs_model.joint_validator import validate_joint_solution
from drs_model.payload_config import (
    GROUND_SA_USER_SWITCH_TIME_S,
    MA_USER_SWITCH_TIME_S,
    SA_RETARGETING_TIME_S,
)
from drs_model.solver.configuration_plan import select_provider_plan
from plan_signature import PlanColumn, _column_loads
from solution_utils import _dynamic_capacities
from exact_resource_index import attach_exact_resource_loads
from drs_model.solver.fast_constructor_plan import (
    build_plan_constructive_solution,
    prepare_plan_constructive_context,
)
from drs_model.resource_rules import numeric_block_available_s, task_block_compatible
from drs_model.scenario_inputs import (
    scenario_ground_station_ids,
    scenario_ground_windows_path,
    scenario_relay_ids,
)
from drs_model.service_index import indexed_task_windows
from drs_model.service_rules import EPS, event_preparation_by_assignment, service_windows
from drs_model.solution import ConfigAssignment, ContinuousService, V4Solution, VolumeService
from drs_model.segment_semantics import materialize_service_bundle, materialize_service_segments
from drs_model.user_switching import selection_user_switch_oracle


# Direct SA columns supplement the generic catalogue.  Keep the portfolio
# bounded so route/block diversity does not turn into a candidate explosion.
_DIRECT_SA_MAX_CANDIDATES_PER_TASK_PROVIDER = 32
_DIRECT_SA_MAX_ROUTE_WINDOWS_PER_TASK_PROVIDER = 16


def _prefix(relay_id: str, key: tuple) -> tuple:
    return key if key and key[0] == "terminal" else ("relay", relay_id, *key)


def _combine_global(instance, plans, columns, selected):
    assignments = []
    for relay_id, plan in plans.items():
        assignments.extend(
            ConfigAssignment(relay_id, event_id, config_id)
            for event_id, config_id in plan.items()
        )
    chosen = [columns[index].solution for index in selected]
    volume_services = tuple(
        service for solution in chosen for service in solution.volume_services
    )
    continuous_services = tuple(
        service for solution in chosen for service in solution.continuous_services
    )
    # Reconstruct legacy event-only columns in one shared pass.  Exact
    # catalogue columns are preserved byte-for-byte by the helper.
    volume_services, continuous_services = materialize_service_bundle(
        instance,
        volume_services,
        continuous_services,
        configuration_assignments=assignments,
    )

    return V4Solution(
        configurations=tuple(assignments),
        volume_services=volume_services,
        continuous_services=continuous_services,
        completed_tasks={
            task_id for solution in chosen for task_id in solution.completed_tasks
        },
        metadata={
            "method": "original-two-stage-global-scene",
            "joint_solution": True,
            "strict_joint_semantics": True,
            "user_switching": (
                "same-antenna consecutive different-user only: "
                "relay-SA=240s, ground-SA=120s, MA=5s"
            ),
        },
    )


def _local_columns(
    global_instance,
    local_instance,
    relay_id,
    plan,
    count,
    seed,
    *,
    deadline=None,
    task_ids=None,
    optimistic_prefilter=True,
):
    """Generate one provider's base columns with safe early stopping.

    This stage used to run every task/provider pair serially and had no
    deadline.  The global runner now executes this function in provider-level
    workers; keeping the deadline check here also makes a worker stop cleanly
    instead of overrunning the experiment budget.
    """
    output = []
    seen = set()

    def append_column(column):
        signature = _direct_sa_solution_signature(column.solution)
        if signature in seen:
            return
        seen.add(signature)
        output.append(column)

    strategies = ("preference_first", "capacity_first", "setup_efficiency")
    library = tuple(next(iter(local_instance.configurations.values()), ()))
    config_by_id = {config.config_id: config for config in library}
    # Fixed-duration tasks are relay-only in the formal model.  Ground
    # stations therefore can never contribute a valid column for them; skip
    # those jobs before entering the expensive constructive solver.  The old
    # code generated and then discarded all such candidates, multiplying the
    # catalogue work by the number of ground stations.
    provider_is_ground = bool(local_instance.routes) and all(
        (route.path_kind or "").strip().lower() == "ground_direct"
        for route in local_instance.routes
    )
    direct_assignments = tuple(
        ConfigAssignment(relay_id, event_id, config_id)
        for event_id, config_id in sorted(plan.items())
    )
    direct_context = _direct_sa_context(
        local_instance, relay_id, plan, assignments=direct_assignments
    )
    constructive_context = prepare_plan_constructive_context(local_instance, plan)

    def optimistic_task_envelope(task):
        """Return a cheap optimistic upper bound for this task/provider.

        It ignores sharing and setup, so rejecting only when the bound is
        below demand is safe.  The indexed opportunity cache avoids scanning
        the full event grid for impossible task/provider pairs.
        """
        opportunities = indexed_task_windows(local_instance, task)
        if not opportunities:
            return 0.0
        total = 0.0
        for event, window in opportunities:
            config_id = plan.get(event.event_id)
            config = config_by_id.get(config_id)
            if config is None:
                continue
            rates = [
                block.rate_mbps * window.rate_factor
                for block in config.service_blocks
                if task_block_compatible(task, config, block)
                and block.rate_mbps * window.rate_factor + EPS
                >= task.minimum_rate_mbps
            ]
            if not rates:
                continue
            opportunity_length = max(0.0, window.end_s - window.start_s)
            if task.kind == "volume":
                total += opportunity_length * max(rates)
            else:
                total += opportunity_length
        return total

    if task_ids is None:
        tasks = local_instance.tasks
    else:
        wanted = set(task_ids)
        tasks = tuple(task for task in local_instance.tasks if task.task_id in wanted)
    for task in tasks:
      if deadline is not None and time.monotonic() >= deadline:
        break
      if provider_is_ground and task.kind != "volume":
        continue
      if optimistic_prefilter and optimistic_task_envelope(task) + EPS < (
          task.required_volume_mbit
          if task.kind == "volume"
          else task.required_duration_s
      ):
        continue
      for variant in range(max(1, count)):
        if deadline is not None and time.monotonic() >= deadline:
            break
        solution = build_plan_constructive_solution(
            local_instance,
            (task,),
            configuration_plan=plan,
            fragment_selection=strategies[(variant + seed) % len(strategies)],
            internal_validate=False,
            deadline_s=deadline,
            prepared_context=constructive_context,
        )
        if task.task_id not in solution.completed_tasks:
            continue
        volume_exact, continuous_exact = materialize_service_bundle(
            global_instance,
            solution.volume_services,
            solution.continuous_services,
            # Every single-task solve uses the same frozen provider plan.
            # Reuse its canonical assignment tuple so materialization and
            # strict validation share the preparation cache across all tasks.
            configuration_assignments=direct_assignments,
        )
        compact = V4Solution(
            configurations=direct_assignments,
            volume_services=volume_exact,
            continuous_services=continuous_exact,
            completed_tasks={task.task_id},
            metadata={
                "source": f"global-stream:{relay_id}:{variant}",
                "joint_solution": True,
                "strict_joint_semantics": True,
            },
        )
        errors = validate_joint_solution(
            global_instance, compact, catalogue_column=True
        )
        if errors:
            continue
        loads = {
            _prefix(relay_id, key): amount
            for key, amount in _column_loads(global_instance, compact).items()
        }
        append_column(
            PlanColumn(
                f"{relay_id}:stream:{task.task_id}:{variant}",
                task.task_id,
                compact,
                loads,
            )
        )
      direct_columns = (
          _direct_continuous_sa_columns(
              global_instance, local_instance, relay_id, plan, task,
              context=direct_context,
          )
          if task.kind == "continuous"
          else _direct_volume_sa_columns(
              global_instance, local_instance, relay_id, plan, task,
              context=direct_context,
          )
      )
      for direct in direct_columns:
          append_column(direct)
    return output


def _global_capacities(local_instances, plans):
    capacities = {}
    for relay_id, instance in local_instances.items():
        for key, amount in _dynamic_capacities(instance, plans[relay_id]).items():
            key = _prefix(relay_id, key)
            capacities[key] = amount if key not in capacities else max(capacities[key], amount)
    return capacities


def _direct_sa_solution_signature(solution):
    """Hash exact service geometry for catalogue de-duplication."""

    return tuple(sorted(
        (
            type(service).__name__,
            service.task_id,
            service.antenna_id,
            service.event_id,
            service.config_id,
            service.block_id,
            service.route_id,
            round(float(service.duration_s), 9),
            round(float(getattr(service, "volume_mbit", 0.0)), 9),
            None if service.start_s is None else round(float(service.start_s), 9),
            None if service.end_s is None else round(float(service.end_s), 9),
            service.window_id,
            service.segment_id,
        )
        for service in (*solution.volume_services, *solution.continuous_services)
    ))


def _direct_sa_candidate_slices(events, starts, start, end):
    """Return contiguous event slices covering ``[start, end)``."""

    if end <= start + EPS:
        return None
    lo = bisect.bisect_right(starts, start)
    while lo > 0 and float(events[lo - 1].end_s) > start + EPS:
        lo -= 1
    hi = bisect.bisect_left(starts, end)
    pieces = []
    cursor = start
    for event in events[lo:hi]:
        left = max(start, float(event.start_s))
        right = min(end, float(event.end_s))
        if right <= left + EPS:
            continue
        if left > cursor + EPS:
            return None
        pieces.append((event, left, right))
        cursor = max(cursor, right)
    if not pieces or cursor < end - EPS:
        return None
    return tuple(pieces)


def _bounded_direct_sa_candidates(records, block_ids):
    """Select block extremes, route extremes, then deterministic fillers."""

    ordered = sorted(
        records,
        key=lambda item: (
            item["start"], item["route_key"], item["block_id"],
            item["placement"], item["column"].plan_id,
        ),
    )
    selected = []
    signatures = set()

    def add(record):
        signature = _direct_sa_solution_signature(record["column"].solution)
        if signature in signatures:
            return
        signatures.add(signature)
        selected.append(record["column"])

    # These two passes ensure each physical block keeps an earliest and latest
    # placement whenever either placement is feasible anywhere in the routes.
    for block_id in sorted(block_ids):
        candidates = [item for item in ordered if item["block_id"] == block_id]
        if candidates:
            add(min(candidates, key=lambda item: (item["start"], item["route_key"])))
            add(max(candidates, key=lambda item: (item["start"], item["route_key"])))
    # Preserve route/window diversity before filling the remaining bound.
    for route_key in sorted({item["route_key"] for item in ordered}):
        candidates = [item for item in ordered if item["route_key"] == route_key]
        add(min(candidates, key=lambda item: (item["start"], item["block_id"])))
        add(max(candidates, key=lambda item: (item["start"], item["block_id"])))
    for record in ordered:
        if len(selected) >= _DIRECT_SA_MAX_CANDIDATES_PER_TASK_PROVIDER:
            break
        add(record)
    return selected[:_DIRECT_SA_MAX_CANDIDATES_PER_TASK_PROVIDER]


def _bounded_direct_sa_routes(routes):
    """Keep route/window diversity while bounding per-task route scanning."""

    if len(routes) <= _DIRECT_SA_MAX_ROUTE_WINDOWS_PER_TASK_PROVIDER:
        return routes
    edge_count = _DIRECT_SA_MAX_ROUTE_WINDOWS_PER_TASK_PROVIDER // 2
    return tuple((*routes[:edge_count], *routes[-edge_count:]))


def _direct_sa_context(local_instance, relay_id, plan, *, assignments=None):
    """Build provider-static direct-SA data once per worker batch."""
    configs = {
        config.config_id: config
        for library in local_instance.configurations.values()
        for config in library
    }
    if assignments is None:
        assignments = tuple(
            ConfigAssignment(relay_id, event_id, config_id)
            for event_id, config_id in sorted(plan.items())
        )
    events = tuple(
        sorted(local_instance.events, key=lambda item: (item.start_s, item.event_id))
    )
    starts = tuple(float(event.start_s) for event in events)
    representative_blocks = {}
    for config in sorted(configs.values(), key=lambda item: item.config_id):
        for block in config.service_blocks:
            if block.access_type == "SA":
                representative_blocks.setdefault(block.block_id, block)
    return {
        "configs": configs,
        "assignments": assignments,
        "events": events,
        "starts": starts,
        "representative_blocks": representative_blocks,
        "block_ids": tuple(sorted(representative_blocks)),
    }


def _direct_sa_columns(
    global_instance, local_instance, relay_id, plan, task, *, context=None
):
    """Build a bounded direct-SA portfolio for one task/provider pair.

    Each candidate is a complete single-task column.  No preparation or user
    switching time is subtracted here: a column has no predecessor, and the
    global selection oracle owns sequence-dependent switching semantics.
    """

    if task.kind not in {"continuous", "volume"}:
        return []
    routes = sorted(
        (route for route in local_instance.routes if route.task_id == task.task_id),
        key=lambda item: (
            float(item.start_s), float(item.end_s), item.route_id,
            item.window_id or item.route_id,
        ),
    )
    routes = _bounded_direct_sa_routes(routes)
    if not routes:
        return []
    context = context or _direct_sa_context(local_instance, relay_id, plan)
    configs = context["configs"]
    assignments = context["assignments"]
    events = context["events"]
    starts = context["starts"]
    representative_blocks = context["representative_blocks"]
    block_ids = context["block_ids"]
    records = []
    horizon_start = starts[0] if starts else 0.0

    for route in routes:
        base_start = max(float(task.release_s), float(route.start_s), horizon_start)
        route_end = min(float(task.deadline_s), float(route.end_s))
        route_key = (route.route_id, route.window_id or route.route_id)
        for block_id in block_ids:
            representative = representative_blocks[block_id]
            rate = float(representative.rate_mbps) * float(route.rate_factor)
            if task.kind == "volume":
                if rate + EPS < float(task.minimum_rate_mbps):
                    continue
                duration = float(task.required_volume_mbit) / rate
            else:
                if rate + EPS < float(task.minimum_rate_mbps):
                    continue
                duration = float(task.required_duration_s)
            latest_start = route_end - duration
            if latest_start < base_start - EPS:
                continue
            placements = (
                ("earliest", base_start),
                ("latest", max(base_start, latest_start)),
            )
            for placement, start in placements:
                end = start + duration
                slices = _direct_sa_candidate_slices(events, starts, start, end)
                if slices is None:
                    continue
                services = []
                delivered = 0.0
                valid = True
                fragment_id = (
                    f"{task.task_id}|{relay_id}|{route_key[1]}|{placement}"
                )
                segment_id = (
                    f"{fragment_id}|{block_id}|{start:.9f}"
                )
                for event, left, right in slices:
                    config_id = plan.get(event.event_id)
                    config = configs.get(config_id)
                    block = next(
                        (
                            item for item in config.service_blocks
                            if item.block_id == block_id
                        ),
                        None,
                    ) if config is not None else None
                    actual_rate = (
                        float(block.rate_mbps) * float(route.rate_factor)
                        if block is not None else 0.0
                    )
                    if (
                        block is None
                        or not task_block_compatible(task, config, block)
                        or actual_rate + EPS < float(task.minimum_rate_mbps)
                        or (
                            task.kind == "volume"
                            and abs(actual_rate - rate) > EPS
                        )
                    ):
                        valid = False
                        break
                    if task.kind == "volume":
                        amount = (right - left) * actual_rate
                        delivered += amount
                        services.append(VolumeService(
                            task.task_id, relay_id, event.event_id, config_id,
                            block_id, right - left, amount, route.route_id,
                            fragment_id, left, right, route_key[1], segment_id,
                        ))
                    else:
                        services.append(ContinuousService(
                            task.task_id, relay_id, event.event_id, config_id,
                            block_id, right - left, route.route_id, 0,
                            left, right, route_key[1], segment_id,
                        ))
                if not valid or not services:
                    continue
                if (
                    task.kind == "volume"
                    and abs(delivered - float(task.required_volume_mbit)) > 1e-6
                ):
                    continue
                solution = V4Solution(
                    configurations=assignments,
                    volume_services=tuple(services) if task.kind == "volume" else (),
                    continuous_services=(
                        tuple(services) if task.kind == "continuous" else ()
                    ),
                    completed_tasks={task.task_id},
                    metadata={
                        "source": f"direct-{task.kind}-sa:{relay_id}",
                        "direct_sa_placement": placement,
                        "joint_solution": True,
                        "strict_joint_semantics": True,
                    },
                )
                if validate_joint_solution(
                    global_instance, solution, catalogue_column=True
                ):
                    continue
                loads = {
                    _prefix(relay_id, key): amount
                    for key, amount in _column_loads(
                        global_instance, solution
                    ).items()
                }
                records.append({
                    "block_id": block_id,
                    "route_key": route_key,
                    "placement": placement,
                    "start": start,
                    "column": PlanColumn(
                        f"{relay_id}:direct-{task.kind}-sa:{task.task_id}:"
                        f"{block_id}:{route.route_id}:{placement}:{start:.9f}",
                        task.task_id,
                        solution,
                        loads,
                    ),
                })
    return _bounded_direct_sa_candidates(records, block_ids)


def _direct_continuous_sa_columns(
    global_instance, local_instance, relay_id, plan, task, *, context=None
):
    return _direct_sa_columns(
        global_instance, local_instance, relay_id, plan, task, context=context
    )


def _direct_volume_sa_columns(
    global_instance, local_instance, relay_id, plan, task, *, context=None
):
    return _direct_sa_columns(
        global_instance, local_instance, relay_id, plan, task, context=context
    )


def _direct_continuous_sa_column(global_instance, local_instance, relay_id, plan, task):
    """Backward-compatible single-column wrapper."""

    columns = _direct_continuous_sa_columns(
        global_instance, local_instance, relay_id, plan, task
    )
    return columns[0] if columns else None


def _direct_volume_sa_column(global_instance, local_instance, relay_id, plan, task):
    """Backward-compatible single-column wrapper."""

    columns = _direct_volume_sa_columns(
        global_instance, local_instance, relay_id, plan, task
    )
    return columns[0] if columns else None


def _split_columns(
    global_instance,
    local_instances,
    plans,
    max_fragments,
    *,
    deadline=None,
    task_ids=None,
    pattern_cap=8,
):
    """Create bounded complete patterns for splittable volume tasks.

    ``max_fragments`` is the task-level episode limit used by the current
    benchmark.  A pattern uses at most one option per original relay/window
    and is validated as one complete global solution before entering the same
    catalogue/LNS operators as all other columns.
    """
    output = []
    task_ids = None if task_ids is None else frozenset(task_ids)
    frozen_assignments = tuple(
        ConfigAssignment(provider, event_id, config_id)
        for provider, plan in plans.items()
        for event_id, config_id in plan.items()
    )
    # Provider plans and preparation intervals are task-independent.  The old
    # loop rebuilt both structures for every volume task and then scanned all
    # events to rediscover the few task-window intersections.  Cache the
    # provider context once and use the indexed positive intersections.
    provider_contexts = {}
    for relay_id, instance in local_instances.items():
        plan = plans[relay_id]
        selected = {
            (relay_id, event_id): config_id
            for event_id, config_id in plan.items()
        }
        provider_contexts[relay_id] = (
            instance,
            plan,
            event_preparation_by_assignment(instance, selected),
            {
                config.config_id: config
                for library in instance.configurations.values()
                for config in library
            },
            {item.task_id: item for item in instance.tasks},
        )
    for task in global_instance.tasks:
        if deadline is not None and time.monotonic() >= deadline:
            break
        if task.kind != "volume":
            continue
        if task_ids is not None and task.task_id not in task_ids:
            continue
        options = []
        for relay_id, context in provider_contexts.items():
            if deadline is not None and time.monotonic() >= deadline:
                break
            instance, plan, preparation, configs, local_tasks = context
            local_task = local_tasks.get(task.task_id)
            if local_task is None:
                continue
            for event, window in indexed_task_windows(instance, local_task):
                if deadline is not None and time.monotonic() >= deadline:
                    break
                config_id = plan[event.event_id]
                config = configs[config_id]
                prep = preparation.get((relay_id, event.event_id), 0.0)
                for block in config.service_blocks:
                    if not task_block_compatible(local_task, config, block):
                        continue
                    rate = block.rate_mbps * window.rate_factor
                    if rate + EPS < local_task.minimum_rate_mbps:
                        continue
                    available = min(
                        window.duration_s,
                        numeric_block_available_s(event.duration_s, prep, block),
                    )
                    if rate * available <= EPS:
                        continue
                    options.append(
                        {
                            "relay_id": relay_id,
                            "window_id": window.window_id or window.route_id,
                            "event_id": event.event_id,
                            "route_id": window.route_id,
                            "config_id": config_id,
                            "block_id": block.block_id,
                            "rate": rate,
                            "available": available,
                        }
                    )
        # Keep the strongest option for each original relay/window.  The
        # bounded frontier avoids a combinatorial explosion while retaining
        # the complete-pattern semantics.
        strongest = {}
        for option in options:
            key = (option["relay_id"], option["window_id"])
            if option["rate"] * option["available"] > strongest.get(key, {}).get(
                "rate", 0.0
            ) * strongest.get(key, {}).get("available", 0.0):
                strongest[key] = option
        options = sorted(
            strongest.values(),
            key=lambda item: item["rate"] * item["available"],
            reverse=True,
        )[:8]
        candidate_service_sets = []
        seen = set()
        # Keep a bounded frontier while constructing split patterns.  Without
        # this guard, eight strongest options generate up to 92 combinations
        # per volume task before only eight are retained, wasting most of the
        # enrichment budget on candidates that can never enter the pool.
        split_candidate_cap = 64
        if deadline is not None and time.monotonic() >= deadline:
            break
        for size in range(1, max(1, int(max_fragments)) + 1):
            if deadline is not None and time.monotonic() >= deadline:
                break
            for subset in itertools.combinations(options, size):
                if deadline is not None and time.monotonic() >= deadline:
                    break
                if len(candidate_service_sets) >= split_candidate_cap:
                    break
                if len({(item["relay_id"], item["window_id"]) for item in subset}) != size:
                    continue
                if len({item["event_id"] for item in subset}) != size:
                    continue
                if sum(item["rate"] * item["available"] for item in subset) + EPS < task.required_volume_mbit:
                    continue
                remaining = task.required_volume_mbit
                services = []
                for item in subset:
                    volume = min(remaining, item["rate"] * item["available"])
                    services.append(
                        VolumeService(
                            task.task_id,
                            item["relay_id"],
                            item["event_id"],
                            item["config_id"],
                            item["block_id"],
                            volume / item["rate"],
                            volume,
                            item["route_id"],
                            f"{task.task_id}|{item['relay_id']}|{item['window_id']}",
                        )
                    )
                    remaining -= volume
                    if remaining <= 1e-6:
                        break
                if remaining > 1e-6:
                    continue
                signature = tuple(
                    (
                        service.antenna_id,
                        service.event_id,
                        service.route_id,
                        round(service.duration_s, 8),
                    )
                    for service in services
                )
                if signature in seen:
                    continue
                seen.add(signature)
                # Rank cheap event-level candidates first.  Exact interval
                # materialization and strict validation dominate this stage;
                # doing that work for up to 64 candidates before retaining
                # only eight caused multi-GB peaks on 600-task scenes.
                durations = tuple(float(service.duration_s) for service in services)
                quality = (
                    len(durations),
                    -min(durations) if durations else 0.0,
                    -max(durations) if durations else 0.0,
                    -sum(value * value for value in durations),
                    -sum(durations),
                )
                candidate_service_sets.append((quality, tuple(services)))
            # Do not stop on the first lexicographic combinations: a later
            # combination can have a substantially longer shortest segment.
        candidate_service_sets.sort(key=lambda item: item[0])
        made = 0
        for _quality, services in candidate_service_sets[: max(1, int(pattern_cap))]:
            if deadline is not None and time.monotonic() >= deadline:
                break
            exact_services = materialize_service_segments(
                global_instance,
                services,
                configuration_assignments=frozen_assignments,
            )
            pattern = V4Solution(
                configurations=frozen_assignments,
                volume_services=exact_services,
                completed_tasks={task.task_id},
                metadata={
                    "source": "original-two-stage-global-split-pattern",
                    "fragment_count": len(services),
                    "max_fragments": int(max_fragments),
                    "joint_solution": True,
                    "strict_joint_semantics": True,
                },
            )
            if validate_joint_solution(
                global_instance, pattern, catalogue_column=True
            ):
                continue
            loads = {}
            for provider in local_instances:
                local = V4Solution(
                    configurations=tuple(
                        item for item in frozen_assignments
                        if item.antenna_id == provider
                    ),
                    volume_services=tuple(
                        item for item in services if item.antenna_id == provider
                    ),
                    completed_tasks={task.task_id},
                )
                for key, amount in _column_loads(global_instance, local).items():
                    prefixed = _prefix(provider, key)
                    loads[prefixed] = loads.get(prefixed, 0.0) + amount
            output.append(
                PlanColumn(
                    f"split:{task.task_id}:{made}",
                    task.task_id,
                    pattern,
                    loads,
                )
            )
            made += 1
    return output


def _write_summary(
    output_dir,
    *,
    stage,
    scenario,
    seed,
    task_count,
    max_fragments,
    columns,
    split_columns,
    selected,
    objective,
    accepted,
    evaluated,
    errors,
    solution,
    started,
    plan_selection=None,
):
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "cp-ans-two-stage-helper-1.0",
        "stage": stage,
        "scenario": scenario,
        "seed": seed,
        "task_count": task_count,
        "configuration_plan_scope": "fixed_per_provider_selected_before_pattern_search",
        "user_switching": {
            "trigger": "consecutive_services_of_different_user_satellites",
            "relay_sa_s": SA_RETARGETING_TIME_S,
            "ground_sa_s": GROUND_SA_USER_SWITCH_TIME_S,
            "ma_s": MA_USER_SWITCH_TIME_S,
        },
        "provider_plan_selection": plan_selection or {},
        "column_count": len(columns),
        "split_pattern_count": len(split_columns),
        "max_fragments": max_fragments,
        "selected_column_count": len(selected),
        "objective": objective,
        "accepted_moves": accepted,
        "evaluated_moves": evaluated,
        "feasible": not errors,
        "errors": errors,
        "elapsed_s": time.monotonic() - started,
        "solution": {
            "configurations": [asdict(item) for item in solution.configurations],
            "volume_services": [asdict(item) for item in solution.volume_services],
            "continuous_services": [asdict(item) for item in solution.continuous_services],
            "completed_tasks": sorted(solution.completed_tasks),
            "metadata": solution.metadata,
        },
    }
    (output_dir / "summary.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", default="T01-N200")
    parser.add_argument("--input-seed", type=int, default=42)
    parser.add_argument("--run-seed", type=int, default=42)
    parser.add_argument("--task-count", type=int, required=True)
    parser.add_argument("--catalogue-count", type=int, default=1)
    parser.add_argument("--max-fragments", type=int, default=3)
    parser.add_argument("--ruin-iterations", type=int, default=20)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--input-root",
        type=Path,
        default=Path("code/result/v4_8_joint_relay_scenario_inputs_v05_tracking_window_repaired_20260805"),
    )
    args = parser.parse_args()
    if args.max_fragments < 1:
        parser.error("--max-fragments must be at least 1")
    started = time.monotonic()
    task_path = (
        args.input_root
        / "scenarios"
        / args.scenario
        / f"seed_{args.input_seed}"
        / "tasks.csv"
    )
    relay_ids = scenario_relay_ids(args.input_root, args.scenario, args.input_seed)
    ground_ids = scenario_ground_station_ids(args.input_root, args.scenario, args.input_seed)
    ground_path = scenario_ground_windows_path(args.input_root, args.scenario, args.input_seed)
    provider_ids = (*relay_ids, *ground_ids)
    global_instance = build_instance(
        window_path=Path("code/data/access_windows_seconds.csv"),
        task_path=task_path,
        max_tasks=args.task_count,
        seed=args.input_seed,
        strict_task_count=True,
        max_volume_fragments=args.max_fragments,
        joint_resource_ids=relay_ids,
        ground_station_ids=ground_ids,
        ground_station_window_path=ground_path,
        payload_profile="two_sa_50_ma15",
    )
    local_instances, plans, columns = {}, {}, []
    plan_selection = {}
    for relay_id in provider_ids:
        is_ground = relay_id in ground_ids
        local = build_instance(
            window_path=Path("code/data/access_windows_seconds.csv"),
            task_path=task_path,
            max_tasks=args.task_count,
            seed=args.input_seed,
            strict_task_count=True,
            max_volume_fragments=args.max_fragments,
            resource_id=(None if is_ground else relay_id),
            joint_resource_ids=(() if is_ground else None),
            ground_station_ids=((relay_id,) if is_ground else ()),
            ground_station_window_path=(ground_path if is_ground else None),
            fixed_association_input=True,
            events_override=global_instance.events,
            payload_profile="two_sa_50_ma15",
        )
        plan, _plan_label, _plan_scores = select_provider_plan(
            local, time_limit_s=1.0, seed=args.run_seed
        )
        plan_selection[relay_id] = {"label": _plan_label, "scores": _plan_scores}
        local_instances[relay_id], plans[relay_id] = local, plan
        columns.extend(
            _local_columns(
                global_instance,
                local,
                relay_id,
                plan,
                args.catalogue_count,
                args.run_seed,
            )
        )
    split_columns = _split_columns(
        global_instance, local_instances, plans, args.max_fragments
    )
    columns.extend(split_columns)
    capacities = _global_capacities(local_instances, plans)
    # Keep this compatibility entry point on the same exact interval resource
    # semantics as the current unified runner.  Event-integrated loads alone
    # can accept aggregate-feasible but physically overlapping columns.
    columns, exact_capacities, _exact_atom_count = attach_exact_resource_loads(
        global_instance, plans, columns
    )
    capacities.update(exact_capacities)
    switching_feasible = selection_user_switch_oracle(global_instance, columns)
    selected, objective, _orders = _greedy_select(
        global_instance,
        columns,
        capacities,
        args.run_seed,
        selection_feasible=switching_feasible,
    )
    solution = _combine_global(global_instance, plans, columns, selected)
    errors = validate_joint_solution(global_instance, solution)
    accepted = 0
    evaluated = 0
    _write_summary(
        args.output_dir,
        stage="post_greedy",
        scenario=args.scenario,
        seed=args.run_seed,
        task_count=args.task_count,
        max_fragments=args.max_fragments,
        columns=columns,
        split_columns=split_columns,
        selected=selected,
        objective=objective,
        accepted=accepted,
        evaluated=evaluated,
        errors=errors,
        solution=solution,
        started=started,
        plan_selection=plan_selection,
    )
    if not errors and args.ruin_iterations > 0:
        selected2, objective2, _ = _ruin_recreate(
            global_instance,
            columns,
            capacities,
            selected,
            iterations=args.ruin_iterations,
            ruin_size=max(4, min(32, args.task_count // 16)),
            seed=args.run_seed,
            selection_feasible=switching_feasible,
        )
        candidate = _combine_global(global_instance, plans, columns, selected2)
        candidate_errors = validate_joint_solution(global_instance, candidate)
        if not candidate_errors and objective2 > objective:
            selected, objective, solution, errors = (
                selected2,
                objective2,
                candidate,
                candidate_errors,
            )
    _write_summary(
        args.output_dir,
        stage="final",
        scenario=args.scenario,
                seed=args.run_seed,
        task_count=args.task_count,
        max_fragments=args.max_fragments,
        columns=columns,
        split_columns=split_columns,
        selected=selected,
        objective=objective,
        accepted=accepted,
        evaluated=evaluated,
        errors=errors,
        solution=solution,
        started=started,
        plan_selection=plan_selection,
    )
    print(json.dumps({"objective": objective, "feasible": not errors, "columns": len(columns)}, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
