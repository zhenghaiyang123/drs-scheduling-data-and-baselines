"""Bounded complete-task certificate search over the full fixed-plan run set."""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass, fields

from drs_model.resource_rules import (
    continuity_configuration_key,
    is_ma_block,
    ma_capacity_limits,
    task_block_compatible,
)
from drs_model.service_index import indexed_task_windows
from drs_model.service_rules import EPS, event_preparation_by_assignment, terminal_id
from drs_model.solution import ContinuousService, V4Solution, VolumeService
from drs_model.solver.configuration_plan import normalize_plan, ordered_events
from drs_model.solver.fast_constructor_plan import (
    _Usage,
    _add,
    _cap,
    _episodes,
    _reserve_sa_setup,
    _residual_runs,
    build_plan_constructive_solution,
)


@dataclass
class CertificateSearchStats:
    candidate_runs: int = 0
    generated_nodes: int = 0
    pruned_by_potential: int = 0
    pruned_by_dominance: int = 0
    deadline_hit: bool = False
    one_run_max_potential: float = 0.0
    minimum_fragments_lower_bound: int | None = None


def full_service_signature(instance, solution):
    """Identity preserving grouping semantics but ignoring arbitrary labels."""
    def record(service, excluded):
        values = []
        for field in fields(service):
            if field.name in excluded:
                continue
            value = getattr(service, field.name)
            if value is None:
                canonical = ("none", "")
            elif isinstance(value, float):
                canonical = ("float", round(value, 9))
            elif isinstance(value, int):
                canonical = ("int", value)
            else:
                canonical = ("str", str(value))
            values.append((field.name, canonical))
        return tuple(values)

    volume_groups = defaultdict(list)
    for service in solution.volume_services:
        effective_fragment = (
            service.fragment_id
            or service.route_id
            or f"event:{service.event_id}"
        )
        volume_groups[effective_fragment].append(record(service, {"fragment_id"}))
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
    continuous_groups = defaultdict(list)
    for service in solution.continuous_services:
        block = blocks[(service.config_id, service.block_id)]
        effective_chain = (
            service.chain_index,
            service.route_id,
            service.antenna_id,
            continuity_configuration_key(service.config_id, block),
            service.block_id,
        )
        continuous_groups[effective_chain].append(record(service, {"chain_index"}))
    return (
        "volume_groups",
        tuple(sorted(tuple(sorted(items)) for items in volume_groups.values())),
        "continuous_groups",
        tuple(sorted(tuple(sorted(items)) for items in continuous_groups.values())),
    )


def _volume_certificate_quality(solution):
    """Return the literature-aligned quality key for a volume certificate.

    Event pieces are only projections of one physical service segment.  The
    split-task literature therefore prefers fewer complete subtasks and, for
    ties, longer subtasks; it does not reject a short event tail by itself.
    The key is ordered so that smaller values are preferred.
    """
    by_segment = defaultdict(float)
    for service in solution.volume_services:
        segment_id = (
            service.segment_id
            or service.fragment_id
            or service.route_id
            or service.event_id
        )
        by_segment[segment_id] += float(service.duration_s)
    if not by_segment:
        return (10**9, 0.0, 0.0, 0.0)
    durations = tuple(by_segment.values())
    return (
        len(durations),
        -min(durations),
        -max(durations),
        -sum(duration * duration for duration in durations),
    )


def _usage_from_solution(instance, solution):
    usage = _Usage.empty()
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
    sa_groups = defaultdict(list)
    for service in (*solution.volume_services, *solution.continuous_services):
        task = tasks[service.task_id]
        event = events[service.event_id]
        config = configs[service.config_id]
        block = blocks[(service.config_id, service.block_id)]
        volume = getattr(service, "volume_mbit", None)
        if volume is None:
            matching = [
                window for ev, window in indexed_task_windows(instance, task)
                if ev.event_id == service.event_id and window.route_id == service.route_id
            ]
            rate_factor = max(matching, key=lambda w: w.duration_s).rate_factor
            volume = block.rate_mbps * rate_factor * service.duration_s
        _add(
            usage, task, event, config, block, service.duration_s, volume,
            capacity_limits=ma_capacity_limits(config, block),
            task_terminal=terminal_id(task),
        )
        if not is_ma_block(block) and block.preparation_s > EPS:
            identity = (
                service.task_id,
                service.block_id,
                getattr(service, "fragment_id", None),
                service.route_id,
                getattr(service, "chain_index", 0),
            )
            sa_groups[identity].append(service)
    for services in sa_groups.values():
        previous = None
        for service in sorted(services, key=lambda s: events[s.event_id].start_s):
            event = events[service.event_id]
            block = blocks[(service.config_id, service.block_id)]
            if previous is None or event.start_s > previous.end_s + EPS:
                usage.sa_setup_time[(event.event_id, block.block_id)] += block.preparation_s
            previous = event
    return usage.materialize()


def _options(instance, plan, task):
    antenna_id, library = next(iter(instance.configurations.items()))
    config_by_id = {config.config_id: config for config in library}
    compatible = {
        config.config_id: tuple(
            block for block in config.service_blocks
            if task_block_compatible(task, config, block)
        )
        for config in library
    }
    output = []
    for event, window in indexed_task_windows(instance, task):
        config = config_by_id[plan[event.event_id]]
        for block in compatible[config.config_id]:
            rate = block.rate_mbps * window.rate_factor
            if rate + EPS >= task.minimum_rate_mbps:
                output.append((event, window, config, block, rate))
    return antenna_id, library, output


def generate_complete_certificates(
    instance,
    plan,
    task,
    *,
    residual_solution=None,
    max_certificates=4,
    node_limit=50000,
    time_limit_s=1.0,
    resource_prices=None,
    dominance_frontier=0,
    residual_aware_bound=False,
    max_parts_override=None,
    resource_price_first=False,
    fragment_focus=None,
):
    """Return complete task-only solutions; never returns partial service."""
    supplied_plan = dict(plan)
    plan = normalize_plan(instance, supplied_plan)
    if plan != supplied_plan:
        raise ValueError("certificate search requires an already-normalized frozen plan")
    template = build_plan_constructive_solution(
        instance, (), configuration_plan=plan, internal_validate=False
    )
    base_usage = (
        _Usage.empty()
        if residual_solution is None
        else _usage_from_solution(instance, residual_solution)
    )
    antenna_id, _library, options = _options(instance, plan, task)
    selected = {(antenna_id, event_id): config_id for event_id, config_id in plan.items()}
    prep_raw = event_preparation_by_assignment(instance, selected)
    preparation = {
        event.event_id: prep_raw.get((antenna_id, event.event_id), 0.0)
        for event in ordered_events(instance)
    }
    capacity_limits = {
        (config.config_id, block.block_id): ma_capacity_limits(config, block)
        for library in instance.configurations.values()
        for config in library
        for block in config.service_blocks
    }
    grouped = defaultdict(list)
    for option in options:
        event, window, config, block, _rate = option
        grouped[(window.route_id, continuity_configuration_key(config.config_id, block), block.block_id)].append(option)
    # Deduplicate suffixes while they are generated.  The previous code first
    # materialized every suffix of every maximal run and only then deduplicated
    # them, which caused a quadratic temporary list on dense event grids.
    unique_runs = {}
    allowed_gap = task.max_gap_s if task.kind == "continuous" else 0.0
    for group in grouped.values():
        for episode in _episodes(group, allowed_gap):
            maximal_runs = _residual_runs(
                episode,
                base_usage,
                task,
                allowed_gap,
                preparation,
                capacity_limits_by_block=capacity_limits,
                task_terminal=terminal_id(task),
            )
            # Every feasible suffix start is a separate choice.  In
            # particular, an SA run whose first event cannot also hold setup
            # must still be searchable from a later event.  This removes the
            # old first-event-only failure without imposing a top-k cap.
            for maximal_run in maximal_runs:
                for start in range(len(maximal_run)):
                    run = maximal_run[start:]
                    key = tuple(
                        (x[0].event_id, x[2].config_id, x[3].block_id, x[1].route_id)
                        for x in run
                    )
                    unique_runs.setdefault(key, run)
    # Retain the full opportunity domain (no top-k episode or run truncation)
    # without holding all duplicate suffix objects in memory at once.
    runs = list(unique_runs.values())
    stats = CertificateSearchStats(candidate_runs=len(runs))
    if not runs:
        return (), stats
    demand = task.required_volume_mbit if task.kind == "volume" else task.required_duration_s

    def raw_potential(run):
        return sum(
            min(window.duration_s, event.duration_s) * (rate if task.kind == "volume" else 1.0)
            for event, window, _config, _block, rate in run
        )

    raw_potentials = sorted((raw_potential(run) for run in runs), reverse=True)
    stats.one_run_max_potential = raw_potentials[0] if raw_potentials else 0.0
    optimistic_total = 0.0
    for fragment_count, potential in enumerate(raw_potentials, 1):
        optimistic_total += potential
        if optimistic_total + EPS >= demand:
            stats.minimum_fragments_lower_bound = fragment_count
            break

    resource_prices = resource_prices or {}

    def run_displacement_cost(run):
        cost = 0.0
        delivered = 0.0
        for event, window, config, block, rate in run:
            duration = min(window.duration_s, event.duration_s)
            delivered += duration * (rate if task.kind == "volume" else 1.0)
            loads = {
                ("block", event.event_id, block.block_id): duration,
                ("terminal", terminal_id(task), event.event_id): duration,
            }
            if is_ma_block(block):
                loads[("beam", event.event_id)] = block.beam_load * duration
                loads[("correlator", event.event_id)] = block.correlator_load * duration
                loads[("aggregate", event.event_id)] = rate * duration
                for dimension, identifier, load, _capacity in ma_capacity_limits(config, block):
                    loads[(dimension, event.event_id, identifier)] = load * duration
            cost += sum(resource_prices.get(key, 0.0) * amount for key, amount in loads.items())
        return cost / max(delivered, EPS)

    certificates = {}
    started = time.monotonic()

    def apply_run(usage, remaining, run, fragment_index):
        trial = usage.clone()
        services = []
        first_event, _window, _config, first_block, _rate = run[0]
        if not _reserve_sa_setup(trial, first_event, first_block):
            return None
        for event, window, config, block, rate in run:
            cap = _cap(
                event, window, config, block, trial, task, rate,
                preparation[event.event_id],
                capacity_limits=capacity_limits[(config.config_id, block.block_id)],
                task_terminal=terminal_id(task),
            )
            if cap <= EPS:
                continue
            amount = min(remaining, cap * rate if task.kind == "volume" else cap)
            duration = amount / rate if task.kind == "volume" else amount
            volume = amount if task.kind == "volume" else rate * duration
            _add(
                trial, task, event, config, block, duration, volume,
                capacity_limits=capacity_limits[(config.config_id, block.block_id)],
                task_terminal=terminal_id(task),
            )
            if task.kind == "volume":
                services.append(VolumeService(
                    task.task_id, antenna_id, event.event_id, config.config_id,
                    block.block_id, duration, amount, window.route_id,
                    f"local-dp-{fragment_index}",
                ))
            else:
                services.append(ContinuousService(
                    task.task_id, antenna_id, event.event_id, config.config_id,
                    block.block_id, duration, window.route_id, fragment_index,
                ))
            remaining -= amount
            if remaining <= EPS:
                break
        if not services:
            return None
        return trial, remaining, services

    def residual_potential(run):
        result = apply_run(base_usage, demand, run, 0)
        return 0.0 if result is None else max(0.0, demand - result[1])

    bound_potential = residual_potential if residual_aware_bound else raw_potential
    fourth_ranking = (
        sorted(
            range(len(runs)),
            key=lambda i: (run_displacement_cost(runs[i]), -raw_potential(runs[i])),
        )
        if resource_prices
        else sorted(
            range(len(runs)),
            key=lambda i: (runs[i][0][3].block_id, -raw_potential(runs[i])),
        )
    )
    rankings = [
        sorted(range(len(runs)), key=lambda i: (-raw_potential(runs[i]), runs[i][0][0].start_s)),
        sorted(range(len(runs)), key=lambda i: (runs[i][0][0].start_s, -raw_potential(runs[i]))),
        sorted(range(len(runs)), key=lambda i: (-runs[i][0][0].start_s, -raw_potential(runs[i]))),
        fourth_ranking,
    ]
    # Literature on breakpoint transmission consistently benefits from
    # explicitly exploring split candidates.  The ordinary rankings tend to
    # consume a whole task in the first high-capacity run and therefore return
    # mostly one-fragment certificates.  In split focus, restrict the first
    # searches to runs that cannot complete the task alone; any accepted
    # certificate consequently contains at least two positive runs while the
    # existing F=3 limit remains the hard upper bound.
    split_indices = []
    if fragment_focus in {"split", "portfolio"} and task.kind == "volume":
        split_indices = [
            index for index, run in enumerate(runs)
            if raw_potential(run) + EPS < demand
        ]
        if split_indices:
            split_displacement = sorted(
                split_indices,
                key=lambda i: (
                    run_displacement_cost(runs[i]),
                    raw_potential(runs[i]),
                    runs[i][0][0].start_s,
                ),
            )
            split_long = sorted(
                split_indices,
                key=lambda i: (
                    -raw_potential(runs[i]),
                    -sum(
                        min(window.duration_s, event.duration_s)
                        for event, window, _config, _block, _rate in runs[i]
                    ),
                    runs[i][0][0].start_s,
                ),
            )
            split_late = sorted(
                split_indices,
                key=lambda i: (-runs[i][0][0].start_s, raw_potential(runs[i])),
            )
            if fragment_focus == "split":
                rankings = [split_displacement, split_long, split_late]
            else:
                # Keep the ordinary high-capacity search and interleave
                # split-focused rankings.  This preserves the old incumbent
                # behavior while adding breakpoint-transmission diversity.
                rankings = [
                    rankings[0],
                    split_displacement,
                    split_long,
                    rankings[1],
                    split_late,
                    rankings[2],
                ]
    if resource_prices and resource_price_first and not (
        fragment_focus in {"split", "portfolio"}
        and task.kind == "volume"
        and split_indices
    ):
        rankings = [fourth_ranking, *rankings[:-1]]
    per_ranking_nodes = max(1, node_limit // len(rankings))

    usage_fields = (
        "block_time",
        "beam_time",
        "correlator_time",
        "ma_volume",
        "terminal_time",
        "grid_time",
        "sa_setup_time",
        "sa_episode_count",
    )

    def usage_map(usage):
        materialized = usage.materialize()
        return {
            (field, key): float(value)
            for field in usage_fields
            for key, value in getattr(materialized, field).items()
            if abs(value) > EPS
        }

    for ranking in rankings:
        if len(certificates) >= max_certificates:
            break
        ordered_runs = [runs[i] for i in ranking]
        potentials = [bound_potential(run) for run in ordered_runs]
        local_nodes = 0
        max_parts = (
            max_parts_override
            if max_parts_override is not None
            else task.max_fragments if task.kind == "volume" else task.max_handovers + 1
        )
        dominance = defaultdict(list)

        def search(start_index, usage, remaining, parts, services):
            nonlocal local_nodes
            if len(certificates) >= max_certificates:
                return
            if (
                time_limit_s is not None
                and time.monotonic() - started > time_limit_s
            ):
                stats.deadline_hit = True
                return
            local_nodes += 1
            stats.generated_nodes += 1
            if local_nodes > per_ranking_nodes:
                return
            if remaining <= EPS:
                solution = V4Solution(
                    configurations=template.configurations,
                    volume_services=tuple(services if task.kind == "volume" else ()),
                    continuous_services=tuple(services if task.kind == "continuous" else ()),
                    completed_tasks={task.task_id},
                    metadata={"source": "local-completion-dp"},
                )
                certificates.setdefault(full_service_signature(instance, solution), solution)
                return
            if parts >= max_parts or start_index >= len(ordered_runs):
                return
            if dominance_frontier > 0:
                current_usage = usage_map(usage)
                state_key = (start_index, parts)
                frontier = dominance[state_key]
                if any(
                    old_remaining <= remaining + EPS
                    and all(
                        old_usage.get(key, 0.0) <= value + EPS
                        for key, value in current_usage.items()
                    )
                    and all(
                        old_usage.get(key, 0.0) <= current_usage.get(key, 0.0) + EPS
                        for key in old_usage
                    )
                    for old_remaining, old_usage in frontier
                ):
                    stats.pruned_by_dominance += 1
                    return
                frontier[:] = [
                    (old_remaining, old_usage)
                    for old_remaining, old_usage in frontier
                    if not (
                        remaining <= old_remaining + EPS
                        and all(
                            current_usage.get(key, 0.0) <= old_usage.get(key, 0.0) + EPS
                            for key in set(current_usage) | set(old_usage)
                        )
                    )
                ]
                frontier.append((remaining, current_usage))
                frontier.sort(key=lambda item: (item[0], sum(item[1].values())))
                del frontier[dominance_frontier:]
            optimistic = sum(sorted(potentials[start_index:], reverse=True)[: max_parts - parts])
            if optimistic + EPS < remaining:
                stats.pruned_by_potential += 1
                return
            for index in range(start_index, len(ordered_runs)):
                result = apply_run(usage, remaining, ordered_runs[index], parts)
                if result is None:
                    continue
                next_usage, next_remaining, added = result
                search(index + 1, next_usage, next_remaining, parts + 1, [*services, *added])
                if len(certificates) >= max_certificates or stats.deadline_hit:
                    return

        search(0, base_usage, demand, 0, [])
    values = tuple(certificates.values())
    if task.kind == "volume":
        # Keep the catalogue preference consistent with breakpoint-
        # transmission studies: use the fewest physical segments first,
        # then prefer the longest shortest segment.  This only changes which
        # already-feasible certificates are retained when the catalogue cap
        # is reached; it does not reject valid cross-event tails.
        values = tuple(sorted(values, key=_volume_certificate_quality))
    return values, stats
