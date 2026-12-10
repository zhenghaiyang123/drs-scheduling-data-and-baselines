"""Solver-independent validation for the explicit MA code-frequency grid."""

from __future__ import annotations

from collections import defaultdict

from .domain import V4Instance
from .resource_rules import (
    continuity_configuration_key,
    is_ma_block,
    ma_capacity_limits,
    numeric_block_available_s,
    task_block_compatible,
)
from .service_rules import EPS, event_preparation_by_assignment, service_windows, terminal_id
from .solution import V4Solution


def validate_solution(instance: V4Instance, solution: V4Solution) -> list[str]:
    errors: list[str] = []
    task_by_id = {task.task_id: task for task in instance.tasks}
    events = {event.event_id: event for event in instance.events}
    configs = {
        (antenna_id, config.config_id): config
        for antenna_id, library in instance.configurations.items()
        for config in library
    }

    selected: dict[tuple[str, str], str] = {}
    for assignment in solution.configurations:
        key = (assignment.antenna_id, assignment.event_id)
        if key in selected:
            errors.append(f"multiple configurations selected for {key}")
        selected[key] = assignment.config_id
        if assignment.event_id not in events:
            errors.append(f"unknown event {assignment.event_id}")
        if (assignment.antenna_id, assignment.config_id) not in configs:
            errors.append(
                f"configuration {assignment.config_id} does not belong to "
                f"antenna {assignment.antenna_id}"
            )

    preparation = event_preparation_by_assignment(instance, selected)
    sorted_events = sorted(instance.events, key=lambda item: item.start_s)
    for antenna_id in instance.configurations:
        for idx, event in enumerate(sorted_events):
            config_id = selected.get((antenna_id, event.event_id))
            if config_id is None:
                continue
            config = configs.get((antenna_id, config_id))
            if config is None:
                continue
            prep = preparation.get((antenna_id, event.event_id), 0.0)
            if prep == float("inf"):
                previous = (
                    selected.get((antenna_id, sorted_events[idx - 1].event_id))
                    if idx > 0
                    else None
                )
                errors.append(
                    f"illegal configuration transition {previous}->{config_id} "
                    f"on {antenna_id}"
                )
        idx = 0
        while idx < len(sorted_events):
            first = sorted_events[idx]
            config_id = selected.get((antenna_id, first.event_id))
            if config_id is None:
                idx += 1
                continue
            episode = [first]
            cursor = idx + 1
            while (
                cursor < len(sorted_events)
                and selected.get((antenna_id, sorted_events[cursor].event_id))
                == config_id
            ):
                episode.append(sorted_events[cursor])
                cursor += 1
            config = configs.get((antenna_id, config_id))
            if config is not None:
                usable_episode = sum(
                    event.duration_s
                    - preparation.get((antenna_id, event.event_id), 0.0)
                    for event in episode
                )
                if usable_episode + EPS < config.minimum_dwell_s:
                    errors.append(
                        "configuration episode dwell/preparation infeasible on "
                        f"{antenna_id}/{first.event_id}/{config_id}"
                    )
            idx = cursor

    block_time = defaultdict(float)
    frequency_time = defaultdict(float)
    code_time = defaultdict(float)
    interference_time = defaultdict(float)
    beam_time = defaultdict(float)
    correlator_time = defaultdict(float)
    ma_transmitted_mbit = defaultdict(float)
    terminal_time = defaultdict(float)
    task_volume = defaultdict(float)
    task_duration = defaultdict(float)
    task_fragments = defaultdict(set)
    task_continuous_services = defaultdict(list)

    def resolve_common(service, expected_kind: str):
        task = task_by_id.get(service.task_id)
        event = events.get(service.event_id)
        config = configs.get((service.antenna_id, service.config_id))
        if task is None or task.kind != expected_kind:
            errors.append(
                f"{expected_kind} service references wrong task {service.task_id}"
            )
        if event is None:
            errors.append(f"service references unknown event {service.event_id}")
        if config is None:
            errors.append(
                "service references unknown antenna/config "
                f"{service.antenna_id}/{service.config_id}"
            )
        if event is None or config is None or task is None:
            return None
        selected_config = selected.get((service.antenna_id, service.event_id))
        if selected_config != service.config_id:
            # Fixed SA blocks are physically independent of the MA state.  A
            # serialized SA service may therefore carry the configuration
            # view that supplied its block even when the provider is idle or
            # in another MA configuration.  MA cells remain strictly linked
            # to the selected configuration.
            selected_library = instance.configurations.get(service.antenna_id, ())
            selected_has_same_sa_block = any(
                cfg.config_id == selected_config
                and any(
                    candidate.block_id == service.block_id
                    and candidate.access_type == "SA"
                    for candidate in cfg.service_blocks
                )
                for cfg in selected_library
            )
            service_config_block = next(
                (candidate for candidate in config.service_blocks if candidate.block_id == service.block_id),
                None,
            )
            if not (service_config_block is not None and service_config_block.access_type == "SA" and (selected_config is None or selected_has_same_sa_block)):
                errors.append(f"service uses unselected configuration {service.config_id}")
        block = next(
            (
                item
                for item in config.service_blocks
                if item.block_id == service.block_id
            ),
            None,
        )
        if block is None:
            errors.append(f"unknown service block {service.block_id}")
            return None
        if not task_block_compatible(task, config, block):
            errors.append(
                "task waveform is incompatible with service cell "
                f"{task.task_id}/{config.config_id}/{block.block_id}"
            )
        candidates = service_windows(instance, task, event)
        if (instance.routes or instance.routes_required) and service.route_id is None:
            errors.append(
                f"service omits required route {service.task_id}/{service.event_id}"
            )
            return None
        matching = [
            window for window in candidates if window.route_id == service.route_id
        ]
        if not matching:
            errors.append(
                "service outside task/access window "
                f"{service.task_id}/{service.event_id}/{service.route_id}"
            )
            return None
        max_window = max(matching, key=lambda item: item.duration_s)
        prep = preparation.get((service.antenna_id, service.event_id), 0.0)
        max_duration = min(
            max_window.duration_s,
            numeric_block_available_s(event.duration_s, prep, block),
        )
        if service.duration_s <= EPS or service.duration_s > max_duration + EPS:
            errors.append(f"invalid service duration for {service.task_id}")
        effective_rate = block.rate_mbps * max_window.rate_factor
        if effective_rate + EPS < task.minimum_rate_mbps:
            errors.append(f"service violates minimum rate for {service.task_id}")
        return task, event, config, block, effective_rate

    def add_resource_load(service, task, event, config, block, transmitted: float):
        key = (service.antenna_id, service.event_id, service.config_id)
        block_time[key + (service.block_id,)] += service.duration_s
        if is_ma_block(block):
            beam_time[key] += block.beam_load * service.duration_s
            correlator_time[key] += block.correlator_load * service.duration_s
            ma_transmitted_mbit[key] += transmitted
            for dimension, identifier, load, _capacity in ma_capacity_limits(
                config, block
            ):
                resource_key = key + (identifier,)
                if dimension == "frequency":
                    frequency_time[resource_key] += load * service.duration_s
                elif dimension == "code":
                    code_time[resource_key] += load * service.duration_s
                else:
                    interference_time[resource_key] += load * service.duration_s
        terminal_time[(terminal_id(task), service.event_id)] += service.duration_s

    for service in solution.volume_services:
        resolved = resolve_common(service, "volume")
        if resolved is None:
            continue
        task, event, config, block, effective_rate = resolved
        if service.volume_mbit <= EPS:
            errors.append(f"nonpositive volume fragment for {service.task_id}")
        if service.volume_mbit > effective_rate * service.duration_s + EPS:
            errors.append(f"volume exceeds rate bound for {service.task_id}")
        add_resource_load(service, task, event, config, block, service.volume_mbit)
        task_volume[service.task_id] += service.volume_mbit
        task_fragments[service.task_id].add(
            service.fragment_id
            or service.route_id
            or f"event:{service.event_id}"
        )

    for service in solution.continuous_services:
        resolved = resolve_common(service, "continuous")
        if resolved is None:
            continue
        task, event, config, block, effective_rate = resolved
        add_resource_load(
            service,
            task,
            event,
            config,
            block,
            effective_rate * service.duration_s,
        )
        task_duration[service.task_id] += service.duration_s
        task_continuous_services[service.task_id].append(service)

    service_task_ids = {
        service.task_id for service in solution.volume_services
    } | {service.task_id for service in solution.continuous_services}
    for task_id in service_task_ids - set(solution.completed_tasks):
        errors.append(f"uncompleted task consumes resources {task_id}")

    for task_id in solution.completed_tasks:
        task = task_by_id.get(task_id)
        if task is None:
            errors.append(f"completed unknown task {task_id}")
            continue
        if task.kind == "volume":
            if len(task_fragments[task_id]) > task.max_fragments:
                errors.append(
                    f"volume task exceeds fragment limit {task_id}: "
                    f"{len(task_fragments[task_id])}>{task.max_fragments}"
                )
            if abs(task_volume[task_id] - task.required_volume_mbit) > 1e-6:
                errors.append(
                    "completed volume task has inconsistent delivered data "
                    f"{task_id}"
                )
        else:
            chains = defaultdict(list)
            for service in task_continuous_services[task_id]:
                config = configs.get((service.antenna_id, service.config_id))
                block = (
                    next(
                        item
                        for item in config.service_blocks
                        if item.block_id == service.block_id
                    )
                    if config is not None
                    else None
                )
                continuity_key = (
                    continuity_configuration_key(service.config_id, block)
                    if block is not None
                    else service.config_id
                )
                chains[
                    (
                        service.chain_index,
                        service.route_id,
                        service.antenna_id,
                        continuity_key,
                        service.block_id,
                    )
                ].append(service)
            if len(chains) > task.max_handovers + 1:
                errors.append(f"continuous task exceeds handover limit {task_id}")
            if abs(task_duration[task_id] - task.required_duration_s) > 1e-6:
                errors.append(
                    f"completed continuous task has inconsistent duration {task_id}"
                )
            for services in chains.values():
                ordered = sorted(
                    services,
                    key=lambda item: events[item.event_id].start_s,
                )
                for left, right in zip(ordered, ordered[1:]):
                    gap = max(
                        0.0,
                        events[right.event_id].start_s
                        - events[left.event_id].end_s,
                    )
                    if gap > task.max_gap_s + EPS:
                        errors.append(
                            f"continuous task exceeds maximum gap {task_id}"
                        )

    for task in instance.tasks:
        if task.task_id not in solution.completed_tasks and (
            task_volume[task.task_id] > EPS
            or task_duration[task.task_id] > EPS
        ):
            errors.append(f"partial service retained for rejected task {task.task_id}")

    for (terminal, event_id), load in terminal_time.items():
        if load > events[event_id].duration_s + EPS:
            errors.append(
                f"user terminal has simultaneous service {terminal}/{event_id}"
            )

    for (antenna_id, event_id), config_id in selected.items():
        if (antenna_id, config_id) not in configs or event_id not in events:
            continue
        config = configs[(antenna_id, config_id)]
        event = events[event_id]
        prep = preparation.get((antenna_id, event_id), 0.0)
        ma_available = max(0.0, event.duration_s - prep)
        for block in config.service_blocks:
            available = numeric_block_available_s(event.duration_s, prep, block)
            if (
                block_time[(antenna_id, event_id, config_id, block.block_id)]
                > available + EPS
            ):
                errors.append(
                    "service block over capacity "
                    f"{antenna_id}/{event_id}/{config_id}/{block.block_id}"
                )
        key = (antenna_id, event_id, config_id)
        if beam_time[key] > config.max_beams * ma_available + EPS:
            errors.append(
                f"MA beam capacity exceeded {antenna_id}/{event_id}/{config_id}"
            )
        if correlator_time[key] > config.max_correlators * ma_available + EPS:
            errors.append(
                f"MA correlator capacity exceeded {antenna_id}/{event_id}/{config_id}"
            )
        if ma_transmitted_mbit[key] > config.aggregate_rate_mbps * ma_available + EPS:
            errors.append(
                f"MA aggregate rate exceeded {antenna_id}/{event_id}/{config_id}"
            )
        for frequency, capacity in config.frequency_capacities.items():
            if frequency_time[key + (frequency,)] > capacity * ma_available + EPS:
                errors.append(
                    "MA frequency-slice capacity exceeded "
                    f"{antenna_id}/{event_id}/{config_id}/{frequency}"
                )
        for code, capacity in config.code_capacities.items():
            if code_time[key + (code,)] > capacity * ma_available + EPS:
                errors.append(
                    "MA code-slot capacity exceeded "
                    f"{antenna_id}/{event_id}/{config_id}/{code}"
                )
        for group, capacity in config.interference_capacities.items():
            if (
                interference_time[key + (group,)]
                > capacity * ma_available + EPS
            ):
                errors.append(
                    "MA interference-group budget exceeded "
                    f"{antenna_id}/{event_id}/{config_id}/{group}"
                )
    # SA block preparation time: consecutive SA services for different tasks
    # on the same SA block must have at least block.preparation_s gap.
    sa_services: list[tuple[ServiceBlock, EventInterval, "ContinuousService | VolumeService"]] = []
    for srv in list(solution.continuous_services) + list(solution.volume_services):
        kind = "continuous" if hasattr(srv, "chain_index") else "volume"
        res = resolve_common(srv, kind)
        if res is None:
            continue
        _task, ev, _cfg, blk, _rate = res
        if blk.access_type == "SA" and blk.preparation_s > EPS:
            sa_services.append((blk, ev, srv))
    sa_services.sort(key=lambda item: item[1].start_s)
    block_last_end: dict[str, float] = {}
    for blk, ev, srv in sa_services:
        prev_end = block_last_end.get(blk.block_id, None)
        if prev_end is not None and ev.start_s < prev_end + blk.preparation_s - EPS:
            errors.append(
                f"SA block {blk.block_id} preparation time violated: "
                f"service for {srv.task_id} starts at {ev.start_s:.0f}s "
                f"but end of previous service was at {prev_end:.0f}s "
                f"(need {blk.preparation_s:.0f}s preparation)"
            )
        block_last_end[blk.block_id] = max(
            block_last_end.get(blk.block_id, 0.0), ev.end_s
        )
    return errors
