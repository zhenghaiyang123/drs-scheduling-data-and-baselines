"""Bound-screened, fixed-state exact repair for V4.2 neighborhoods."""

from __future__ import annotations

import time
from collections import defaultdict
from dataclasses import dataclass

from ..compact_model import CompactModel
from ..domain import V4Instance
from ..objective import objective_tuple
from ..service_rules import EPS, service_windows, terminal_id
from ..solution import ConfigAssignment, ContinuousService, V4Solution, VolumeService
from .telemetry import SearchTelemetry
from .upper_bounds import should_skip_exact


@dataclass(frozen=True)
class ExactRepairGate:
    stagnation_iterations: int
    threshold: int = 8
    remaining_time_s: float = 0.0
    minimum_budget_s: float = 2.0
    neighborhood_tasks: int = 0
    task_cap: int = 40
    neighborhood_events: int = 0
    event_cap: int = 200
    incumbent: float = 0.0
    candidate_weights: tuple[float, ...] = ()
    minimum_gain: float = 1.0


def exact_repair_allowed(
    gate: ExactRepairGate, *, telemetry: SearchTelemetry | None = None
) -> bool:
    if telemetry is not None:
        telemetry.exact_attempts += 1
    if gate.stagnation_iterations < gate.threshold:
        if telemetry is not None:
            telemetry.exact_stagnation_skips += 1
        return False
    if gate.remaining_time_s < gate.minimum_budget_s:
        if telemetry is not None:
            telemetry.exact_budget_skips += 1
        return False
    if gate.neighborhood_tasks > gate.task_cap or gate.neighborhood_events > gate.event_cap:
        if telemetry is not None:
            telemetry.exact_size_skips += 1
        return False
    return not should_skip_exact(
        gate.incumbent,
        list(gate.candidate_weights),
        minimum_gain=gate.minimum_gain,
        telemetry=telemetry,
    )


def select_exact_neighborhood(
    instance: V4Instance,
    incumbent: V4Solution,
    seed_task_ids: set[str],
    *,
    task_cap: int = 40,
    event_cap: int = 200,
) -> tuple[set[str], set[str]]:
    """Select tasks greedily while keeping the event union inside the MIP cap."""
    task_map = {task.task_id: task for task in instance.tasks}
    seeded = sorted(
        (task_map[task_id] for task_id in seed_task_ids if task_id in task_map),
        key=lambda task: (-task.weight, task.task_id),
    )
    uncompleted = sorted(
        (
            task
            for task in instance.tasks
            if task.task_id not in incumbent.completed_tasks
            and task.task_id not in seed_task_ids
        ),
        key=lambda task: (-task.weight, task.deadline_s, task.task_id),
    )
    task_ids: set[str] = set()
    event_ids: set[str] = set()
    for task in seeded + uncompleted:
        if len(task_ids) >= task_cap:
            break
        task_events = {
            event.event_id
            for event in instance.events
            if service_windows(instance, task, event)
        }
        if not task_events or len(event_ids | task_events) > event_cap:
            continue
        task_ids.add(task.task_id)
        event_ids.update(task_events)
    return task_ids, event_ids


def _fixed_loads(
    instance: V4Instance,
    incumbent: V4Solution,
    candidate_task_ids: set[str],
):
    task_map = {task.task_id: task for task in instance.tasks}
    event_map = {event.event_id: event for event in instance.events}
    config_map = {
        (antenna_id, config.config_id): config
        for antenna_id, library in instance.configurations.items()
        for config in library
    }
    block_time = defaultdict(float)
    beam_time = defaultdict(float)
    correlator_time = defaultdict(float)
    transmitted = defaultdict(float)
    terminal_time = defaultdict(float)
    fixed_config: dict[str, str] = {}

    def resolve(service):
        task = task_map[service.task_id]
        event = event_map[service.event_id]
        config = config_map[(service.antenna_id, service.config_id)]
        block = next(
            item
            for item in config.service_blocks
            if item.block_id == service.block_id
        )
        windows = [
            window
            for window in service_windows(instance, task, event)
            if window.route_id == service.route_id
        ]
        if not windows:
            raise ValueError(
                "incumbent service has no matching window: "
                f"{service.task_id}/{service.event_id}/{service.route_id}"
            )
        effective_rate = (
            block.rate_mbps
            * max(windows, key=lambda item: item.duration_s).rate_factor
        )
        previous = fixed_config.get(event.event_id)
        if previous is not None and previous != config.config_id:
            raise ValueError(
                f"fixed services use multiple configurations in event {event.event_id}"
            )
        fixed_config[event.event_id] = config.config_id
        key = (event.event_id, config.config_id)
        block_time[key + (block.block_id,)] += service.duration_s
        beam_time[key] += block.beam_load * service.duration_s
        correlator_time[key] += block.correlator_load * service.duration_s
        terminal_time[(event.event_id, terminal_id(task))] += service.duration_s
        return key, effective_rate

    fixed_volume = tuple(
        service
        for service in incumbent.volume_services
        if service.task_id not in candidate_task_ids
    )
    fixed_continuous = tuple(
        service
        for service in incumbent.continuous_services
        if service.task_id not in candidate_task_ids
    )
    for service in fixed_volume:
        key, _ = resolve(service)
        transmitted[key] += service.volume_mbit
    for service in fixed_continuous:
        key, effective_rate = resolve(service)
        transmitted[key] += effective_rate * service.duration_s
    return {
        "fixed_volume": fixed_volume,
        "fixed_continuous": fixed_continuous,
        "fixed_completed": set(incumbent.completed_tasks) - candidate_task_ids,
        "fixed_config": fixed_config,
        "block_time": block_time,
        "beam_time": beam_time,
        "correlator_time": correlator_time,
        "transmitted": transmitted,
        "terminal_time": terminal_time,
    }


def restricted_mixed_exact_repair(
    instance: V4Instance,
    incumbent: V4Solution,
    candidate_task_ids: set[str],
    *,
    candidate_event_ids: set[str] | None = None,
    time_limit_s: float = 5.0,
    threads: int = 1,
    seed: int = 42,
    task_cap: int = 40,
    event_cap: int = 200,
    telemetry: SearchTelemetry | None = None,
) -> V4Solution | None:
    """Re-optimize only candidate tasks while all other services stay fixed."""
    if len(instance.configurations) != 1:
        return None
    valid_task_ids = {task.task_id for task in instance.tasks}
    candidate_task_ids = set(candidate_task_ids) & valid_task_ids
    if not candidate_task_ids or len(candidate_task_ids) > task_cap:
        return None
    if candidate_event_ids is None:
        candidate_event_ids = {
            event.event_id
            for task in instance.tasks
            if task.task_id in candidate_task_ids
            for event in instance.events
            if service_windows(instance, task, event)
        }
    else:
        candidate_event_ids = set(candidate_event_ids)
    if len(candidate_event_ids) > event_cap:
        return None
    try:
        import gurobipy as gp
        from gurobipy import GRB
    except ImportError:
        return None

    if telemetry is not None:
        telemetry.exact_started += 1
    started = time.perf_counter()
    try:
        antenna_id, library = next(iter(instance.configurations.items()))
        events = sorted(instance.events, key=lambda item: item.start_s)
        task_map = {task.task_id: task for task in instance.tasks}
        candidate_tasks = [task_map[task_id] for task_id in sorted(candidate_task_ids)]
        fixed = _fixed_loads(instance, incumbent, candidate_task_ids)

        model = gp.Model("v4_2_restricted_mixed_repair")
        model.Params.OutputFlag = 0
        model.Params.TimeLimit = max(0.01, time_limit_s)
        model.Params.Threads = threads
        model.Params.Seed = seed

        y = {
            (event.event_id, config.config_id): model.addVar(
                vtype=GRB.BINARY,
                name=f"y[{event.event_id},{config.config_id}]",
            )
            for event in events
            for config in library
        }
        for event in events:
            model.addConstr(
                gp.quicksum(
                    y[(event.event_id, config.config_id)] for config in library
                )
                <= 1
            )
            fixed_config_id = fixed["fixed_config"].get(event.event_id)
            if fixed_config_id is not None:
                for config in library:
                    value = 1.0 if config.config_id == fixed_config_id else 0.0
                    y[(event.event_id, config.config_id)].lb = value
                    y[(event.event_id, config.config_id)].ub = value

        transition_map = {
            (item.from_config, item.to_config): item.preparation_s
            for item in instance.transitions
        }
        prep_in = {
            (event.event_id, config.config_id): gp.LinExpr()
            for event in events
            for config in library
        }
        for boundary_idx, (left, right) in enumerate(zip(events, events[1:])):
            for old in library:
                for new in library:
                    if old.config_id == new.config_id:
                        continue
                    prep = transition_map.get((old.config_id, new.config_id))
                    if prep is None:
                        model.addConstr(
                            y[(left.event_id, old.config_id)]
                            + y[(right.event_id, new.config_id)]
                            <= 1
                        )
                        continue
                    switch = model.addVar(
                        vtype=GRB.BINARY,
                        name=(
                            f"z[{left.event_id},{right.event_id},"
                            f"{old.config_id},{new.config_id}]"
                        ),
                    )
                    model.addConstr(switch <= y[(left.event_id, old.config_id)])
                    model.addConstr(switch <= y[(right.event_id, new.config_id)])
                    model.addConstr(
                        switch
                        >= y[(left.event_id, old.config_id)]
                        + y[(right.event_id, new.config_id)]
                        - 1
                    )
                    remaining = prep
                    persistence_remaining = prep + new.minimum_dwell_s
                    for future in events[boundary_idx + 1 :]:
                        if persistence_remaining <= EPS:
                            break
                        model.addConstr(
                            switch <= y[(future.event_id, new.config_id)]
                        )
                        if remaining > EPS:
                            loss = min(future.duration_s, remaining)
                            prep_in[(future.event_id, new.config_id)] += (
                                loss * switch
                            )
                            remaining -= loss
                        persistence_remaining -= future.duration_s
                    if persistence_remaining > EPS:
                        model.addConstr(switch == 0)
        usable = {}
        for event in events:
            for config in library:
                key = (event.event_id, config.config_id)
                usable[key] = event.duration_s * y[key] - prep_in[key]
                model.addConstr(usable[key] >= 0.0)
        for config in library:
            for idx, event in enumerate(events):
                previous_same = (
                    y[(events[idx - 1].event_id, config.config_id)]
                    if idx > 0
                    else 0.0
                )
                start = model.addVar(
                    vtype=GRB.BINARY,
                    name=f"start[{event.event_id},{config.config_id}]",
                )
                model.addConstr(
                    start
                    >= y[(event.event_id, config.config_id)] - previous_same
                )
                model.addConstr(start <= y[(event.event_id, config.config_id)])
                if idx > 0:
                    model.addConstr(start <= 1 - previous_same)
                remaining = config.minimum_dwell_s
                for future in events[idx:]:
                    if remaining <= EPS:
                        break
                    model.addConstr(
                        start <= y[(future.event_id, config.config_id)]
                    )
                    remaining -= future.duration_s
                if remaining > EPS:
                    model.addConstr(start == 0)

        complete = {
            task.task_id: model.addVar(
                vtype=GRB.BINARY, name=f"complete[{task.task_id}]"
            )
            for task in candidate_tasks
        }
        volume_options = {}
        fdt_nodes = {}
        config_activities = defaultdict(list)
        terminal_activities = defaultdict(list)

        for task in (item for item in candidate_tasks if item.kind == "volume"):
            delivered = []
            fragment_groups = {}
            for event in events:
                if event.event_id not in candidate_event_ids:
                    continue
                for window in service_windows(instance, task, event):
                    for config in library:
                        for block in config.service_blocks:
                            effective_rate = block.rate_mbps * window.rate_factor
                            if effective_rate + EPS < task.minimum_rate_mbps:
                                continue
                            suffix = (
                                f"{task.task_id},{event.event_id},{config.config_id},"
                                f"{block.block_id},{window.route_id}"
                            )
                            active = model.addVar(
                                vtype=GRB.BINARY, name=f"h[{suffix}]"
                            )
                            volume = model.addVar(lb=0.0, name=f"v[{suffix}]")
                            key = (
                                task.task_id,
                                event.event_id,
                                config.config_id,
                                block.block_id,
                                window.route_id,
                            )
                            volume_options[key] = (
                                active,
                                volume,
                                effective_rate,
                                window,
                                block,
                            )
                            model.addConstr(
                                active <= y[(event.event_id, config.config_id)]
                            )
                            model.addConstr(active <= complete[task.task_id])
                            model.addConstr(
                                volume
                                <= effective_rate * window.duration_s * active
                            )
                            model.addConstr(volume >= 1e-6 * active)
                            delivered.append(volume)
                            fragment_key = (
                                window.route_id,
                                config.config_id,
                                block.block_id,
                            )
                            fragment_groups.setdefault(
                                fragment_key, []
                            ).append((event, active))
                            config_activities[
                                (event.event_id, config.config_id)
                            ].append(active)
                            terminal_activities[
                                (event.event_id, terminal_id(task))
                            ].append(volume / effective_rate)
            model.addConstr(
                gp.quicksum(delivered)
                == task.required_volume_mbit * complete[task.task_id]
            )
            fragment_vars = []
            for fragment_index, (_fragment_key, nodes) in enumerate(
                sorted(fragment_groups.items(), key=lambda item: str(item[0]))
            ):
                previous_active = None
                previous_position = None
                for event, active in sorted(
                    nodes, key=lambda item: item[0].start_s
                ):
                    start = model.addVar(
                        vtype=GRB.BINARY,
                        name=(
                            f"fragment_start[{task.task_id},{fragment_index},"
                            f"{event.event_id}]"
                        ),
                    )
                    position = events.index(event)
                    if (
                        previous_active is None
                        or position != previous_position + 1
                    ):
                        model.addConstr(start == active)
                    else:
                        model.addConstr(start >= active - previous_active)
                        model.addConstr(start <= active)
                        model.addConstr(start <= 1 - previous_active)
                    fragment_vars.append(start)
                    previous_active = active
                    previous_position = position
            model.addConstr(
                gp.quicksum(fragment_vars)
                <= task.max_fragments * complete[task.task_id]
            )

        for task in (
            item for item in candidate_tasks if item.kind == "continuous"
        ):
            chain_groups = {}
            for event in events:
                if event.event_id not in candidate_event_ids:
                    continue
                for window in service_windows(instance, task, event):
                    for config in library:
                        for block in config.service_blocks:
                            effective_rate = block.rate_mbps * window.rate_factor
                            if effective_rate + EPS < task.minimum_rate_mbps:
                                continue
                            suffix = (
                                f"{task.task_id},{event.event_id},{config.config_id},"
                                f"{block.block_id},{window.route_id}"
                            )
                            active = model.addVar(
                                vtype=GRB.BINARY, name=f"n[{suffix}]"
                            )
                            duration = model.addVar(
                                lb=0.0, name=f"d[{suffix}]"
                            )
                            chain_key = (
                                window.route_id,
                                config.config_id,
                                block.block_id,
                            )
                            key = (
                                task.task_id,
                                event.event_id,
                                config.config_id,
                                block.block_id,
                                window.route_id,
                            )
                            fdt_nodes[key] = (
                                active,
                                duration,
                                effective_rate,
                                window,
                                block,
                                chain_key,
                            )
                            model.addConstr(
                                active
                                <= y[(event.event_id, config.config_id)]
                            )
                            model.addConstr(active <= complete[task.task_id])
                            model.addConstr(
                                duration <= window.duration_s * active
                            )
                            model.addConstr(duration >= 1e-6 * active)
                            chain_groups.setdefault(chain_key, []).append(
                                (event, active)
                            )
                            config_activities[
                                (event.event_id, config.config_id)
                            ].append(active)
                            terminal_activities[
                                (event.event_id, terminal_id(task))
                            ].append(duration)
            chain_vars = []
            for chain_index, (chain_key, nodes) in enumerate(
                sorted(chain_groups.items(), key=lambda item: str(item[0]))
            ):
                chain = model.addVar(
                    vtype=GRB.BINARY,
                    name=f"chain[{task.task_id},{chain_index}]",
                )
                chain_vars.append(chain)
                starts = []
                previous_active = None
                previous_position = None
                for event, active in sorted(
                    nodes, key=lambda item: item[0].start_s
                ):
                    model.addConstr(active <= chain)
                    start = model.addVar(
                        vtype=GRB.BINARY,
                        name=(
                            f"chain_start[{task.task_id},{chain_index},"
                            f"{event.event_id}]"
                        ),
                    )
                    position = events.index(event)
                    if (
                        previous_active is None
                        or position != previous_position + 1
                    ):
                        model.addConstr(start == active)
                    else:
                        model.addConstr(start >= active - previous_active)
                        model.addConstr(start <= active)
                        model.addConstr(start <= 1 - previous_active)
                    starts.append(start)
                    previous_active = active
                    previous_position = position
                model.addConstr(gp.quicksum(starts) <= chain)
                model.addConstr(chain <= complete[task.task_id])
                model.addConstr(
                    chain
                    <= gp.quicksum(active for _event, active in nodes)
                )
            model.addConstr(
                gp.quicksum(
                    item[1]
                    for key, item in fdt_nodes.items()
                    if key[0] == task.task_id
                )
                == task.required_duration_s * complete[task.task_id]
            )
            model.addConstr(
                gp.quicksum(chain_vars) >= complete[task.task_id]
            )
            model.addConstr(
                gp.quicksum(chain_vars)
                <= (task.max_handovers + 1) * complete[task.task_id]
            )

        for event in events:
            for config in library:
                key = (event.event_id, config.config_id)
                fixed_selected = (
                    1
                    if fixed["fixed_config"].get(event.event_id)
                    == config.config_id
                    else 0
                )
                activities = config_activities[key]
                model.addConstr(y[key] <= fixed_selected + gp.quicksum(activities))
                for block in config.service_blocks:
                    load = []
                    for (
                        task_id,
                        event_id,
                        config_id,
                        block_id,
                        route_id,
                    ), (_, volume, rate, _, _) in volume_options.items():
                        if (
                            event_id == event.event_id
                            and config_id == config.config_id
                            and block_id == block.block_id
                        ):
                            load.append(volume / rate)
                    for (
                        task_id,
                        event_id,
                        config_id,
                        block_id,
                        route_id,
                    ), (active, duration, _, _, _, _) in fdt_nodes.items():
                        if (
                            event_id == event.event_id
                            and config_id == config.config_id
                            and block_id == block.block_id
                        ):
                            load.append(duration)
                    fixed_block = fixed["block_time"][
                        (event.event_id, config.config_id, block.block_id)
                    ]
                    model.addConstr(
                        fixed_block + gp.quicksum(load) <= usable[key]
                    )

                beam_load = []
                correlator_load = []
                transmitted = []
                for (
                    task_id,
                    event_id,
                    config_id,
                    block_id,
                    route_id,
                ), (_, volume, rate, _, block) in volume_options.items():
                    if (
                        event_id == event.event_id
                        and config_id == config.config_id
                    ):
                        duration = volume / rate
                        beam_load.append(block.beam_load * duration)
                        correlator_load.append(block.correlator_load * duration)
                        transmitted.append(volume)
                for (
                    task_id,
                    event_id,
                    config_id,
                    block_id,
                    route_id,
                ), (active, duration, rate, _, block, _) in fdt_nodes.items():
                    if (
                        event_id == event.event_id
                        and config_id == config.config_id
                    ):
                        beam_load.append(block.beam_load * duration)
                        correlator_load.append(block.correlator_load * duration)
                        transmitted.append(rate * duration)
                model.addConstr(
                    fixed["beam_time"][key] + gp.quicksum(beam_load)
                    <= config.max_beams * usable[key]
                )
                model.addConstr(
                    fixed["correlator_time"][key]
                    + gp.quicksum(correlator_load)
                    <= config.max_correlators * usable[key]
                )
                model.addConstr(
                    fixed["transmitted"][key] + gp.quicksum(transmitted)
                    <= config.aggregate_rate_mbps * usable[key]
                )

            terminals = {terminal_id(task) for task in instance.tasks} | {
                terminal
                for event_id, terminal in fixed["terminal_time"]
                if event_id == event.event_id
            }
            for terminal in terminals:
                model.addConstr(
                    fixed["terminal_time"][(event.event_id, terminal)]
                    + gp.quicksum(
                        terminal_activities[(event.event_id, terminal)]
                    )
                    <= event.duration_s
                )

        model.setObjective(
            gp.quicksum(
                task.weight * complete[task.task_id]
                for task in candidate_tasks
            )
            - 1e-8 * gp.quicksum(y.values()),
            GRB.MAXIMIZE,
        )
        model.optimize()
        if model.SolCount == 0:
            return None

        assignments = tuple(
            ConfigAssignment(antenna_id, event.event_id, config.config_id)
            for event in events
            for config in library
            if y[(event.event_id, config.config_id)].X > 0.5
        )
        event_position = {
            event.event_id: index for index, event in enumerate(events)
        }
        volume_fragment_ids = {}
        volume_groups = {}
        for key, option in volume_options.items():
            task_id, event_id, config_id, block_id, route_id = key
            volume_groups.setdefault(
                (task_id, route_id, config_id, block_id), []
            ).append((event_position[event_id], key, option[0].X > 0.5))
        for group_key, nodes in volume_groups.items():
            episode = 0
            previous_position = None
            for position, key, selected in sorted(nodes):
                if not selected:
                    previous_position = None
                    continue
                if (
                    previous_position is None
                    or position != previous_position + 1
                ):
                    episode += 1
                volume_fragment_ids[key] = (
                    f"{group_key[1] or 'route-free'}|{group_key[2]}|"
                    f"{group_key[3]}|episode:{episode}"
                )
                previous_position = position
        candidate_volume = tuple(
            VolumeService(
                task_id,
                antenna_id,
                event_id,
                config_id,
                block_id,
                volume.X / rate,
                volume.X,
                route_id,
                volume_fragment_ids[
                    (task_id, event_id, config_id, block_id, route_id)
                ],
            )
            for (
                task_id,
                event_id,
                config_id,
                block_id,
                route_id,
            ), (_, volume, rate, _, _) in volume_options.items()
            if volume.X > 1e-7
        )
        selected_chain_indices = {}
        for task in (
            item for item in candidate_tasks if item.kind == "continuous"
        ):
            keys = sorted(
                {
                    item[5]
                    for key, item in fdt_nodes.items()
                    if key[0] == task.task_id and item[0].X > 0.5
                },
                key=str,
            )
            selected_chain_indices[task.task_id] = {
                chain_key: idx for idx, chain_key in enumerate(keys)
            }
        candidate_continuous = []
        for (
            task_id,
            event_id,
            config_id,
            block_id,
            route_id,
        ), (active, duration, _, _, _, chain_key) in fdt_nodes.items():
            if duration.X > 1e-7:
                candidate_continuous.append(
                    ContinuousService(
                        task_id,
                        antenna_id,
                        event_id,
                        config_id,
                        block_id,
                        duration.X,
                        route_id,
                        selected_chain_indices[task_id][chain_key],
                    )
                )
        completed = set(fixed["fixed_completed"]) | {
            task.task_id
            for task in candidate_tasks
            if complete[task.task_id].X > 0.5
        }
        solution = V4Solution(
            assignments,
            tuple(fixed["fixed_volume"]) + candidate_volume,
            tuple(fixed["fixed_continuous"]) + tuple(candidate_continuous),
            completed,
            metadata={
                **dict(incumbent.metadata),
                "exact_repair_candidate_tasks": sorted(candidate_task_ids),
                "exact_repair_candidate_events": sorted(candidate_event_ids),
            },
        )
        CompactModel(instance).validate(solution)
        if telemetry is not None:
            telemetry.exact_feasible += 1
        return (
            solution
            if objective_tuple(instance.tasks, solution.completed_tasks)
            > objective_tuple(instance.tasks, incumbent.completed_tasks)
            else None
        )
    except (RuntimeError, ValueError):
        return None
    finally:
        if telemetry is not None:
            telemetry.exact_time_total += time.perf_counter() - started


def small_instance_exact_repair(
    instance: V4Instance,
    incumbent: V4Solution,
    *,
    time_limit_s: float = 5.0,
    task_cap: int = 40,
    telemetry: SearchTelemetry | None = None,
) -> V4Solution | None:
    if len(instance.tasks) > task_cap:
        return None
    return restricted_mixed_exact_repair(
        instance,
        incumbent,
        {task.task_id for task in instance.tasks},
        time_limit_s=time_limit_s,
        task_cap=task_cap,
        telemetry=telemetry,
    )


def restricted_dvt_exact_repair(
    instance: V4Instance,
    incumbent: V4Solution,
    candidate_task_ids: set[str],
    *,
    candidate_event_ids: set[str] | None = None,
    time_limit_s: float = 5.0,
    telemetry: SearchTelemetry | None = None,
) -> V4Solution | None:
    """Backward-compatible name for the mixed fixed-state neighborhood repair."""
    return restricted_mixed_exact_repair(
        instance,
        incumbent,
        candidate_task_ids,
        candidate_event_ids=candidate_event_ids,
        time_limit_s=time_limit_s,
        telemetry=telemetry,
    )
