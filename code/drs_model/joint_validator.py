"""Strict semantic checks for global multi-provider solutions.

Event airtime is useful for capacity accounting, but it is not a physical
execution interval.  The strict joint validator therefore accepts a solution
only when every service record carries an exact ``[start_s, end_s)`` interval
and a stable ``segment_id``.  Legacy event-only solutions remain readable for
historical single-payload tests, but cannot be presented as joint solutions.
"""

from __future__ import annotations

from collections import defaultdict

from .validator import validate_solution
from exact_resource_index import build_exact_resource_index
from drs_model.service_rules import (
    MIN_REAL_CONTINUOUS_SERVICE_S,
    MIN_REAL_VOLUME_SERVICE_S,
    event_preparation_by_assignment,
)
from .resource_rules import continuity_configuration_key, task_block_compatible
from plan_signature import PlanColumn
from .user_switching import user_switch_errors

TOL = 1e-7


def _route_index(instance):
    return {route.route_id: route for route in instance.routes}


def _provider(route) -> str:
    return route.relay_id or route.gateway_id or "unknown-provider"


def _window(route) -> str:
    return route.window_id or route.route_id


def service_interval(service):
    if service.start_s is None and service.end_s is None:
        return None
    if service.start_s is None or service.end_s is None:
        return "partial"
    return (float(service.start_s), float(service.end_s))


def _overlap(left, right) -> bool:
    return left[0] < right[1] - TOL and right[0] < left[1] - TOL


def _strict_preparation_by_assignment(instance, solution):
    """Return the target-configuration preparation occupying each event.

    The ordinary event validator charges preparation as a duration.  For an
    exact interval audit we also need its location: preparation occupies the
    beginning of the target configuration's event span.  Missing transitions
    are represented by ``inf`` so a service cannot silently use an illegal
    configuration change.
    """
    return event_preparation_by_assignment(instance, solution.configurations)


def _strict_segment_checks(instance, solution, errors: list[str]) -> None:
    tasks = {task.task_id: task for task in instance.tasks}
    routes = _route_index(instance)
    events = {event.event_id: event for event in instance.events}
    configs = {
        (provider, config.config_id): config
        for provider, library in instance.configurations.items()
        for config in library
    }
    preparation = _strict_preparation_by_assignment(instance, solution)
    minimum_volume_service_s = float(
        solution.metadata.get("min_volume_service_s", MIN_REAL_VOLUME_SERVICE_S)
    )
    services = (*solution.volume_services, *solution.continuous_services)
    by_task = defaultdict(list)

    def physical_segment_identity(service, route):
        """Return the invariant physical identity of one exact segment piece.

        Event pieces may share a segment identifier only when they are pieces
        of the same candidate: one original window, one physical antenna and
        block, and, for MA, one configuration.  Fixed SA deliberately uses the
        common ``FIXED-SA`` continuity key so a continuous SA segment may span
        an MA configuration boundary without becoming a new fragment.
        """
        config = configs.get((service.antenna_id, service.config_id))
        if config is None:
            return None
        block = next(
            (item for item in config.service_blocks if item.block_id == service.block_id),
            None,
        )
        if block is None:
            return None
        return (
            _provider(route),
            _window(route),
            block.access_type.upper(),
            service.antenna_id,
            continuity_configuration_key(service.config_id, block),
            service.block_id,
        )

    for service in services:
        route = routes.get(service.route_id)
        interval = service_interval(service)
        if route is None:
            errors.append(f"joint service has unknown route {service.task_id}/{service.route_id}")
            continue
        if interval is None:
            errors.append(f"joint service lacks exact interval {service.task_id}/{service.event_id}")
            continue
        if interval == "partial":
            errors.append(f"joint service has partial exact interval {service.task_id}/{service.event_id}")
            continue
        start, end = interval
        if end <= start + TOL:
            errors.append(f"joint service has nonpositive interval {service.task_id}/{service.event_id}")
            continue
        if (
            task := tasks.get(service.task_id)
        ) is not None and task.kind == "continuous":
            if end - start < MIN_REAL_CONTINUOUS_SERVICE_S - TOL:
                errors.append(
                    f"continuous service piece is shorter than minimum service duration "
                    f"{service.task_id}/{service.event_id}"
                )
        if abs((end - start) - float(service.duration_s)) > 1e-5:
            errors.append(f"joint service duration disagrees with interval {service.task_id}/{service.event_id}")
        if start < route.start_s - TOL or end > route.end_s + TOL:
            errors.append(f"joint service leaves original visibility window {service.task_id}/{service.route_id}")
        event = events.get(service.event_id)
        if event is not None and (start < event.start_s - TOL or end > event.end_s + TOL):
            errors.append(f"joint event piece leaves event interval {service.task_id}/{service.event_id}")
        config = configs.get((service.antenna_id, service.config_id))
        block = next(
            (item for item in config.service_blocks if item.block_id == service.block_id),
            None,
        ) if config is not None else None
        if hasattr(service, "volume_mbit") and block is not None:
            expected_volume = (
                float(block.rate_mbps)
                * float(route.rate_factor)
                * float(service.duration_s)
            )
            if abs(float(service.volume_mbit) - expected_volume) > 1e-5:
                errors.append(
                    f"joint volume disagrees with fixed effective rate {service.task_id}"
                )
        if event is not None:
            if block is not None and block.access_type == "MA":
                prep = preparation.get((service.antenna_id, service.event_id), 0.0)
                if prep == float("inf"):
                    errors.append(
                        f"joint MA service uses unavailable configuration transition {service.task_id}/{service.event_id}"
                    )
                elif prep > TOL and start < event.start_s + prep - TOL:
                    errors.append(
                        f"joint MA service overlaps configuration preparation {service.task_id}/{service.event_id}"
                    )
        if not service.segment_id:
            errors.append(f"joint service lacks segment_id {service.task_id}/{service.event_id}")
        by_task[service.task_id].append((service, route, interval))

    for task_id in solution.completed_tasks:
        task = tasks.get(task_id)
        rows = by_task.get(task_id, [])
        if task is None or not rows:
            continue
        identities_by_segment = defaultdict(set)
        for service, route, _interval in rows:
            if not service.segment_id:
                continue
            identity = physical_segment_identity(service, route)
            if identity is not None:
                identities_by_segment[service.segment_id].add(identity)
        for segment_id, identities in identities_by_segment.items():
            if len(identities) > 1:
                errors.append(
                    f"segment changes physical candidate identity {task_id}/{segment_id}"
                )
        if task.kind == "continuous":
            providers = {_provider(route) for _service, route, _interval in rows}
            windows = {_window(route) for _service, route, _interval in rows}
            segments = {service.segment_id for service, _route, _interval in rows}
            if any(route.path_kind != "relay_access" for _service, route, _interval in rows):
                errors.append(f"duration-demand task uses a non-relay provider {task_id}")
            if len(providers) != 1:
                errors.append(f"duration-demand task is not single-provider {task_id}")
            if len(windows) != 1:
                errors.append(f"duration-demand task is not single-window {task_id}")
            if len(segments) != 1:
                errors.append(f"duration-demand task is not single-segment {task_id}")
            ordered = sorted((interval for _service, _route, interval in rows if interval != "partial"), key=lambda item: item[0])
            for left, right in zip(ordered, ordered[1:]):
                if abs(left[1] - right[0]) > TOL:
                    errors.append(f"duration-demand task has a physical gap {task_id}")
            if ordered and abs(sum(end - start for start, end in ordered) - task.required_duration_s) > 1e-5:
                errors.append(f"duration-demand task duration mismatch {task_id}")
        else:
            segment_ids = {service.segment_id for service, _route, _interval in rows}
            if None in segment_ids or len(segment_ids) > int(task.max_fragments):
                errors.append(f"volume task exceeds segment limit {task_id}")
            by_provider_window = defaultdict(set)
            for service, route, _interval in rows:
                by_provider_window[(_provider(route), _window(route))].add(service.segment_id)
            for key, ids in by_provider_window.items():
                if len(ids) > 1:
                    errors.append(f"volume task uses multiple segments in one original window {task_id}/{key[0]}/{key[1]}")
            ordered = sorted((interval for _service, _route, interval in rows if interval != "partial"), key=lambda item: item[0])
            for left, right in zip(ordered, ordered[1:]):
                if _overlap(left, right):
                    errors.append(f"volume task has overlapping segments {task_id}")
            by_segment = defaultdict(list)
            for service, _route, interval in rows:
                if interval != "partial":
                    by_segment[service.segment_id].append(interval)
            for segment_id, segment_rows in by_segment.items():
                segment_rows.sort(key=lambda item: item[0])
                segment_duration = sum(end - start for start, end in segment_rows)
                if segment_duration < minimum_volume_service_s - TOL:
                    errors.append(
                        f"volume segment is shorter than minimum service duration "
                        f"{task_id}/{segment_id}"
                    )
                for left, right in zip(segment_rows, segment_rows[1:]):
                    if abs(left[1] - right[0]) > TOL:
                        errors.append(f"volume segment has a physical gap {task_id}/{segment_id}")

    # One physical user terminal may not have two links active at once,
    # regardless of whether the links use different relays or a ground station.
    task_by_id = {task.task_id: task for task in instance.tasks}
    by_terminal = defaultdict(list)
    for task_id, rows in by_task.items():
        task = task_by_id.get(task_id)
        if task is None:
            continue
        terminal = task.user_id.strip() or task_id
        for service, route, interval in rows:
            if interval != "partial":
                by_terminal[terminal].append((task_id, service, interval))
    for terminal, rows in by_terminal.items():
        for index, (left_id, _left_service, left_interval) in enumerate(rows):
            for right_id, _right_service, right_interval in rows[index + 1:]:
                if left_id != right_id and _overlap(left_interval, right_interval):
                    errors.append(f"terminal has overlapping links {terminal}: {left_id}/{right_id}")


def _strict_resource_checks(instance, solution, errors: list[str]) -> None:
    """Check instantaneous resource overlap of serialized exact intervals.

    Event-integrated airtime is not sufficient once exact intervals are
    serialized: two services can have a feasible total airtime while sharing
    the same SA block, code, frequency, beam, or correlator at the same
    seconds.  This sweep is deliberately independent of the event grid.
    """
    configs = {
        (provider, config.config_id): config
        for provider, library in instance.configurations.items()
        for config in library
    }
    routes = _route_index(instance)
    rows = []
    for service in (*solution.volume_services, *solution.continuous_services):
        interval = service_interval(service)
        route = routes.get(service.route_id)
        config = configs.get((service.antenna_id, service.config_id))
        if interval in (None, "partial") or route is None or config is None:
            continue
        block = next((item for item in config.service_blocks if item.block_id == service.block_id), None)
        if block is not None:
            row = (service, route, config, block, interval)
            rows.append(row)
    by_provider = defaultdict(list)
    for row in rows:
        by_provider[row[0].antenna_id].append(row)

    for provider, provider_rows in by_provider.items():
        endpoints = sorted({point for _service, _route, _config, _block, interval in provider_rows for point in interval})
        for left, right in zip(endpoints, endpoints[1:]):
            if right <= left + TOL:
                continue
            active = [row for row in provider_rows if row[4][0] < (left + right) / 2 < row[4][1]]
            sa_blocks = defaultdict(list)
            ma_rows = []
            for row in active:
                service, route, config, block, _interval = row
                if block.access_type == "SA":
                    sa_blocks[block.block_id].append(service.task_id)
                else:
                    ma_rows.append(row)
            for block_id, task_ids in sa_blocks.items():
                if len(task_ids) > 1:
                    errors.append(
                        f"exact SA overlap {provider}/{block_id}: {','.join(sorted(set(task_ids)))}"
                    )
            beam = sum(row[3].beam_load for row in ma_rows)
            correlator = sum(row[3].correlator_load for row in ma_rows)
            if ma_rows and beam > max(row[2].max_beams for row in ma_rows) + TOL:
                errors.append(f"exact MA beam capacity exceeded {provider}")
            if ma_rows and correlator > max(row[2].max_correlators for row in ma_rows) + TOL:
                errors.append(f"exact MA correlator capacity exceeded {provider}")
            aggregate_rate = sum(row[3].rate_mbps * row[1].rate_factor for row in ma_rows)
            if ma_rows and aggregate_rate > max(row[2].aggregate_rate_mbps for row in ma_rows) + TOL:
                errors.append(f"exact MA aggregate-rate capacity exceeded {provider}")
            frequency = defaultdict(float)
            code = defaultdict(float)
            interference = defaultdict(float)
            for _service, _route, _config, block, _interval in ma_rows:
                frequency[block.frequency_slice] += block.frequency_load
                if block.code_slot is not None:
                    code[block.code_slot] += block.code_load
                if block.interference_group:
                    interference[block.interference_group] += block.interference_load
            for identifier, load in frequency.items():
                capacity = max(
                    row[2].frequency_capacities.get(identifier, 0.0)
                    for row in ma_rows
                )
                if load > capacity + TOL:
                    errors.append(f"exact MA frequency capacity exceeded {provider}/{identifier}")
            for identifier, load in code.items():
                capacity = max(row[2].code_capacities.get(identifier, 0.0) for row in ma_rows)
                if load > capacity + TOL:
                    errors.append(f"exact MA code capacity exceeded {provider}/{identifier}")
            for identifier, load in interference.items():
                capacity = max(row[2].interference_capacities.get(identifier, 0.0) for row in ma_rows)
                if load > capacity + TOL:
                    errors.append(f"exact MA interference capacity exceeded {provider}/{identifier}")

    # Re-run the same endpoint-refined index used by the heuristic catalogue
    # and the final strict audit.  The detailed checks above retain their
    # legacy diagnostic messages, while this shared pass guarantees that a
    # resource key cannot silently diverge between search and validation.
    shared_columns = [PlanColumn("validator", "__all__", solution, {})]
    shared_loads, shared_capacities, _atom_count = build_exact_resource_index(
        instance, {}, shared_columns
    )
    for key, amount in shared_loads[0].items():
        if key not in shared_capacities or amount <= shared_capacities[key] + TOL:
            continue
        dimension = key[0]
        errors.append(
            f"shared exact resource capacity exceeded {dimension}: "
            f"load={amount:.6f}, capacity={shared_capacities[key]:.6f}"
        )


def _catalogue_task_checks(instance, solution, errors: list[str]) -> None:
    """Validate the intrinsic task equation without a global resource sweep."""
    tasks = {task.task_id: task for task in instance.tasks}
    routes = _route_index(instance)
    event_ids = {event.event_id for event in instance.events}
    configs = {
        (provider, config.config_id): config
        for provider, library in instance.configurations.items()
        for config in library
    }
    delivered = defaultdict(float)
    durations = defaultdict(float)
    services = (*solution.volume_services, *solution.continuous_services)
    completed = set(solution.completed_tasks)
    service_tasks = {service.task_id for service in services}
    for task_id in sorted(service_tasks - completed):
        errors.append(f"catalogue service belongs to uncompleted task {task_id}")
    for task_id in sorted(completed - service_tasks):
        errors.append(f"catalogue completed task has no service {task_id}")

    for service in services:
        task = tasks.get(service.task_id)
        route = routes.get(service.route_id)
        config = configs.get((service.antenna_id, service.config_id))
        block = next(
            (
                item
                for item in config.service_blocks
                if item.block_id == service.block_id
            ),
            None,
        ) if config is not None else None
        if task is None:
            errors.append(f"catalogue service references unknown task {service.task_id}")
            continue
        if service.event_id not in event_ids:
            errors.append(f"catalogue service references unknown event {service.event_id}")
        if route is None or route.task_id != task.task_id:
            errors.append(
                f"catalogue service references wrong route {task.task_id}/{service.route_id}"
            )
        if config is None or block is None:
            errors.append(
                f"catalogue service references unknown cell "
                f"{service.antenna_id}/{service.config_id}/{service.block_id}"
            )
            continue
        if not task_block_compatible(task, config, block):
            errors.append(
                f"catalogue service uses incompatible cell {task.task_id}/{service.block_id}"
            )
        route_factor = float(route.rate_factor) if route is not None else 1.0
        effective_rate = float(block.rate_mbps) * route_factor
        if effective_rate + TOL < float(task.minimum_rate_mbps):
            errors.append(f"catalogue service violates minimum rate {task.task_id}")
        if hasattr(service, "volume_mbit"):
            if task.kind != "volume":
                errors.append(f"catalogue volume service uses wrong task {task.task_id}")
            delivered[task.task_id] += float(service.volume_mbit)
        else:
            if task.kind != "continuous":
                errors.append(f"catalogue continuous service uses wrong task {task.task_id}")
            durations[task.task_id] += float(service.duration_s)

    for task_id in sorted(completed):
        task = tasks.get(task_id)
        if task is None:
            errors.append(f"catalogue completed unknown task {task_id}")
        elif task.kind == "volume" and abs(
            delivered[task_id] - float(task.required_volume_mbit)
        ) > 1e-6:
            errors.append(f"catalogue completed volume mismatch {task_id}")
        elif task.kind == "continuous" and abs(
            durations[task_id] - float(task.required_duration_s)
        ) > 1e-6:
            errors.append(f"catalogue completed duration mismatch {task_id}")


def validate_joint_solution(instance, solution, *, catalogue_column: bool = False) -> list[str]:
    """Return resource-level errors plus global task-completion checks.

    Calling the joint validator always requests strict interval semantics.
    Metadata is provenance, not a switch that can silently downgrade checks.
    """

    # Catalogue construction validates one task-pattern at a time.  Running
    # the full global event/resource sweep for every single-task column is
    # needlessly quadratic in the number of event atoms; cross-column exact
    # conflicts are checked once after the pool is assembled by
    # ``attach_exact_resource_loads`` and the final strict audit.  The column
    # path still performs all task/window/segment/configuration checks below.
    errors = [] if catalogue_column else list(
        validate_solution(
            instance,
            solution,
            exact_joint=True,
        )
    )
    if catalogue_column:
        _catalogue_task_checks(instance, solution, errors)
    _strict_segment_checks(instance, solution, errors)
    errors.extend(user_switch_errors(instance, solution))
    if not catalogue_column:
        _strict_resource_checks(instance, solution, errors)
    return errors


__all__ = ["validate_joint_solution"]
