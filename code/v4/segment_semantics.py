"""Materialization of exact window-level intervals from event service pieces."""

from __future__ import annotations

from collections import defaultdict

from .service_rules import event_preparation_by_assignment

TOL = 1e-7


def _assignment_map(configuration_assignments):
    """Normalize a serialized configuration plan to ``(provider,event)`` keys."""
    if configuration_assignments is None:
        return None
    if isinstance(configuration_assignments, dict):
        return dict(configuration_assignments)
    return {
        (item.antenna_id, item.event_id): item.config_id
        for item in configuration_assignments
    }


def materialize_service_segments(
    instance,
    services,
    *,
    configuration_assignments=None,
    placement="default",
):
    """Return services with deterministic exact intervals and segment IDs.

    The event model supplies an amount of airtime per event.  This routine
    embeds that airtime into the original visibility window.  A chain spanning
    multiple events is accepted as one physical segment only when every
    interior event is fully occupied; otherwise its pieces are deliberately
    split into separate segments so the strict validator rejects an invalid
    completion rather than silently calling it continuous.
    """
    # A serialized catalogue already carries the authoritative physical
    # interval and segment identity.  Re-running this event-to-interval pass
    # would move the service and invalidate the resource loads used by the
    # catalogue master.  Only legacy event-only records are materialized.
    services = tuple(services)
    if services and all(
        item.start_s is not None
        and item.end_s is not None
        and item.segment_id
        and item.window_id
        for item in services
    ):
        return services
    events = {event.event_id: event for event in instance.events}
    routes = {route.route_id: route for route in instance.routes}
    grouped = defaultdict(list)
    for index, service in enumerate(services):
        route = routes.get(service.route_id)
        event = events.get(service.event_id)
        if route is None or event is None:
            continue
        if service.segment_id:
            group_id = service.segment_id
        elif getattr(service, "fragment_id", None):
            group_id = service.fragment_id
        elif hasattr(service, "chain_index"):
            # A fixed SA physical block remains one service chain across MA
            # configuration changes; the configuration is deliberately not a
            # continuity key for duration-demand tasks.
            group_id = f"{service.task_id}|{service.route_id}|chain:{service.chain_index}|{service.block_id}"
        else:
            group_id = f"{service.task_id}|{service.route_id}|{service.config_id}|{service.block_id}"
        grouped[group_id].append((index, service, route, event))

    replacements = {}
    for group_id, rows in grouped.items():
        rows.sort(key=lambda item: (item[3].start_s, item[3].end_s, item[0]))
        episode = 0
        previous = None
        episode_rows = []

        def flush(items, episode_index):
            if not items:
                return
            segment_id = f"{group_id}|segment:{episode_index + 1}"
            # A fragment/chain that spans adjacent events must be placed
            # against the event boundaries.  This applies to both duration
            # services and volume services: anchoring the first volume piece
            # at event.start would leave a false gap before the next event.
            continuous_chain = len(items) > 1 or hasattr(items[0][1], "chain_index")
            last = len(items) - 1
            # The placement variant selects which edge of the first event the
            # leading piece is anchored to.  A chain keeps its first piece at
            # the chosen edge; the packing loop below then enforces physical
            # contiguity from that anchor.  Interior pieces must still bridge
            # their complete event regardless of placement.
            anchor_edge = "start" if placement == "earliest" else (
                "end" if placement == "latest" else (
                    "end" if continuous_chain else "start"
                )
            )
            for position, (index, service, route, event) in enumerate(items):
                duration = float(service.duration_s)
                if duration <= TOL or duration > event.duration_s + TOL:
                    continue
                if len(items) == 1:
                    start = (
                        event.end_s - duration
                        if anchor_edge == "end"
                        else event.start_s
                    )
                elif position == 0:
                    start = (
                        event.end_s - duration
                        if anchor_edge == "end"
                        else event.start_s
                    )
                elif position == last:
                    start = event.start_s
                else:
                    # Interior event pieces must bridge the complete event;
                    # partial airtime would create a physical gap.
                    if abs(duration - event.duration_s) > 1e-5:
                        continue
                    start = event.start_s
                end = start + duration
                if start < route.start_s - TOL or end > route.end_s + TOL:
                    continue
                replacements[index] = (start, end, segment_id, route.window_id or route.route_id)

        for row in rows:
            _index, _service, route, event = row
            if previous is not None:
                _prev_index, _prev_service, prev_route, prev_event = previous
                adjacent = (
                    prev_event.end_s >= event.start_s - TOL
                    and prev_route.route_id == route.route_id
                )
                if not adjacent:
                    flush(episode_rows, episode)
                    episode += 1
                    episode_rows = []
            episode_rows.append(row)
            previous = row
        flush(episode_rows, episode)

    output = list(services)
    # Event airtime constraints guarantee that a terminal has enough total
    # time, but they do not choose positions inside the event.  Pack the
    # materialized intervals per physical terminal so two links cannot be
    # placed on the same seconds merely because both were anchored at the
    # event end.  A segment spanning adjacent events is never shifted: moving
    # one piece would introduce a physical gap and must fail closed instead.
    tasks = {task.task_id: task for task in instance.tasks}
    horizon_start = min((float(event.start_s) for event in instance.events), default=0.0)
    configs = {
        (provider, config.config_id): config
        for provider, library in instance.configurations.items()
        for config in library
    }
    # Use the same initial/idle and configuration-transition preparation
    # semantics as the strict validator.  Event pieces do not carry a
    # separate ready-time field, so derive the provider/event preparation
    # map once from the serialized configuration IDs before placing service
    # intervals.
    assignments = configuration_assignments
    if assignments is None:
        # Legacy event-only records do not carry a provider-level state plan.
        # Keep this fallback for historical single-provider paths, but all
        # joint/Gurobi callers must pass their actual configuration sequence.
        assignments = {
            (service.antenna_id, service.event_id): service.config_id
            for service in services
            if service.config_id
        }
    preparation = event_preparation_by_assignment(instance, assignments)
    slots = defaultdict(list)
    # Terminal pieces are event-local because every service piece is required
    # to lie inside its event.  Physical SA/MA exclusive resources, however,
    # use absolute planning-time intervals: an SA setup may start in the
    # preceding event and a segment may meet an event boundary without
    # resetting the resource timeline.
    resource_slots = defaultdict(list)
    last_end_by_segment = {}
    packed = {}
    indexed = sorted(
        replacements.items(),
        key=lambda item: (
            events[output[item[0]].event_id].start_s,
            0 if hasattr(output[item[0]], "chain_index") else 1,
            output[item[0]].task_id,
        ),
    )
    for index, (start, end, segment_id, window_id) in indexed:
        service = output[index]
        event = events[service.event_id]
        task = tasks.get(service.task_id)
        terminal = (task.user_id.strip() if task is not None else "") or service.task_id
        duration = end - start
        config = configs.get((service.antenna_id, service.config_id))
        block = next(
            (item for item in config.service_blocks if item.block_id == service.block_id),
            None,
        ) if config is not None else None
        desired = start
        previous_end = last_end_by_segment.get(segment_id)
        if previous_end is not None:
            desired = previous_end
            if desired < event.start_s - TOL or desired > event.end_s + TOL:
                continue
        # Materialization handles one task/segment at a time and therefore has
        # no different-user predecessor to charge.  User-dependent SA/MA
        # switching is enforced after the global service sequence is known.
        setup_duration = 0.0
        exclusive_keys = []
        if block is not None and block.access_type == "SA":
            exclusive_keys.append(("sa", service.antenna_id, block.block_id))
        elif block is not None and block.access_type == "MA":
            # FDM channels and code slots with unit capacity are exclusive.
            # Fractional loads (e.g., CDM frequency load 0.25) are left to
            # the exact validator's load sweep rather than over-restricting
            # interval placement here.
            if block.frequency_load >= 1.0 - TOL and config.frequency_capacities.get(block.frequency_slice, 0.0) <= 1.0 + TOL:
                exclusive_keys.append(("frequency", service.antenna_id, block.frequency_slice))
            if block.code_slot is not None and block.code_load >= 1.0 - TOL and config.code_capacities.get(block.code_slot, 0.0) <= 1.0 + TOL:
                exclusive_keys.append(("code", service.antenna_id, block.code_slot))
        ma_preparation = 0.0
        if block is not None and block.access_type == "MA":
            ma_preparation = preparation.get(
                (service.antenna_id, service.event_id), 0.0
            )
            if ma_preparation == float("inf"):
                continue
        candidate = max(
            event.start_s + float(ma_preparation),
            desired,
        )
        # Retain the horizon guard for legacy callers; setup_duration is zero
        # under sequence-dependent switching.
        if candidate - setup_duration < horizon_start - TOL:
            continue
        event_slots = slots[(event.event_id, terminal)]
        for occupied_start, occupied_end in sorted(event_slots):
            if candidate + duration <= occupied_start + TOL:
                break
            if candidate < occupied_end - TOL:
                candidate = occupied_end
        # Reserve [candidate-setup, candidate) and [candidate, candidate+duration)
        # together.  Setup occupies the SA block but not the user terminal.
        # A short fixed-point loop is enough because every shift moves the
        # candidate to the end of a conflicting interval.
        for _ in range(len(exclusive_keys) + 2):
            conflicts = []
            for key in exclusive_keys:
                conflicts.extend(resource_slots[key])
            conflict_end = None
            setup_start = candidate - setup_duration
            for occupied_start, occupied_end in sorted(conflicts):
                if setup_start < occupied_end - TOL and occupied_start < candidate + duration - TOL:
                    conflict_end = occupied_end if conflict_end is None else max(conflict_end, occupied_end)
            if conflict_end is None:
                break
            candidate = max(candidate, conflict_end + setup_duration)
        if candidate + duration > event.end_s + TOL:
            continue
        if previous_end is not None and abs(candidate - desired) > TOL:
            continue
        packed[index] = (candidate, candidate + duration, segment_id, window_id)
        event_slots.append((candidate, candidate + duration))
        for key in exclusive_keys:
            if setup_duration > TOL:
                resource_slots[key].append(
                    (candidate - setup_duration, candidate)
                )
            resource_slots[key].append((candidate, candidate + duration))
        last_end_by_segment[segment_id] = candidate + duration

    replacements = packed
    for index, (start, end, segment_id, window_id) in replacements.items():
        service = output[index]
        if hasattr(service, "volume_mbit"):
            output[index] = type(service)(
                service.task_id, service.antenna_id, service.event_id,
                service.config_id, service.block_id, service.duration_s,
                service.volume_mbit, service.route_id, service.fragment_id,
                start, end, window_id, segment_id,
            )
        else:
            output[index] = type(service)(
                service.task_id, service.antenna_id, service.event_id,
                service.config_id, service.block_id, service.duration_s,
                service.route_id, service.chain_index,
                start, end, window_id, segment_id,
            )
    return tuple(output)


def materialize_service_bundle(
    instance,
    volume_services,
    continuous_services,
    *,
    configuration_assignments=None,
    placement="default",
):
    """Materialize both service classes in one shared terminal/resource pass.

    Joint schedules must not reconstruct volume and duration services
    independently: the two classes share user terminals and provider
    resources.  Keeping this operation in one function also ensures that a
    real provider-level configuration plan, when supplied, is used for both
    classes.
    """
    volume_services = tuple(volume_services)
    continuous_services = tuple(continuous_services)
    combined = materialize_service_segments(
        instance,
        (*volume_services, *continuous_services),
        configuration_assignments=configuration_assignments,
        placement=placement,
    )
    volume_count = len(volume_services)
    return (
        tuple(combined[:volume_count]),
        tuple(combined[volume_count:]),
    )


__all__ = ["materialize_service_segments", "materialize_service_bundle"]
