"""V4.8 validator wrapper for episode-based SA retargeting reservations."""

from __future__ import annotations

from collections import defaultdict

from .service_rules import EPS
from .validator_grid import validate_solution as _validate_grid


def _sa_setup_errors(instance, solution) -> list[str]:
    events = {event.event_id: event for event in instance.events}
    configs = {
        (antenna_id, config.config_id): config
        for antenna_id, library in instance.configurations.items()
        for config in library
    }

    block_time: defaultdict[tuple[str, str, str, str], float] = defaultdict(float)
    setup_starts: defaultdict[tuple[str, str, str, str], int] = defaultdict(int)
    grouped: defaultdict[tuple, list] = defaultdict(list)

    services = list(solution.continuous_services) + list(solution.volume_services)
    for service in services:
        config = configs.get((service.antenna_id, service.config_id))
        event = events.get(service.event_id)
        if config is None or event is None:
            continue
        block = next(
            (item for item in config.service_blocks if item.block_id == service.block_id),
            None,
        )
        if block is None or block.access_type != "SA" or block.preparation_s <= EPS:
            continue
        capacity_key = (
            service.antenna_id,
            service.event_id,
            service.config_id,
            service.block_id,
        )
        block_time[capacity_key] += service.duration_s
        if hasattr(service, "fragment_id"):
            identity = (
                "volume",
                service.antenna_id,
                service.block_id,
                service.task_id,
                service.fragment_id or service.route_id,
            )
        else:
            identity = (
                "continuous",
                service.antenna_id,
                service.block_id,
                service.task_id,
                service.route_id,
                service.chain_index,
            )
        grouped[identity].append((event, service, block))

    for nodes in grouped.values():
        ordered = sorted(nodes, key=lambda item: (item[0].start_s, item[0].end_s))
        previous_event = None
        for event, service, block in ordered:
            starts_episode = (
                previous_event is None
                or event.start_s > previous_event.end_s + EPS
            )
            if starts_episode:
                setup_starts[
                    (
                        service.antenna_id,
                        service.event_id,
                        service.config_id,
                        service.block_id,
                    )
                ] += 1
            previous_event = event

    errors: list[str] = []
    for key in sorted(set(block_time) | set(setup_starts)):
        antenna_id, event_id, config_id, block_id = key
        config = configs.get((antenna_id, config_id))
        event = events.get(event_id)
        if config is None or event is None:
            continue
        block = next(
            (item for item in config.service_blocks if item.block_id == block_id),
            None,
        )
        if block is None:
            continue
        reserved_setup = setup_starts[key] * block.preparation_s
        load = block_time[key] + reserved_setup
        if load > event.duration_s + EPS:
            errors.append(
                "SA setup/service capacity exceeded "
                f"{antenna_id}/{event_id}/{block_id}: service={block_time[key]:.3f}s, "
                f"setup={reserved_setup:.3f}s, event={event.duration_s:.3f}s"
            )
    return errors


def validate_solution(instance, solution, *, exact_joint: bool = False) -> list[str]:
    # Retire the earlier event-end gap check. It treated every event piece as a
    # separate mechanical retargeting and could charge the same continuous task
    # repeatedly. The V4.8 check below reserves setup once per positive SA episode.
    errors = [
        error
        for error in _validate_grid(instance, solution)
        if not (
            error.startswith("SA block ")
            and "preparation time violated" in error
        )
    ]
    # Joint exact-interval schedules reserve SA setup on the absolute
    # physical timeline; setup may cross an event boundary.  The legacy V4.8
    # event validator charges the whole setup to the service's first event,
    # which is intentionally retained for historical single-payload runs but
    # would reject valid exact joint schedules.  The joint validator performs
    # the authoritative absolute-time SA check instead.
    if not exact_joint:
        errors.extend(_sa_setup_errors(instance, solution))
    return errors
