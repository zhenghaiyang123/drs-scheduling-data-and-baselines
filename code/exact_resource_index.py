"""Shared exact-interval resource indexing for joint completion patterns.

The event-integrated loads remain useful as a cheap strengthening bound, but
they cannot detect two feasible airtime pieces that occupy the same seconds.
This module builds one endpoint-refined atom grid for a frozen pattern pool and
adds exact instantaneous resource loads to every column.  It is deliberately
independent of Gurobi and the heuristic operators.
"""

from __future__ import annotations

from bisect import bisect_right
from collections import OrderedDict, defaultdict

from plan_signature import PlanColumn
from drs_model.solution import ConfigAssignment, V4Solution
from drs_model.service_rules import event_preparation_by_assignment

TOL = 1e-7


def _config_index(instance):
    return {
        (provider, config.config_id): config
        for provider, library in instance.configurations.items()
        for config in library
    }


_EVENT_LOOKUP_CACHE = OrderedDict()
_MAX_EVENT_LOOKUP_CACHES = 8


def _event_at(events, midpoint):
    """Return the event containing ``midpoint`` in logarithmic time.

    Exact-resource indexing is called once per catalogue column.  The previous
    implementation scanned the complete event list for every endpoint atom;
    with thousands of events and hundreds of columns this became quadratic in
    the event count and dominated candidate generation.  Event intervals are
    ordered and disjoint, so binary search is exact and preserves semantics.
    """
    key = id(events)
    cached = _EVENT_LOOKUP_CACHE.get(key)
    if cached is None or cached[0] is not events:
        starts = tuple(float(event.start_s) for event in events)
        _EVENT_LOOKUP_CACHE[key] = (events, starts)
        _EVENT_LOOKUP_CACHE.move_to_end(key)
        while len(_EVENT_LOOKUP_CACHE) > _MAX_EVENT_LOOKUP_CACHES:
            _EVENT_LOOKUP_CACHE.popitem(last=False)
    else:
        starts = cached[1]
        _EVENT_LOOKUP_CACHE.move_to_end(key)
    index = bisect_right(starts, float(midpoint)) - 1
    if index < 0 or index >= len(events):
        return None
    event = events[index]
    return event if event.start_s <= midpoint < event.end_s else None


def _preparation_by_assignment(instance, solution):
    """Return preparation seconds occupying the beginning of each event."""
    return event_preparation_by_assignment(instance, solution.configurations)


def _service_rows(instance, columns, configs):
    """Return exact service rows with a common row representation.

    User switching is intentionally absent here: it is sequence-dependent and
    cannot be represented as a fixed setup interval owned by one column.
    """
    rows = []
    endpoints = {
        float(point)
        for event in instance.events
        for point in (event.start_s, event.end_s)
    }
    routes = {route.route_id: route for route in instance.routes}
    for column_index, column in enumerate(columns):
        services = (*column.solution.volume_services, *column.solution.continuous_services)
        service_rows = []
        for service in services:
            if service.start_s is None or service.end_s is None:
                continue
            start, end = float(service.start_s), float(service.end_s)
            if end <= start + TOL:
                continue
            config = configs.get((service.antenna_id, service.config_id))
            if config is None:
                continue
            block = next(
                (item for item in config.service_blocks if item.block_id == service.block_id),
                None,
            )
            if block is None:
                continue
            route = routes.get(service.route_id)
            service_rows.append((column_index, "service", service, route, config, block, start, end))
            endpoints.update((start, end))
        rows.extend(service_rows)
    return rows, tuple(sorted(endpoints))


def build_exact_resource_index(instance, plans, columns, *, return_endpoints=False):
    """Return ``(column_loads, capacities, atom_count)`` for a frozen pool.

    Resource keys intentionally include the provider and atom index.  Terminal
    keys do not include a provider, so a user link to a relay and a ground
    station conflicts in the same exact atom.  Different-user switching is
    checked separately because it depends on the selected sequence.

    With ``return_endpoints=True`` a fourth element is returned: the sorted
    endpoint tuple that defines the atom grid.  The shared-aware enrichment
    scorer uses it to map an arbitrary candidate window onto the committed-load
    atoms so residual capacity can be read per atom.
    """
    configs = _config_index(instance)
    tasks = {task.task_id: task for task in instance.tasks}
    routes = {route.route_id: route for route in instance.routes}
    rows, endpoints = _service_rows(instance, columns, configs)
    events_by_id = {event.event_id: event for event in instance.events}
    frozen_plan = V4Solution(
        configurations=tuple(
            ConfigAssignment(provider, event_id, config_id)
            for provider, plan in plans.items()
            for event_id, config_id in plan.items()
        )
    )
    preparation_intervals = []
    endpoint_set = set(endpoints)
    for (provider, event_id), seconds in _preparation_by_assignment(
        instance, frozen_plan
    ).items():
        event = events_by_id.get(event_id)
        if event is None or seconds <= TOL or seconds == float("inf"):
            continue
        start = float(event.start_s)
        end = min(float(event.end_s), start + float(seconds))
        if end > start + TOL:
            preparation_intervals.append((provider, start, end))
            endpoint_set.update((start, end))
    endpoints = tuple(sorted(endpoint_set))
    if len(endpoints) < 2:
        base = ([dict(column.loads) for column in columns], {}, 0)
        return (*base, endpoints) if return_endpoints else base

    loads = [defaultdict(float) for _ in columns]
    capacities = {}
    atoms = tuple(zip(endpoints, endpoints[1:]))

    def add_capacity(key, value):
        if value <= 0:
            return
        old = capacities.get(key)
        capacities[key] = float(value) if old is None else max(float(old), float(value))

    # Sweep rows over the endpoint-refined atoms.  The previous implementation
    # rescanned every service row for every atom (O(|atoms|*|rows|)) for every
    # catalogue column.  Large scenarios therefore spent most of their budget
    # rebuilding exact loads rather than searching.  Since all row endpoints
    # are present in ``endpoints``, an active-row sweep is exact and reduces
    # the work to O(|atoms| + |rows| + active rows).
    starts_at = defaultdict(list)
    ends_at = defaultdict(list)
    for row_index, row in enumerate(rows):
        starts_at[float(row[6])].append(row_index)
        ends_at[float(row[7])].append(row_index)
    active = set()
    prep_starts = defaultdict(list)
    prep_ends = defaultdict(list)
    for provider, start, end in preparation_intervals:
        prep_starts[start].append(provider)
        prep_ends[end].append(provider)
    blocked_counts = defaultdict(int)

    for atom_index, (left, right) in enumerate(atoms):
        if right <= left + TOL:
            continue
        midpoint = (left + right) / 2.0
        event = _event_at(instance.events, midpoint)
        if event is None:
            continue
        for row_index in ends_at.get(float(left), ()):
            active.discard(row_index)
        active.update(starts_at.get(float(left), ()))
        for provider in prep_ends.get(float(left), ()):
            blocked_counts[provider] -= 1
        for provider in prep_starts.get(float(left), ()):
            blocked_counts[provider] += 1
        blocked_preparation_providers = {
            provider for provider, count in blocked_counts.items() if count > 0
        }
        for row_index in active:
            column, kind, service, route, config, block, start, end = rows[row_index]
            provider = service.antenna_id
            task = tasks.get(service.task_id)
            terminal = (task.user_id.strip() if task is not None else "") or service.task_id
            terminal_key = ("exact_terminal", terminal, atom_index)
            loads[column][terminal_key] += 1.0
            add_capacity(terminal_key, 1.0)

            if block.access_type == "SA":
                key = ("exact_sa", provider, block.block_id, atom_index)
                loads[column][key] += 1.0
                add_capacity(key, 1.0)
                continue

            if provider in blocked_preparation_providers:
                # This is an infeasible pattern-level overlap.  A zero
                # capacity row rejects it without restricting two otherwise
                # valid MA users from sharing the configured MA resources.
                conflict_key = (
                    "exact_ma_preparation_conflict", provider, atom_index
                )
                loads[column][conflict_key] += 1.0
                capacities.setdefault(conflict_key, 0.0)
                continue

            # A concrete MA frequency-code cell serves one user at a time.
            # Fractional or code-free custom grids can otherwise schedule two
            # services on one cell while every aggregate dimension remains
            # below capacity.  Keep this row even when a canonical profile's
            # frequency/code limits already imply the same exclusivity.
            block_key = (
                "exact_block",
                provider,
                block.frequency_slice,
                block.code_slot,
                atom_index,
            )
            loads[column][block_key] += 1.0
            add_capacity(block_key, 1.0)

            # A deliberately coarser model-scope ablation uses only the
            # number of simultaneous MA users.  Keep this independent key in
            # the full index so the runner can project the same catalogue onto
            # a concurrency-only resource representation without regenerating
            # candidates or changing the physical validator.
            concurrency_key = ("exact_concurrency", provider, atom_index)
            loads[column][concurrency_key] += 1.0
            add_capacity(concurrency_key, float(config.max_beams))

            route_factor = route.rate_factor if route is not None else 1.0
            resource_rows = (
                (("exact_beam", provider, atom_index), float(block.beam_load), float(config.max_beams)),
                (("exact_correlator", provider, atom_index), float(block.correlator_load), float(config.max_correlators)),
                (("exact_aggregate", provider, atom_index), float(block.rate_mbps * route_factor), float(config.aggregate_rate_mbps)),
                (("exact_frequency", provider, block.frequency_slice, atom_index), float(block.frequency_load), float(config.frequency_capacities.get(block.frequency_slice, 0.0))),
            )
            for key, coefficient, capacity in resource_rows:
                if coefficient > 0 and capacity > 0:
                    loads[column][key] += coefficient
                    add_capacity(key, capacity)
            if block.code_slot is not None:
                key = ("exact_code", provider, block.code_slot, atom_index)
                coefficient = float(block.code_load)
                capacity = float(config.code_capacities.get(block.code_slot, 0.0))
                if coefficient > 0 and capacity > 0:
                    loads[column][key] += coefficient
                    add_capacity(key, capacity)
            if block.interference_group:
                key = ("exact_interference", provider, block.interference_group, atom_index)
                coefficient = float(block.interference_load)
                capacity = float(config.interference_capacities.get(block.interference_group, 0.0))
                if coefficient > 0 and capacity > 0:
                    loads[column][key] += coefficient
                    add_capacity(key, capacity)

    merged = []
    for column, exact in zip(columns, loads):
        # Re-indexing a serialized catalogue must be idempotent: discard a
        # prior exact layer before rebuilding it on the current pool-wide atom
        # grid.  Event-integrated keys are retained as strengthening loads.
        combined = defaultdict(
            float,
            {
                key: amount
                for key, amount in column.loads.items()
                if not (key and str(key[0]).startswith("exact_"))
            },
        )
        for key, amount in exact.items():
            combined[key] += amount
        merged.append(dict(combined))
    atom_count = sum(1 for left, right in atoms if right > left + TOL)
    if return_endpoints:
        return merged, capacities, atom_count, endpoints
    return merged, capacities, atom_count


def attach_exact_resource_loads(
    instance, plans, columns, *, exact_only=False, return_endpoints=False
):
    """Return columns with shared exact loads and the matching capacities."""
    loads, capacities, atom_count, endpoints = build_exact_resource_index(
        instance, plans, columns, return_endpoints=True
    )
    if exact_only:
        loads = [
            {
                key: amount
                for key, amount in column_loads.items()
                if key and str(key[0]).startswith("exact_")
            }
            for column_loads in loads
        ]
    enriched = [
        PlanColumn(column.plan_id, column.task_id, column.solution, loads[index])
        for index, column in enumerate(columns)
    ]
    if return_endpoints:
        return enriched, capacities, atom_count, endpoints
    return enriched, capacities, atom_count


__all__ = ["attach_exact_resource_loads", "build_exact_resource_index"]
