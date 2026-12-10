"""User-dependent antenna switching semantics for exact service intervals.

Switching is a property of two consecutive users on the same physical
antenna.  It is not a setup charged independently to every service episode.
SA resources have one lane per physical SA block.  MA resources use the
declared beam concurrency as identical lanes and retain the last user served
by each lane.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from functools import lru_cache


TOL = 1e-7


@dataclass(frozen=True)
class UserServiceEpisode:
    provider: str
    resource: str
    access_type: str
    user_id: str
    task_id: str
    start_s: float
    end_s: float
    switch_s: float
    lane_capacity: int
    lane_ids: tuple[int, ...] = ()


def user_switch_time_s(config, block) -> float:
    """Return the different-user switching time declared for this antenna."""
    if float(block.user_switch_time_s) > 0.0:
        return float(block.user_switch_time_s)
    key = (
        "sa_user_switch_time_s"
        if block.access_type == "SA"
        else "ma_user_switch_time_s"
    )
    raw = config.metadata.get(key)
    if raw not in (None, ""):
        return max(0.0, float(raw))
    # Legacy SA fixtures used ``preparation_s`` for this physical allowance.
    # MA fixtures without an explicit declaration remain zero-switch fixtures.
    if block.access_type == "SA":
        return max(0.0, float(block.preparation_s))
    return 0.0


def service_episodes(instance, services) -> tuple[UserServiceEpisode, ...]:
    """Collapse exact event pieces into physical user-service episodes."""
    tasks = {task.task_id: task for task in instance.tasks}
    configs = {
        (provider, config.config_id): config
        for provider, library in instance.configurations.items()
        for config in library
    }
    grouped = defaultdict(list)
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
        task = tasks.get(service.task_id)
        if block is None or task is None:
            continue
        user_id = task.user_id.strip() or task.task_id
        resource = block.block_id if block.access_type == "SA" else "MA"
        segment = (
            service.segment_id
            or getattr(service, "fragment_id", None)
            or service.route_id
            or service.task_id
        )
        key = (
            service.antenna_id,
            resource,
            block.access_type,
            user_id,
            service.task_id,
            segment,
        )
        grouped[key].append((start, end, config, block))

    episodes = []
    for key, rows in grouped.items():
        provider, resource, access_type, user_id, task_id, _segment = key
        lane_capacity = (
            1
            if access_type == "SA"
            else max(1, max(int(row[2].max_beams) for row in rows))
        )
        episodes.append(UserServiceEpisode(
            provider=provider,
            resource=resource,
            access_type=access_type,
            user_id=user_id,
            task_id=task_id,
            start_s=min(row[0] for row in rows),
            end_s=max(row[1] for row in rows),
            switch_s=max(user_switch_time_s(row[2], row[3]) for row in rows),
            lane_capacity=lane_capacity,
            lane_ids=(0,) if access_type == "SA" else tuple(range(lane_capacity)),
        ))
    return tuple(episodes)


def user_switch_errors_from_episodes(episodes) -> list[str]:
    """Validate user-dependent switching on SA blocks and MA beam lanes."""
    by_resource = defaultdict(list)
    for episode in episodes:
        by_resource[(episode.provider, episode.access_type, episode.resource)].append(
            episode
        )

    errors = []
    for (provider, access_type, resource), rows in by_resource.items():
        ordered = sorted(
            rows,
            key=lambda item: (item.start_s, item.end_s, item.user_id, item.task_id),
        )
        if access_type == "SA":
            for left, right in zip(ordered, ordered[1:]):
                if right.start_s < left.end_s - TOL:
                    # The ordinary exact-resource sweep reports the overlap.
                    continue
                required = max(left.switch_s, right.switch_s)
                gap = right.start_s - left.end_s
                if left.user_id != right.user_id and gap < required - TOL:
                    errors.append(
                        "user switching gap violated "
                        f"{provider}/{resource}: {left.user_id}->{right.user_id}, "
                        f"gap={gap:.6f}s, required={required:.6f}s"
                    )
            continue

        # MA lane identities are provider-local.  Each episode exposes only
        # the lanes declared by its active configuration; a configuration
        # with fewer lanes cannot borrow lanes from a different state.
        lane_capacity = max((row.lane_capacity for row in ordered), default=1)
        if not _ma_lane_embedding_feasible(ordered, lane_capacity):
            episode = ordered[0] if ordered else None
            if episode is not None:
                errors.append(
                    "MA user switching lanes exhausted "
                    f"{provider}: user={episode.user_id}, start={episode.start_s:.6f}s, "
                    f"lanes={lane_capacity}"
                )
    return errors


def _ma_lane_embedding_feasible(
    episodes: tuple[UserServiceEpisode, ...] | list[UserServiceEpisode],
    lane_capacity: int,
) -> bool:
    """Return whether *episodes* admit a physically valid MA lane embedding.

    Episodes are processed in start-time order.  A state contains the last
    episode on every provider-local lane as ``(end, user, switch)`` or ``None``.
    Each episode can be assigned only to its configuration-specific lane IDs.
    This preserves the distinction between, for example, a two-lane FDM state
    and a four-lane CDM state even when both occur on one provider timeline.

    The interval-overlap sweep is a sound lower-bound prune: if more than
    ``lane_capacity`` episodes are simultaneously active, no lane embedding
    can exist regardless of switching semantics.  Within the DFS, equivalent
    successor states are deduplicated and same-user continuations are tried
    first as a performance heuristic only; neither optimization changes the
    accepted set.
    """
    if not episodes:
        return True
    capacity = max(1, int(lane_capacity))
    ordered = tuple(sorted(
        episodes,
        key=lambda item: (item.start_s, item.end_s, item.user_id, item.task_id),
    ))

    # Necessary interval-capacity condition.  End points are reusable, so an
    # end event is processed before a start event at the same instant.
    boundary_events = sorted(
        (
            (episode.start_s, 1)
            for episode in ordered
        ),
        key=lambda item: (item[0], item[1]),
    )
    boundary_events.extend(
        (episode.end_s, -1)
        for episode in ordered
    )
    active = 0
    for _time_s, delta in sorted(boundary_events, key=lambda item: (item[0], item[1])):
        active += delta
        if active > capacity:
            return False

    LaneState = tuple[tuple[float, str, float] | None, ...]

    def compatible(lane, episode: UserServiceEpisode) -> bool:
        previous_end, previous_user, previous_switch = lane
        if previous_end > episode.start_s + TOL:
            return False
        if previous_user == episode.user_id:
            return True
        required = max(previous_switch, episode.switch_s)
        return episode.start_s - previous_end >= required - TOL

    @lru_cache(maxsize=None)
    def search(index: int, state: LaneState) -> bool:
        if index >= len(ordered):
            return True
        episode = ordered[index]
        replacement = (episode.end_s, episode.user_id, episode.switch_s)
        allowed_lanes = tuple(
            sorted(set(episode.lane_ids))
        ) or tuple(range(capacity))
        successors: list[tuple[bool, LaneState]] = []
        seen: set[LaneState] = set()

        for lane_index in allowed_lanes:
            if lane_index < 0 or lane_index >= capacity:
                continue
            lane = state[lane_index]
            if lane is not None and not compatible(lane, episode):
                continue
            next_lanes = list(state)
            next_lanes[lane_index] = replacement
            next_state = tuple(next_lanes)
            if next_state not in seen:
                seen.add(next_state)
                successors.append((lane is not None and lane[1] == episode.user_id, next_state))

        # Prefer same-user continuations, then deterministic state order.
        successors.sort(key=lambda item: (not item[0], repr(item[1])))
        return any(search(index + 1, next_state) for _same_user, next_state in successors)

    return search(0, (None,) * capacity)


def user_switch_errors(instance, solution) -> list[str]:
    services = (*solution.volume_services, *solution.continuous_services)
    return user_switch_errors_from_episodes(service_episodes(instance, services))


def selection_user_switch_oracle(instance, columns):
    """Return a cached feasibility predicate for two-stage column selection."""
    episodes_by_column = tuple(
        service_episodes(
            instance,
            (*column.solution.volume_services, *column.solution.continuous_services),
        )
        for column in columns
    )

    @lru_cache(maxsize=8192)
    def cached(selected: tuple[int, ...]) -> bool:
        episodes = (
            episode
            for column_id in selected
            for episode in episodes_by_column[column_id]
        )
        return not user_switch_errors_from_episodes(episodes)

    def feasible(selected) -> bool:
        return cached(tuple(sorted(map(int, selected))))

    return feasible


def sa_column_switch_conflict_graph(instance, columns):
    """Return exact pairwise SA switching conflicts between catalogue columns.

    Additive endpoint capacities detect overlap but deliberately do not encode
    the different-user setup gap between nonoverlapping episodes.  Catalogue
    neighborhoods need these pairs to identify blockers that a capacity-only
    conflict core cannot see.  The graph is exact for SA lanes; higher-order MA
    lane feasibility remains the responsibility of the global oracle.
    """
    episodes_by_column = tuple(
        service_episodes(
            instance,
            (*column.solution.volume_services, *column.solution.continuous_services),
        )
        for column in columns
    )
    by_resource = defaultdict(list)
    for column_id, episodes in enumerate(episodes_by_column):
        for episode in episodes:
            if episode.access_type == "SA":
                by_resource[(episode.provider, episode.resource)].append(
                    (column_id, episode)
                )
    neighbors = [set() for _column in columns]
    for rows in by_resource.values():
        for position, (left_id, left) in enumerate(rows):
            for right_id, right in rows[position + 1:]:
                if left_id == right_id:
                    continue
                overlap = (
                    left.start_s < right.end_s - TOL
                    and right.start_s < left.end_s - TOL
                )
                insufficient_gap = False
                if left.user_id != right.user_id and not overlap:
                    required = max(left.switch_s, right.switch_s)
                    if left.end_s <= right.start_s + TOL:
                        insufficient_gap = (
                            right.start_s - left.end_s < required - TOL
                        )
                    elif right.end_s <= left.start_s + TOL:
                        insufficient_gap = (
                            left.start_s - right.end_s < required - TOL
                        )
                if overlap or insufficient_gap:
                    neighbors[left_id].add(right_id)
                    neighbors[right_id].add(left_id)
    return tuple(frozenset(items) for items in neighbors)


__all__ = [
    "UserServiceEpisode",
    "selection_user_switch_oracle",
    "sa_column_switch_conflict_graph",
    "service_episodes",
    "user_switch_errors",
    "user_switch_errors_from_episodes",
    "user_switch_time_s",
]
