"""Build single-relay scheduling instances from task and visibility-window CSVs."""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

from drs_model.domain import ConfigurationTransition, MissionTask, RelayRoute, V4Instance
from drs_model.event_grid import build_event_grid
from drs_model.payload_config import canonical_configuration_library, ground_station_configuration_library


def _build_transitions(configs) -> tuple[ConfigurationTransition, ...]:
    transitions: list[ConfigurationTransition] = []
    for src in configs:
        for dst in configs:
            if src.config_id == dst.config_id:
                continue
            if src.mode == dst.mode:
                preparation_s = 10.0
            elif {src.mode, dst.mode} == {"CDM", "FDM"}:
                preparation_s = 20.0
            else:
                preparation_s = 30.0
            transitions.append(
                ConfigurationTransition(
                    from_config=src.config_id,
                    to_config=dst.config_id,
                    preparation_s=preparation_s,
                    transition_class=f"{src.mode}->{dst.mode}",
                )
            )
    return tuple(transitions)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def _read_ground_windows(path: Path | None) -> dict[tuple[str, str], list[tuple[float, float, float]]]:
    if path is None:
        return {}
    output: dict[tuple[str, str], list[tuple[float, float, float]]] = {}
    for row in _read_csv(path):
        satellite = str(row.get("Satellite", "")).strip()
        station = str(row.get("GroundStation", "")).strip()
        if not satellite or not station:
            continue
        start = float(row.get("StartSec", 0.0))
        end = float(row.get("StopSec", row.get("EndSec", 0.0)))
        factor = float(row.get("RateFactor", 1.0) or 1.0)
        if end > start and factor > 0:
            output.setdefault((satellite, station), []).append((start, end, factor))
    return output


def _is_volume(row: dict[str, str]) -> bool:
    return (
        row.get("TaskType", "").strip().lower() in {"transmission", "dm"}
        and float(row.get("DataVolume", 0) or 0) > 0
    )


def _is_continuous(row: dict[str, str]) -> bool:
    return (
        row.get("TaskType", "").strip().lower() in {"tracking", "cm"}
        and float(row.get("Duration", 0) or 0) > 0
    )


def _csv_tuple(value: object) -> tuple[str, ...]:
    return tuple(
        item.strip()
        for item in str(value or "").replace(";", ",").split(",")
        if item.strip()
    )


def _application_fields(row: dict[str, str], *, is_volume: bool) -> dict[str, object]:
    application_mode = str(row.get("ApplicationMode", "") or "").strip()
    return {
        "application_mode": application_mode or "unspecified",
        "business_type": (
            str(row.get("BusinessType", "") or "").strip()
            or ("data_transfer" if is_volume else "ttc_continuous")
        ),
        "preferred_route_ids": _csv_tuple(row.get("PreferredRouteIDs")),
        "preferred_block_ids": _csv_tuple(row.get("PreferredBlockIDs")),
        "adjustment_penalty": float(row.get("AdjustmentPenalty", 0) or 0),
        "postprocessing_s": float(row.get("PostprocessingSec", 0) or 0),
    }


def _target_counts(max_tasks: int, task_mix: str) -> tuple[int, int]:
    normalized = task_mix.upper()
    if normalized not in {"V70", "C70"}:
        raise ValueError("task_mix must be V70 or C70")
    volume_fraction = 0.7 if normalized == "V70" else 0.3
    volume_count = round(max_tasks * volume_fraction)
    return volume_count, max_tasks - volume_count


def _sample_tasks(
    rows: list[dict[str, str]],
    max_tasks: int | None,
    seed: int,
    *,
    task_mix: str | None = None,
    strict_count: bool = False,
) -> list[dict[str, str]]:
    valid = [row for row in rows if _is_volume(row) or _is_continuous(row)]
    if max_tasks is not None and max_tasks <= 0:
        raise ValueError("max_tasks must be positive")
    if task_mix is not None:
        if max_tasks is None:
            raise ValueError("max_tasks is required when task_mix is specified")
        volume = [row for row in valid if _is_volume(row)]
        continuous = [row for row in valid if _is_continuous(row)]
        n_volume, n_continuous = _target_counts(max_tasks, task_mix)
        if len(volume) < n_volume or len(continuous) < n_continuous:
            raise ValueError(
                "insufficient tasks for requested strict mix: "
                f"mix={task_mix}, requested=({n_volume} volume,{n_continuous} continuous), "
                f"available=({len(volume)} volume,{len(continuous)} continuous)"
            )
        rng = random.Random(seed)
        selected = rng.sample(volume, n_volume) + rng.sample(continuous, n_continuous)
        rng.shuffle(selected)
        return selected

    if max_tasks is None or len(valid) <= max_tasks:
        selected = list(valid)
        if strict_count and max_tasks is not None and len(selected) != max_tasks:
            raise ValueError(f"requested {max_tasks} tasks but only {len(selected)} valid tasks exist")
        return selected

    rng = random.Random(seed)
    volume = [row for row in valid if _is_volume(row)]
    continuous = [row for row in valid if _is_continuous(row)]
    target_volume = round(max_tasks * len(volume) / max(1, len(valid)))
    n_volume = min(len(volume), max(0, target_volume))
    n_continuous = min(len(continuous), max_tasks - n_volume)
    shortage = max_tasks - n_volume - n_continuous
    if shortage > 0:
        add_volume = min(shortage, len(volume) - n_volume)
        n_volume += add_volume
        shortage -= add_volume
    if shortage > 0:
        n_continuous += min(shortage, len(continuous) - n_continuous)
    selected = rng.sample(volume, n_volume) + rng.sample(continuous, n_continuous)
    rng.shuffle(selected)
    if strict_count and len(selected) != max_tasks:
        raise ValueError(f"requested {max_tasks} tasks but sampled {len(selected)}")
    return selected


def _window_endpoints(row: dict[str, str]) -> tuple[str, str, float, float] | None:
    if row.get("Link"):
        parts = str(row["Link"]).split("->", 1)
        if len(parts) != 2:
            return None
        user, resource = (part.strip() for part in parts)
    else:
        user = str(row.get("UserSat", "")).strip()
        resource = str(row.get("ResourceName", "")).strip()
    if not user or not resource:
        return None
    start = float(row.get("StartSec", 0) or 0)
    end = float(row.get("StopSec", 0) or 0)
    if end <= start:
        return None
    return user, resource, start, end


def discover_ma_resources(
    window_path: Path,
    task_path: Path | None = None,
) -> list[dict[str, object]]:
    """Return deterministic MA-resource coverage statistics."""
    parsed = [
        item
        for row in _read_csv(window_path)
        if (item := _window_endpoints(row)) is not None
    ]
    task_users: set[str] | None = None
    if task_path is not None:
        task_users = {
            str(row.get("Satellite", "")).strip()
            for row in _read_csv(task_path)
            if (_is_volume(row) or _is_continuous(row))
            and str(row.get("Satellite", "")).strip()
        }
    by_resource: dict[str, list[tuple[str, float, float]]] = {}
    for user, resource, start, end in parsed:
        upper = resource.upper()
        if "TIANLIAN_2" not in upper and "_MA" not in upper:
            continue
        by_resource.setdefault(resource, []).append((user, start, end))
    output: list[dict[str, object]] = []
    for resource, windows in by_resource.items():
        users = {user for user, _, _ in windows}
        covered = users if task_users is None else users & task_users
        output.append(
            {
                "resource_id": resource,
                "covered_task_users": len(covered),
                "unique_window_users": len(users),
                "window_count": len(windows),
                "total_window_duration_s": sum(end - start for _, start, end in windows),
            }
        )
    output.sort(
        key=lambda row: (
            -int(row["covered_task_users"]),
            -int(row["unique_window_users"]),
            -int(row["window_count"]),
            str(row["resource_id"]),
        )
    )
    return output


def _select_resource(
    windows: list[tuple[str, str, float, float]], requested: str | None
) -> str:
    resources = sorted({resource for _, resource, _, _ in windows})
    if requested:
        if requested not in resources:
            raise ValueError(f"requested resource {requested!r} not found; available={resources}")
        return requested
    ma_candidates = sorted(
        resource
        for resource in resources
        if "TIANLIAN_2" in resource.upper() or "_MA" in resource.upper()
    )
    if not ma_candidates:
        raise ValueError("no MA-capable relay resource could be inferred; pass --resource-id explicitly")
    return ma_candidates[0]


def build_instance(
    *,
    window_path: Path,
    task_path: Path,
    max_tasks: int | None = None,
    seed: int = 42,
    event_duration_min_s: float = 0.0,
    max_volume_fragments: int = 4,
    resource_id: str | None = None,
    task_mix: str | None = None,
    strict_task_count: bool = False,
    fixed_association_input: bool = False,
    task_provider_assignments: dict[str, str] | None = None,
    task_provider: str | None = None,
    joint_resource_ids: tuple[str, ...] | None = None,
    ground_station_ids: tuple[str, ...] = (),
    ground_station_window_path: Path | None = None,
    events_override=None,
) -> V4Instance:
    """Build a single-selected-relay V4 instance.

    A CSV marked ``AssociationMode=joint_relay_candidate`` is a global
    scenario input and cannot be silently reduced to one relay.  Callers that
    intentionally evaluate the old fixed-association baseline must opt in via
    ``fixed_association_input=True``.  The actual joint builder will consume
    the same global file without using ``AssignedRelay``.
    """
    if event_duration_min_s < 0:
        raise ValueError("event_duration_min_s must be nonnegative")
    if max_volume_fragments < 1:
        raise ValueError("max_volume_fragments must be at least one")
    if (task_provider_assignments is None) != (task_provider is None):
        raise ValueError(
            "task_provider_assignments and task_provider must be provided together"
        )
    task_source_rows = _read_csv(task_path)
    if (
        any(str(row.get("AssociationMode", "")) == "joint_relay_candidate" for row in task_source_rows)
        and not fixed_association_input
        and joint_resource_ids is None
    ):
        raise ValueError(
            "global joint scenario input requires the joint instance builder; "
            "set fixed_association_input=True only for the explicit fixed "
            "association baseline"
        )
    window_rows = _read_csv(window_path)
    parsed_windows = [
        parsed
        for row in window_rows
        if (parsed := _window_endpoints(row)) is not None
    ]
    available_resources = {item[1] for item in parsed_windows}
    if joint_resource_ids is not None:
        if resource_id is not None:
            raise ValueError("resource_id and joint_resource_ids are mutually exclusive")
        selected_resources = tuple(dict.fromkeys(joint_resource_ids))
        if (not selected_resources and not ground_station_ids) or any(item not in available_resources for item in selected_resources):
            raise ValueError(
                "joint_resource_ids must name available access resources; "
                f"available={sorted(available_resources)}"
            )
        selected_resource = None
    else:
        selected_resource = _select_resource(parsed_windows, resource_id)
        selected_resources = (selected_resource,)
    task_rows = _sample_tasks(
        task_source_rows,
        max_tasks,
        seed,
        task_mix=task_mix,
        strict_count=strict_task_count,
    )
    if task_provider_assignments is not None:
        task_rows = [
            row for row in task_rows
            if task_provider_assignments.get(str(row["TaskID"]).strip()) == task_provider
        ]
    tasks: list[MissionTask] = []
    for row in task_rows:
        task_id = str(row["TaskID"]).strip()
        user_id = str(row.get("Satellite", "")).strip()
        weight = float(row.get("PriorityWeight", 1) or 1)
        release = float(row.get("StartSec", 0) or 0)
        deadline = float(row.get("StopSec", 0) or 0)
        raw_minimum_rate = row.get("minBandwidth")
        minimum_rate = (
            max(0.0, float(raw_minimum_rate))
            if raw_minimum_rate not in (None, "")
            else 1.0
        )
        if _is_volume(row):
            # The formal benchmark uses one experiment-level fragment limit.
            # Older materialized CSVs carried a per-row MaxFragments field;
            # treating it as an additional cap created an undeclared B06-only
            # K=1 exception.  Keep that column as provenance only and apply the
            # same declared model parameter to every volume task.
            fragment_limit = max_volume_fragments
            task = MissionTask(
                task_id=task_id,
                kind="volume",
                weight=weight,
                release_s=release,
                deadline_s=deadline,
                required_volume_mbit=float(row.get("DataVolume", 0) or 0),
                minimum_rate_mbps=minimum_rate,
                max_fragments=fragment_limit,
                user_id=user_id,
                **_application_fields(row, is_volume=True),
            )
        else:
            raw_gap = row.get("MaxGapSec", row.get("ContinuousMaxGapSec", "0"))
            raw_handovers = row.get(
                "MaxHandovers", row.get("ContinuousMaxHandovers", "0")
            )
            max_gap_s = max(0.0, float(raw_gap or 0.0))
            max_handovers = max(0, int(float(raw_handovers or 0)))
            task = MissionTask(
                task_id=task_id,
                kind="continuous",
                weight=weight,
                release_s=release,
                deadline_s=deadline,
                required_duration_s=float(row.get("Duration", 0) or 0),
                minimum_rate_mbps=minimum_rate,
                max_gap_s=max_gap_s,
                max_handovers=max_handovers,
                max_fragments=1,
                user_id=user_id,
                **_application_fields(row, is_volume=False),
            )
        tasks.append(task)
    if (
        strict_task_count
        and max_tasks is not None
        and task_provider_assignments is None
        and len(tasks) != max_tasks
    ):
        raise ValueError(f"requested {max_tasks} tasks but built {len(tasks)}")

    windows_by_resource_user: dict[str, dict[str, list[tuple[float, float]]]] = {
        resource: {} for resource in selected_resources
    }
    for user, resource, start, end in parsed_windows:
        if resource in windows_by_resource_user:
            windows_by_resource_user[resource].setdefault(user, []).append((start, end))
    routes: list[RelayRoute] = []
    ground_windows = _read_ground_windows(ground_station_window_path)
    boundaries: set[float] = set()
    for task in tasks:
        boundaries.update((task.release_s, task.deadline_s))
        for resource in selected_resources:
            for route_index, (start, end) in enumerate(
                sorted(windows_by_resource_user[resource].get(task.user_id, []))
            ):
                clipped_start = max(task.release_s, start)
                clipped_end = min(task.deadline_s, end)
                if clipped_end <= clipped_start:
                    continue
                routes.append(
                    RelayRoute(
                        route_id=f"{task.task_id}:{resource}:R{route_index:04d}",
                        task_id=task.task_id,
                        path_kind="relay_access",
                        relay_id=resource,
                        gateway_id=None,
                        start_s=clipped_start,
                        end_s=clipped_end,
                        rate_factor=1.0,
                        window_id=f"{resource}:W{route_index:04d}",
                    )
                )
                boundaries.update((clipped_start, clipped_end))
        for station in ground_station_ids:
            for route_index, (start, end, factor) in enumerate(
                sorted(ground_windows.get((task.user_id, station), []))
            ):
                clipped_start = max(task.release_s, start)
                clipped_end = min(task.deadline_s, end)
                if clipped_end <= clipped_start:
                    continue
                routes.append(
                    RelayRoute(
                        route_id=f"{task.task_id}:{station}:GS{route_index:04d}",
                        task_id=task.task_id,
                        path_kind="ground_direct",
                        relay_id=station,
                        gateway_id=station,
                        start_s=clipped_start,
                        end_s=clipped_end,
                        rate_factor=factor,
                        window_id=f"{station}:W{route_index:04d}",
                    )
                )
                boundaries.update((clipped_start, clipped_end))
    if len(boundaries) < 2:
        raise ValueError("no valid task/access boundaries were generated")
    events = (
        tuple(events_override)
        if events_override is not None
        else build_event_grid(tuple(sorted(boundaries)))
    )
    configs = canonical_configuration_library()
    configuration_map = {resource: configs for resource in selected_resources}
    for station in ground_station_ids:
        configuration_map[station] = ground_station_configuration_library()
    return V4Instance(
        events=events,
        tasks=tuple(tasks),
        configurations=configuration_map,
        transitions=_build_transitions(configs),
        routes=tuple(routes),
        routes_required=True,
    )


def build_joint_relay_instance(
    *,
    window_path: Path,
    task_path: Path,
    relay_ids: tuple[str, ...],
    **kwargs,
) -> V4Instance:
    """Build one global relay scenario without changing the search core.

    This input adapter exposes all requested relay routes and payload
    libraries in one ``V4Instance``.  It is intentionally separate from the
    existing single-payload runners: those runners must reject multi-relay
    instances until their resource-indexed decisions and validator checks are
    enabled.  Keeping this boundary explicit prevents a partial joint model
    from being reported as a valid experiment.
    """
    if not relay_ids:
        raise ValueError("relay_ids must contain at least one relay")
    return build_instance(
        window_path=window_path,
        task_path=task_path,
        joint_resource_ids=tuple(relay_ids),
        **kwargs,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a one-payload access-aware V4 instance from CSV data"
    )
    parser.add_argument("--window-csv", default="data/access_windows_seconds.csv")
    parser.add_argument("--task-csv", default="data/satellite_tasks.csv")
    parser.add_argument("--max-tasks", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--event-duration-min", type=float, default=0.0)
    parser.add_argument("--max-volume-fragments", type=int, default=4)
    parser.add_argument("--resource-id", default=None)
    parser.add_argument("--task-mix", choices=("V70", "C70"), default=None)
    parser.add_argument("--strict-task-count", action="store_true")
    parser.add_argument("--list-ma-resources", action="store_true")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()
    window_path = Path(args.window_csv)
    task_path = Path(args.task_csv)
    if args.list_ma_resources:
        print(json.dumps(discover_ma_resources(window_path, task_path), indent=2))
        return
    instance = build_instance(
        window_path=window_path,
        task_path=task_path,
        max_tasks=args.max_tasks,
        seed=args.seed,
        event_duration_min_s=args.event_duration_min,
        max_volume_fragments=args.max_volume_fragments,
        resource_id=args.resource_id,
        task_mix=args.task_mix,
        strict_task_count=args.strict_task_count,
    )
    selected_resource = next(iter(instance.configurations))
    volume_count = sum(task.kind == "volume" for task in instance.tasks)
    continuous_count = sum(task.kind == "continuous" for task in instance.tasks)
    print(f"Resource: {selected_resource}")
    print(
        f"Instance: {len(instance.tasks)} tasks "
        f"({volume_count} volume, {continuous_count} continuous)"
    )
    print(f"Events: {len(instance.events)}; task-specific routes: {len(instance.routes)}")
    print(f"Configurations: {len(instance.configurations[selected_resource])}")
    if args.output:
        payload = {
            "resource_id": selected_resource,
            "requested_task_count": args.max_tasks,
            "actual_task_count": len(instance.tasks),
            "task_mix": args.task_mix or "natural",
            "volume_count": volume_count,
            "continuous_count": continuous_count,
            "event_count": len(instance.events),
            "route_count": len(instance.routes),
            "max_volume_fragments": args.max_volume_fragments,
            "tasks_without_routes": sorted(
                task.task_id
                for task in instance.tasks
                if not any(route.task_id == task.task_id for route in instance.routes)
            ),
        }
        Path(args.output).write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
