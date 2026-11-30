"""Build composite SA and explicit-MA-grid instances from task/window data.

Rate semantics remain task-class specific, but both classes may declare a
minimum feasible service rate. Data-volume tasks additionally require their full
volume through the rate--time relation. Continuous/Fixed-Duration tasks require
the declared service duration at or above their task-level minimum rate. In the
benchmark, ``minBandwidth`` is a disclosed synthetic QoS input rather than a
measured Tianlian request; an explicit ``ContinuousMinRateMbps`` field overrides
it when supplied.
"""

from __future__ import annotations

import csv
import os
from dataclasses import replace
from pathlib import Path

from build_v4_instance_from_data import (
    _build_transitions,
    build_instance as build_legacy_instance,
)
from v4.payload_config import canonical_configuration_library, ground_station_configuration_library


def _tuple_field(row: dict[str, str], name: str, default: tuple[str, ...]):
    value = str(row.get(name, "") or "").strip()
    if not value:
        return default
    return tuple(item.strip() for item in value.split(",") if item.strip())


def _task_metadata(task_path: Path) -> dict[str, dict[str, str]]:
    with task_path.open(newline="", encoding="utf-8-sig") as handle:
        return {
            str(row.get("TaskID", "")).strip(): row
            for row in csv.DictReader(handle)
            if str(row.get("TaskID", "")).strip()
        }


def _continuous_rate(row: dict[str, str], fallback: float) -> float:
    explicit = str(row.get("ContinuousMinRateMbps", "") or "").strip()
    if explicit:
        return max(0.0, float(explicit))
    raw = str(row.get("minBandwidth", "") or "").strip()
    return max(0.0, float(raw)) if raw else max(0.0, fallback)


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
    payload_profile: str = "ma_only",
    fixed_association_input: bool = False,
    task_provider_assignments: dict[str, str] | None = None,
    task_provider: str | None = None,
    joint_resource_ids: tuple[str, ...] | None = None,
    ground_station_ids: tuple[str, ...] = (),
    ground_station_window_path: Path | None = None,
    events_override=None,
):
    base = build_legacy_instance(
        window_path=window_path,
        task_path=task_path,
        max_tasks=max_tasks,
        seed=seed,
        event_duration_min_s=event_duration_min_s,
        max_volume_fragments=max_volume_fragments,
        resource_id=resource_id,
        task_mix=task_mix,
        strict_task_count=strict_task_count,
        fixed_association_input=fixed_association_input,
        task_provider_assignments=task_provider_assignments,
        task_provider=task_provider,
        joint_resource_ids=joint_resource_ids,
        ground_station_ids=ground_station_ids,
        ground_station_window_path=ground_station_window_path,
        events_override=events_override,
    )
    metadata = _task_metadata(task_path)
    tasks = []
    for task in base.tasks:
        row = metadata.get(task.task_id, {})
        if task.kind == "continuous":
            minimum_rate = _continuous_rate(row, task.minimum_rate_mbps)
            default_modes = ("CDM", "FDM", "CODE_FREQUENCY")
            waveform = str(
                row.get("ContinuousServiceClass", "tracking_service")
                or "tracking_service"
            )
        else:
            minimum_rate = task.minimum_rate_mbps
            default_modes = ("CDM", "FDM", "CODE_FREQUENCY")
            waveform = str(row.get("WaveformProfile", "generic") or "generic")
        tasks.append(
            replace(
                task,
                minimum_rate_mbps=minimum_rate,
                allowed_access_types=_tuple_field(
                    row, "AllowedAccessTypes", ("SA", "MA")
                ),
                allowed_ma_modes=_tuple_field(
                    row,
                    "ContinuousAllowedMAModes"
                    if task.kind == "continuous"
                    else "AllowedMAModes",
                    default_modes,
                ),
                allowed_frequency_slices=_tuple_field(
                    row, "AllowedFrequencySlices", ()
                ),
                allowed_code_slots=_tuple_field(row, "AllowedCodeSlots", ()),
                waveform_profile=waveform,
            )
        )
    configs = canonical_configuration_library(payload_profile)
    if joint_resource_ids is not None:
        configuration_map = {
            resource_id: (ground_station_configuration_library(
                              rate_mbps=float(os.environ.get("TDRS_GS_SA_RATE_MBPS", "50.0")))
                          if resource_id in set(ground_station_ids) else configs)
            for resource_id in base.configurations
        }
    else:
        antenna_id = next(iter(base.configurations))
        configuration_map = {antenna_id: configs}
    return replace(
        base,
        tasks=tuple(tasks),
        configurations=configuration_map,
        transitions=_build_transitions(configs),
    )
