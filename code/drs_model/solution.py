"""Solver-independent schedule and service-segment records."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Tuple


@dataclass(frozen=True)
class ConfigAssignment:
    antenna_id: str
    event_id: str
    config_id: str


@dataclass(frozen=True)
class VolumeService:
    task_id: str
    antenna_id: str
    event_id: str
    config_id: str
    block_id: str
    duration_s: float
    volume_mbit: float
    route_id: str | None = None
    fragment_id: str | None = None
    # Exact execution interval of this window segment.  Legacy event-only
    # records leave these fields unset and are rejected by the strict joint
    # semantic validator rather than being treated as physically continuous.
    start_s: float | None = None
    end_s: float | None = None
    window_id: str | None = None
    segment_id: str | None = None


@dataclass(frozen=True)
class ContinuousService:
    task_id: str
    antenna_id: str
    event_id: str
    config_id: str
    block_id: str
    duration_s: float
    route_id: str | None = None
    chain_index: int = 0
    start_s: float | None = None
    end_s: float | None = None
    window_id: str | None = None
    segment_id: str | None = None


@dataclass
class V4Solution:
    configurations: Tuple[ConfigAssignment, ...] = ()
    volume_services: Tuple[VolumeService, ...] = ()
    continuous_services: Tuple[ContinuousService, ...] = ()
    completed_tasks: set[str] = field(default_factory=set)
    metadata: dict[str, object] = field(default_factory=dict)
