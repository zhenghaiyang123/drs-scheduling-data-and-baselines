"""Immutable domain objects for the configurable relay scheduling model."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Tuple


@dataclass(frozen=True)
class EventInterval:
    event_id: str
    start_s: float
    end_s: float
    link_state: str = "available"

    def __post_init__(self) -> None:
        if self.end_s <= self.start_s:
            raise ValueError("event interval must have positive duration")

    @property
    def duration_s(self) -> float:
        return self.end_s - self.start_s


@dataclass(frozen=True)
class ServiceBlock:
    """One allocable SA channel or one MA frequency--code grid cell.

    ``frequency_load`` and ``code_load`` are normalized airtime loads.
    ``interference_load`` is a planning-level surrogate for same-group mutual
    interference; it is not a continuous SINR or power variable.
    """

    block_id: str
    frequency_slice: str
    code_slot: str | None
    rate_mbps: float
    beam_load: int = 1
    correlator_load: int = 1
    access_type: str = "MA"
    transition_affected: bool = True
    frequency_load: float = 1.0
    code_load: float = 0.0
    interference_group: str | None = None
    interference_load: float = 0.0
    preparation_s: float = 0.0
    # Sequence-dependent retargeting between consecutive different users on
    # the same physical antenna.  This is distinct from configuration setup.
    user_switch_time_s: float = 0.0

    def __post_init__(self) -> None:
        if self.rate_mbps <= 0:
            raise ValueError("service block rate must be positive")
        normalized = self.access_type.upper()
        object.__setattr__(self, "access_type", normalized)
        if normalized not in {"MA", "SA"}:
            raise ValueError("access_type must be MA or SA")
        # Legacy coded MA blocks did not expose an explicit code load.  Their
        # former one-block-per-code semantics correspond to unit code occupancy.
        if normalized == "MA" and self.code_slot is not None and self.code_load == 0:
            object.__setattr__(self, "code_load", 1.0)
        # Legacy fixed-SA records did not have grid fields.  Normalize them to
        # zero grid consumption rather than treating them as MA frequencies.
        if normalized == "SA":
            object.__setattr__(self, "frequency_load", 0.0)
            object.__setattr__(self, "code_load", 0.0)
            object.__setattr__(self, "interference_load", 0.0)
        if self.beam_load < 0 or self.correlator_load < 0:
            raise ValueError("service block loads must be nonnegative")
        if self.frequency_load < 0 or self.code_load < 0:
            raise ValueError("frequency/code loads must be nonnegative")
        if self.interference_load < 0:
            raise ValueError("interference load must be nonnegative")
        if self.user_switch_time_s < 0:
            raise ValueError("user switching time must be nonnegative")
        if self.interference_load > 0 and not self.interference_group:
            raise ValueError("positive interference load requires a group")
        if normalized == "MA":
            if self.beam_load < 1 or self.correlator_load < 1:
                raise ValueError(
                    "MA service blocks require positive beam/correlator loads"
                )
            if self.frequency_load <= 0:
                raise ValueError("MA service blocks require positive frequency load")
            if self.code_slot is None and self.code_load > 0:
                raise ValueError("a code-free MA block cannot consume a code slot")
            if self.code_slot is not None and self.code_load <= 0:
                raise ValueError("a coded MA block requires positive code load")
        else:
            if self.beam_load or self.correlator_load:
                raise ValueError(
                    "fixed SA blocks do not consume MA beam/correlator units"
                )
            if self.frequency_load or self.code_load or self.interference_load:
                raise ValueError("fixed SA blocks cannot consume the MA grid")


@dataclass(frozen=True)
class PayloadConfiguration:
    config_id: str
    mode: str
    frequency_slices: Tuple[str, ...]
    code_slots: Tuple[str, ...]
    service_blocks: Tuple[ServiceBlock, ...]
    max_beams: int
    max_correlators: int
    aggregate_rate_mbps: float
    transition_class: str
    minimum_dwell_s: float
    parameter_source: str
    metadata: Mapping[str, str] = field(default_factory=dict)
    frequency_capacities: Mapping[str, float] = field(default_factory=dict)
    code_capacities: Mapping[str, float] = field(default_factory=dict)
    interference_capacities: Mapping[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.service_blocks:
            raise ValueError("payload configuration requires at least one service block")
        if self.max_beams < 1 or self.max_correlators < 1:
            raise ValueError("payload configuration capacities must be positive")
        if self.aggregate_rate_mbps <= 0:
            raise ValueError("MA aggregate-rate capacity must be positive")
        if self.minimum_dwell_s < 0:
            raise ValueError("minimum dwell time must be nonnegative")
        ma_blocks = [block for block in self.service_blocks if block.access_type == "MA"]
        # Compatibility bridge for hand-built legacy tests and auxiliary tools:
        # one unit is available per declared frequency/code unless an explicit
        # explicit resource capacity map is supplied.
        if not self.frequency_capacities:
            object.__setattr__(
                self,
                "frequency_capacities",
                {
                    frequency: 1.0
                    for frequency in self.frequency_slices
                    if any(block.frequency_slice == frequency for block in ma_blocks)
                },
            )
        if not self.code_capacities:
            object.__setattr__(
                self,
                "code_capacities",
                {
                    code: 1.0
                    for code in self.code_slots
                    if any(block.code_slot == code for block in ma_blocks)
                },
            )
        if not self.interference_capacities:
            groups = {
                block.interference_group
                for block in ma_blocks
                if block.interference_group is not None
            }
            object.__setattr__(
                self,
                "interference_capacities",
                {group: 1.0 for group in groups},
            )
        for label, capacities in (
            ("frequency", self.frequency_capacities),
            ("code", self.code_capacities),
            ("interference", self.interference_capacities),
        ):
            if any(float(value) <= 0 for value in capacities.values()):
                raise ValueError(f"{label} capacities must be positive")


@dataclass(frozen=True)
class ConfigurationTransition:
    from_config: str
    to_config: str
    preparation_s: float
    transition_class: str

    def __post_init__(self) -> None:
        if self.preparation_s < 0:
            raise ValueError("configuration preparation time must be nonnegative")


@dataclass(frozen=True)
class MissionTask:
    task_id: str
    kind: str
    weight: float
    release_s: float
    deadline_s: float
    required_duration_s: float = 0.0
    required_volume_mbit: float = 0.0
    minimum_rate_mbps: float = 0.0
    max_gap_s: float = 0.0
    max_handovers: int = 0
    max_fragments: int = 4
    user_id: str = ""
    allowed_access_types: Tuple[str, ...] = ("SA", "MA")
    allowed_ma_modes: Tuple[str, ...] = ("CDM", "FDM", "CODE_FREQUENCY")
    allowed_frequency_slices: Tuple[str, ...] = ()
    allowed_code_slots: Tuple[str, ...] = ()
    waveform_profile: str = "generic"
    application_mode: str = "unspecified"
    business_type: str = "generic"
    preferred_route_ids: Tuple[str, ...] = ()
    preferred_block_ids: Tuple[str, ...] = ()
    adjustment_penalty: float = 0.0
    postprocessing_s: float = 0.0

    def __post_init__(self) -> None:
        if self.kind not in {"volume", "continuous"}:
            raise ValueError(f"unsupported task kind: {self.kind}")
        if self.deadline_s <= self.release_s:
            raise ValueError("task deadline must be later than release time")
        if self.weight < 0 or self.minimum_rate_mbps < 0:
            raise ValueError("task weight and minimum rate must be nonnegative")
        if self.max_gap_s < 0 or self.max_handovers < 0:
            raise ValueError("gap and handover limits must be nonnegative")
        if self.max_fragments < 1:
            raise ValueError("max_fragments must be at least one")
        if self.kind == "volume" and self.required_volume_mbit <= 0:
            raise ValueError("volume task requires positive data volume")
        if self.kind == "continuous" and self.required_duration_s <= 0:
            raise ValueError("continuous task requires positive duration")
        access = {value.upper() for value in self.allowed_access_types}
        if not access or access - {"SA", "MA"}:
            raise ValueError("allowed_access_types must be a nonempty SA/MA subset")
        modes = {value.upper() for value in self.allowed_ma_modes}
        if "MA" in access and (
            not modes or modes - {"CDM", "FDM", "CODE_FREQUENCY"}
        ):
            raise ValueError("allowed_ma_modes contains an unsupported MA mode")
        if any(not value for value in self.allowed_frequency_slices):
            raise ValueError("allowed frequency identifiers cannot be empty")
        if any(not value for value in self.allowed_code_slots):
            raise ValueError("allowed code identifiers cannot be empty")
        if self.application_mode not in {
            "unspecified",
            "fixed_slot",
            "alternative_windows",
            "sliding_window",
            "flexible_time",
        }:
            raise ValueError("unsupported task application mode")
        if not self.business_type:
            raise ValueError("business_type cannot be empty")
        if any(not value for value in self.preferred_route_ids):
            raise ValueError("preferred route identifiers cannot be empty")
        if any(not value for value in self.preferred_block_ids):
            raise ValueError("preferred block identifiers cannot be empty")
        if self.adjustment_penalty < 0 or self.postprocessing_s < 0:
            raise ValueError(
                "adjustment penalty and postprocessing time must be nonnegative"
            )


@dataclass(frozen=True)
class AccessOpportunity:
    task_id: str
    relay_id: str
    antenna_id: str
    start_s: float
    end_s: float


@dataclass(frozen=True)
class RelayRoute:
    route_id: str
    task_id: str
    path_kind: str
    relay_id: str | None
    gateway_id: str | None
    start_s: float
    end_s: float
    rate_factor: float = 1.0
    # Stable identifier of the original visibility window.  Event splitting
    # must not turn one original window into several admissible task segments.
    # It is optional for legacy hand-built tests and old serialized routes.
    window_id: str | None = None

    def __post_init__(self) -> None:
        if self.end_s <= self.start_s:
            raise ValueError("route interval must have positive duration")
        if self.rate_factor <= 0:
            raise ValueError("route rate factor must be positive")


@dataclass(frozen=True)
class V4Instance:
    events: Tuple[EventInterval, ...]
    tasks: Tuple[MissionTask, ...]
    configurations: Mapping[str, Tuple[PayloadConfiguration, ...]]
    transitions: Tuple[ConfigurationTransition, ...] = ()
    routes: Tuple[RelayRoute, ...] = ()
    routes_required: bool = False
