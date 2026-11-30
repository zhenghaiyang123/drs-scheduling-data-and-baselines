"""Deterministic payload libraries for representative DRS resource profiles.

The library is a mission-planning abstraction, not a reverse-engineered flight
payload. Fixed SA channels are independent steerable resources. The MA state is
represented by an explicit frequency--code grid with normalized frequency,
code-slot, correlator, beam, aggregate-rate, and interference-group capacities.

The core profile uses a representative fixed SA retargeting allowance of 240 s
between services of different users on the same physical SA antenna. NASA
sources support the use of steerable/electromechanically steered high-gain
single-access antennas and non-negligible pointing/acquisition operations, but
the exact 240-s value is a disclosed benchmark parameter rather than a claimed
Tianlian or TDRSS flight specification.

Direct-ground single-access terminals use a 120-s allowance only when two
consecutive services on the same antenna belong to different user satellites.
"""

from __future__ import annotations

from dataclasses import dataclass

from .domain import PayloadConfiguration, ServiceBlock


SA_RETARGETING_TIME_S = 240.0
MA_USER_SWITCH_TIME_S = 5.0
GROUND_SA_USER_SWITCH_TIME_S = 120.0


@dataclass(frozen=True)
class PayloadProfileSpec:
    profile_id: str
    sa_channels: int
    sa_rate_mbps: float
    description: str


PAYLOAD_PROFILE_SPECS = {
    "ma_only": PayloadProfileSpec(
        "ma_only", 0, 0.0, "one reconfigurable S-band MA resource"
    ),
    "one_sa_50_ma15": PayloadProfileSpec(
        "one_sa_50_ma15", 1, 50.0, "one fixed 50-Mbps SA plus MA"
    ),
    "two_sa_50_ma15": PayloadProfileSpec(
        "two_sa_50_ma15", 2, 50.0, "two fixed 50-Mbps SA channels plus MA"
    ),
    "two_sa_100_ma15": PayloadProfileSpec(
        "two_sa_100_ma15", 2, 100.0, "two fixed 100-Mbps SA channels plus MA"
    ),
}


def supported_payload_profiles() -> tuple[str, ...]:
    return tuple(PAYLOAD_PROFILE_SPECS)


def payload_profile_spec(profile_id: str) -> PayloadProfileSpec:
    try:
        return PAYLOAD_PROFILE_SPECS[profile_id]
    except KeyError as exc:
        raise ValueError(
            f"unknown payload profile {profile_id!r}; "
            f"expected one of {supported_payload_profiles()}"
        ) from exc


def _sa_blocks(spec: PayloadProfileSpec) -> tuple[ServiceBlock, ...]:
    return tuple(
        ServiceBlock(
            block_id=f"SA-{index + 1}",
            frequency_slice=f"SA{index + 1}",
            code_slot=None,
            rate_mbps=spec.sa_rate_mbps,
            beam_load=0,
            correlator_load=0,
            access_type="SA",
            transition_affected=False,
            frequency_load=0.0,
            code_load=0.0,
            preparation_s=SA_RETARGETING_TIME_S,
            user_switch_time_s=SA_RETARGETING_TIME_S,
        )
        for index in range(spec.sa_channels)
    )


def _cdm_blocks() -> tuple[ServiceBlock, ...]:
    return tuple(
        ServiceBlock(
            block_id=f"CDM-4-B{index}",
            frequency_slice="F0",
            code_slot=code,
            rate_mbps=3.0,
            frequency_load=0.25,
            code_load=1.0,
            interference_group="CDM-F0",
            interference_load=0.25,
            user_switch_time_s=MA_USER_SWITCH_TIME_S,
        )
        for index, code in enumerate(("C0", "C1", "C2", "C3"))
    )


def _fdm_blocks() -> tuple[ServiceBlock, ...]:
    return tuple(
        ServiceBlock(
            block_id=f"FDM-2-B{index}",
            frequency_slice=frequency,
            code_slot=None,
            rate_mbps=7.0,
            frequency_load=1.0,
            code_load=0.0,
            user_switch_time_s=MA_USER_SWITCH_TIME_S,
        )
        for index, frequency in enumerate(("F0", "F1"))
    )


def _joint_blocks() -> tuple[ServiceBlock, ...]:
    # CF-2X3 exposes six addressable frequency-code cells, but the MA15
    # planning profile permits at most three concurrent users and 15 Mbps
    # aggregate throughput.  A grid cell is a scheduling option, not an
    # independent 5-Mbps transponder that may always run concurrently.
    return tuple(
        ServiceBlock(
            block_id=f"CF-{frequency}-{code}",
            frequency_slice=frequency,
            code_slot=code,
            rate_mbps=5.0,
            frequency_load=0.5,
            code_load=1.0,
            interference_group=f"CF-{frequency}",
            interference_load=0.5,
            user_switch_time_s=MA_USER_SWITCH_TIME_S,
        )
        for frequency in ("F0", "F1")
        for code in ("C0", "C1", "C2")
    )


def canonical_configuration_library(
    payload_profile: str = "ma_only",
) -> tuple[PayloadConfiguration, ...]:
    spec = payload_profile_spec(payload_profile)
    source = "representative_publicly_anchored_v4_8_grid_parameterization"
    sa_blocks = _sa_blocks(spec)
    sa_frequencies = tuple(block.frequency_slice for block in sa_blocks)
    metadata = {
        "payload_profile": spec.profile_id,
        "sa_channels": str(spec.sa_channels),
        "sa_rate_mbps_each": str(spec.sa_rate_mbps),
        "sa_setup_model": (
            "representative fixed 240-s retargeting between different users; "
            "same-user continuation is not recharged"
        ),
        "sa_setup_time_s": str(SA_RETARGETING_TIME_S),
        "sa_user_switch_time_s": str(SA_RETARGETING_TIME_S),
        "ma_user_switch_time_s": str(MA_USER_SWITCH_TIME_S),
        "user_switch_trigger": "different_user_satellite",
        "ma_representation": "explicit frequency-code resource grid",
        "interpretation": (
            "representative planning profile; not Tianlian engineering data"
        ),
    }
    return (
        PayloadConfiguration(
            config_id="CDM-4",
            mode="CDM",
            frequency_slices=("F0", *sa_frequencies),
            code_slots=("C0", "C1", "C2", "C3"),
            service_blocks=(*_cdm_blocks(), *sa_blocks),
            max_beams=4,
            max_correlators=4,
            aggregate_rate_mbps=12.0,
            transition_class="standard",
            minimum_dwell_s=10.0,
            parameter_source=source,
            metadata=metadata,
            frequency_capacities={"F0": 1.0},
            code_capacities={code: 1.0 for code in ("C0", "C1", "C2", "C3")},
            interference_capacities={"CDM-F0": 1.0},
        ),
        PayloadConfiguration(
            config_id="FDM-2",
            mode="FDM",
            frequency_slices=("F0", "F1", *sa_frequencies),
            code_slots=(),
            service_blocks=(*_fdm_blocks(), *sa_blocks),
            max_beams=2,
            max_correlators=2,
            aggregate_rate_mbps=14.0,
            transition_class="standard",
            minimum_dwell_s=10.0,
            parameter_source=source,
            metadata=metadata,
            frequency_capacities={"F0": 1.0, "F1": 1.0},
        ),
        PayloadConfiguration(
            config_id="CF-2X3",
            mode="CODE_FREQUENCY",
            frequency_slices=("F0", "F1", *sa_frequencies),
            code_slots=("C0", "C1", "C2"),
            service_blocks=(*_joint_blocks(), *sa_blocks),
            max_beams=3,
            max_correlators=3,
            aggregate_rate_mbps=15.0,
            transition_class="reconfigurable",
            minimum_dwell_s=30.0,
            parameter_source=source,
            metadata=metadata,
            frequency_capacities={"F0": 1.0, "F1": 1.0},
            code_capacities={code: 1.0 for code in ("C0", "C1", "C2")},
            interference_capacities={"CF-F0": 1.0, "CF-F1": 1.0},
        ),
    )


def ground_station_configuration_library(
    rate_mbps: float = 50.0,
) -> tuple[PayloadConfiguration, ...]:
    """Return the representative direct-ground station service library.

    Ground stations are modeled as a single physical exclusive channel.  They
    do not inherit the relay MA grid; the rate and channel capacity are
    explicit planning inputs, not a flight specification.

    The direct-ground SA antenna is a mechanical single-access terminal.  A
    120-s switching allowance applies between consecutive different user
    satellites on this physical antenna; it is not charged to an initial
    service or between consecutive services of the same user.
    """
    if rate_mbps <= 0:
        raise ValueError("ground-station rate must be positive")
    block = ServiceBlock(
        block_id="GS-SA-1",
        frequency_slice="GS",
        code_slot=None,
        rate_mbps=float(rate_mbps),
        beam_load=0,
        correlator_load=0,
        access_type="SA",
        transition_affected=False,
        frequency_load=0.0,
        code_load=0.0,
        preparation_s=0.0,
        user_switch_time_s=GROUND_SA_USER_SWITCH_TIME_S,
    )
    return (
        PayloadConfiguration(
            config_id="GS-SA",
            mode="GROUND",
            frequency_slices=("GS",),
            code_slots=(),
            service_blocks=(block,),
            max_beams=1,
            max_correlators=1,
            aggregate_rate_mbps=float(rate_mbps),
            transition_class="ground-static",
            minimum_dwell_s=0.0,
            parameter_source="representative_ground_station_planning_profile",
            metadata={
                "provider_type": "ground_station",
                "sa_user_switch_time_s": str(GROUND_SA_USER_SWITCH_TIME_S),
                "ma_user_switch_time_s": "0.0",
                "user_switch_trigger": "different_user_satellite",
            },
        ),
    )
