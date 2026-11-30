"""Shared capacity semantics for composite SA+MA payload profiles."""

from __future__ import annotations

from .domain import MissionTask, PayloadConfiguration, ServiceBlock


def is_ma_block(block: ServiceBlock) -> bool:
    return block.access_type.upper() == "MA"


def is_sa_block(block: ServiceBlock) -> bool:
    return block.access_type.upper() == "SA"


def numeric_block_available_s(
    event_duration_s: float,
    preparation_s: float,
    block: ServiceBlock,
) -> float:
    """Return usable event time for a concrete service block.

    MA-state preparation reduces only MA service. Fixed SA channels remain
    available while the MA waveform is reconfigured.
    """

    if block.transition_affected:
        return max(0.0, event_duration_s - preparation_s)
    return max(0.0, event_duration_s)


def continuity_configuration_key(config_id: str, block: ServiceBlock) -> str:
    """Fixed SA channels remain the same physical resource across MA states."""

    return config_id if block.transition_affected else "FIXED-SA"


def task_block_compatible(
    task: MissionTask,
    config: PayloadConfiguration,
    block: ServiceBlock,
) -> bool:
    """Return whether a mission terminal can use one declared resource cell.

    Compatibility is a planning input. It prevents the scheduler from assigning
    a CDMA-only terminal to an FDM-only block or to an unavailable code/frequency
    entry merely because the numerical rate is high enough.
    """

    access_type = block.access_type.upper()
    allowed_access = {value.upper() for value in task.allowed_access_types}
    if access_type not in allowed_access:
        return False
    if access_type == "SA":
        return True
    allowed_modes = {value.upper() for value in task.allowed_ma_modes}
    if config.mode.upper() not in allowed_modes:
        return False
    if (
        task.allowed_frequency_slices
        and block.frequency_slice not in task.allowed_frequency_slices
    ):
        return False
    if block.code_slot is not None and (
        task.allowed_code_slots and block.code_slot not in task.allowed_code_slots
    ):
        return False
    return True


def ma_capacity_limits(
    config: PayloadConfiguration,
    block: ServiceBlock,
) -> tuple[tuple[str, str, float, float], ...]:
    """Return normalized grid loads and capacities for one MA block.

    Each tuple is ``(dimension, identifier, load, capacity)``.  The scheduling
    layers multiply load by occupied airtime and compare the result with
    ``capacity * usable_event_time``.
    """

    if not is_ma_block(block):
        return ()
    limits: list[tuple[str, str, float, float]] = []
    limits.append(
        (
            "frequency",
            block.frequency_slice,
            block.frequency_load,
            float(config.frequency_capacities[block.frequency_slice]),
        )
    )
    if block.code_slot is not None:
        limits.append(
            (
                "code",
                block.code_slot,
                block.code_load,
                float(config.code_capacities[block.code_slot]),
            )
        )
    if block.interference_group is not None:
        limits.append(
            (
                "interference",
                block.interference_group,
                block.interference_load,
                float(config.interference_capacities[block.interference_group]),
            )
        )
    return tuple(limits)


def grid_cell_key(block: ServiceBlock) -> tuple[str, str | None]:
    return block.frequency_slice, block.code_slot
