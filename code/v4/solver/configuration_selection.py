"""Deterministic configuration selection for fixed-state constructors."""

from __future__ import annotations

from ..domain import V4Instance


def select_fixed_config_id(instance: V4Instance) -> str:
    """Choose the strongest configuration whose dwell fits the event horizon."""

    _, library = next(iter(instance.configurations.items()))
    horizon_service_s = sum(event.duration_s for event in instance.events)
    feasible = [
        config
        for config in library
        if config.minimum_dwell_s <= horizon_service_s + 1e-9
    ]
    if not feasible:
        # This should be rejected by the independent validator, but returning the
        # minimum-dwell state gives the caller a deterministic diagnostic.
        feasible = list(library)
    selected = max(
        feasible,
        key=lambda config: (
            config.aggregate_rate_mbps
            + sum(
                block.rate_mbps
                for block in config.service_blocks
                if block.access_type.upper() == "SA"
            ),
            len(config.service_blocks),
            -config.minimum_dwell_s,
            config.config_id,
        ),
    )
    return selected.config_id
