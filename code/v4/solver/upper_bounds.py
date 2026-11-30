"""Cheap admissible upper bounds for restricted neighborhoods."""
from __future__ import annotations
from .telemetry import SearchTelemetry

def neighborhood_upper_bound(incumbent: float, candidate_weights: list[float]) -> float:
    return incumbent + sum(max(0.0, value) for value in candidate_weights)

def should_skip_exact(incumbent: float, candidate_weights: list[float], *, minimum_gain: float = 1.0, telemetry: SearchTelemetry | None = None) -> bool:
    skip = neighborhood_upper_bound(incumbent, candidate_weights) <= incumbent + minimum_gain + 1e-9
    if skip and telemetry is not None:
        telemetry.exact_bound_skips += 1
    return skip
