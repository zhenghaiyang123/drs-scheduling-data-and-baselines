"""Auditable counters for V4 search runs."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass
class SearchTelemetry:
    # Compatibility input used by constructors; as_dict exposes it under the
    # unambiguous candidate-budget name so a runner's total Stage-I budget is
    # never overwritten when telemetry fields are merged into a result row.
    stage1_budget_s: float = 0.0
    stage1_candidate_budget_s: float = 0.0
    stage1_total_time_s: float = 0.0
    stage1_budget_exhausted: bool = False
    stage1_profile_time_s: float = 0.0
    stage1_candidate_count: int = 0
    stage1_candidates_completed: int = 0
    stage1_candidates_truncated: int = 0
    stage1_selected_strategy: str | None = None
    stage1_selected_candidate: str | None = None
    stage1_selected_config_id: str | None = None
    stage1_portfolio_kind: str | None = None
    stage1_selected_plan_switches: int = 0
    stage1_selected_objective: float = 0.0
    stage1_completed_tasks: int = 0
    stage1_exchange_attempts: int = 0
    stage1_positive_relief_bundles: int = 0
    stage1_exchanges_accepted: int = 0
    stage2_preprocessing_time_s: float = 0.0
    repair_candidate_tasks_total: int = 0
    repair_candidate_tasks_max: int = 0
    certificate_attempts: int = 0
    certificate_positive_relief: int = 0
    certificate_removed_tasks: int = 0
    certificate_target_recovered: int = 0
    iterations: int = 0
    accepted_moves: int = 0
    improving_moves: int = 0
    best_improvements: int = 0
    neighborhood_level: int = 0
    neighborhood_expansions: int = 0
    neighborhood_resets: int = 0
    neighborhood_restarts: int = 0
    certificate_destroy_selected: int = 0
    configuration_destroy_selected: int = 0
    transition_destroy_selected: int = 0
    code_frequency_destroy_selected: int = 0
    fragment_destroy_selected: int = 0
    low_efficiency_destroy_selected: int = 0
    random_destroy_selected: int = 0
    knowledge_repair_selected: int = 0
    target_first_repair_selected: int = 0
    stochastic_repair_selected: int = 0
    greedy_repair_selected: int = 0
    exact_attempts: int = 0
    exact_stagnation_skips: int = 0
    exact_budget_skips: int = 0
    exact_size_skips: int = 0
    exact_bound_skips: int = 0
    exact_started: int = 0
    exact_feasible: int = 0
    exact_improving: int = 0
    exact_time_total: float = 0.0
    time_to_best: float | None = None
    early_stop_reason: str | None = None

    def as_dict(self) -> dict[str, object]:
        payload = asdict(self)
        compatibility_budget = float(payload.pop("stage1_budget_s", 0.0))
        if not payload["stage1_candidate_budget_s"]:
            payload["stage1_candidate_budget_s"] = compatibility_budget
        return payload
