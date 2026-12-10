"""Common physical and reporting adapters for external baselines.

This module provides a uniform evaluation boundary around the DRS scheduling model.
It owns input construction, one frozen configuration plan per provider,
candidate composition, strict validation, and common reporting.  It does not
construct candidate patterns and does not import any proposed-search helper.

The external baseline contract is therefore:

1. call :func:`load_scenario` once;
2. construct ``PlanColumn`` objects or complete task-pattern ``V4Solution``
   objects using the returned local instances and frozen plans;
3. call :func:`combine_selected_patterns` for the selected patterns; and
4. report the returned solution with :func:`solution_summary`.

No function in this file normalizes, repairs, enriches, reselects, or closes a
candidate after it has been produced by a baseline.
"""

from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass
import json
from pathlib import Path
import re
import time
from types import MappingProxyType
from typing import Any, Iterable, Mapping, Sequence

from instance_builder import build_instance
from drs_model.fingerprints import fingerprint as _fingerprint
from drs_model.joint_validator import validate_joint_solution
from drs_model.objective import objective_tuple as _objective_tuple
from drs_model.scenario_inputs import (
    scenario_ground_station_ids,
    scenario_ground_windows_path,
    scenario_relay_ids,
    validate_ground_station_inputs,
)
from drs_model.solution import ConfigAssignment, V4Solution
from drs_model.solver.configuration_plan import fixed_plan
from plan_signature import PlanColumn


CODE_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_ROOT = (
    CODE_ROOT
    / "result/v4_8_joint_relay_scenario_inputs_v05_tracking_window_repaired_20260805"
)
DEFAULT_PAYLOAD_PROFILE = "two_sa_50_ma15"
DEFAULT_INPUT_SEED = 42
_TASK_COUNT_RE = re.compile(r"(?:^|-)N(\d+)(?:-|$)", re.IGNORECASE)


@dataclass(frozen=True)
class FrozenProviderPlan:
    """Immutable event-to-configuration plan used by one provider."""

    provider_id: str
    assignments: tuple[tuple[str, str], ...]

    @classmethod
    def from_mapping(
        cls, provider_id: str, plan: Mapping[str, str]
    ) -> "FrozenProviderPlan":
        return cls(
            str(provider_id),
            tuple(sorted((str(event), str(config)) for event, config in plan.items())),
        )

    @property
    def mapping(self) -> Mapping[str, str]:
        return MappingProxyType(dict(self.assignments))


@dataclass(frozen=True)
class BaselineScenario:
    """Global/local instances and plans shared by all external baselines."""

    scenario: str
    input_seed: int
    task_count: int
    global_instance: Any
    local_instances: Mapping[str, Any]
    provider_plans: Mapping[str, FrozenProviderPlan]

    @property
    def providers(self) -> tuple[str, ...]:
        return tuple(self.local_instances)

    def plan_mapping(self) -> Mapping[str, Mapping[str, str]]:
        return MappingProxyType(
            {provider: plan.mapping for provider, plan in self.provider_plans.items()}
        )


def available_scenarios(
    input_root: Path = DEFAULT_INPUT_ROOT,
    *,
    input_seed: int = DEFAULT_INPUT_SEED,
) -> tuple[str, ...]:
    """List frozen scenario directories that contain the requested seed."""

    root = Path(input_root) / "scenarios"
    if not root.is_dir():
        raise FileNotFoundError(f"scenario input root does not exist: {root}")
    return tuple(
        sorted(
            item.name
            for item in root.iterdir()
            if item.is_dir()
            and (item / f"seed_{int(input_seed)}" / "tasks.csv").is_file()
        )
    )


def _infer_task_count(scenario: str) -> int:
    match = _TASK_COUNT_RE.search(str(scenario))
    if match is None:
        raise ValueError(
            f"cannot infer task count from scenario {scenario!r}; pass task_count explicitly"
        )
    return int(match.group(1))


def _as_plain_plan(value: Any) -> Mapping[str, str]:
    if isinstance(value, FrozenProviderPlan):
        return value.mapping
    if not isinstance(value, Mapping):
        raise TypeError("provider plan must be a mapping or FrozenProviderPlan")
    return value


def _validate_frozen_plan(
    provider: str,
    local_instance: Any,
    plan: Mapping[str, str],
    global_instance: Any,
) -> FrozenProviderPlan:
    event_ids = {event.event_id for event in global_instance.events}
    if set(plan) != event_ids:
        missing = sorted(event_ids.difference(plan))
        extra = sorted(set(plan).difference(event_ids))
        raise ValueError(
            f"plan for {provider!r} must cover exactly global events; "
            f"missing={missing[:4]}, extra={extra[:4]}"
        )
    config_ids = {
        config.config_id
        for library in local_instance.configurations.values()
        for config in library
    }
    unknown = sorted({str(config) for config in plan.values()} - config_ids)
    if unknown:
        raise ValueError(f"plan for {provider!r} uses unknown configurations: {unknown}")
    return FrozenProviderPlan.from_mapping(provider, plan)


def _default_frozen_plan(local_instance: Any, provider: str) -> FrozenProviderPlan:
    """Return a deterministic no-search plan when no published plan is given.

    The first declared configuration is used for every event.  This is a
    deliberately boring, fully frozen fallback: baseline code receives a
    plan, never a selector or a plan-repair routine.  Formal comparisons must
    pass the same exact plans to every method through ``provider_plans``.
    """

    libraries = tuple(local_instance.configurations.values())
    if len(libraries) != 1 or not libraries[0]:
        raise ValueError(f"provider {provider!r} has no unambiguous configuration library")
    return FrozenProviderPlan.from_mapping(
        provider, fixed_plan(local_instance, libraries[0][0].config_id)
    )


def load_scenario(
    scenario: str,
    *,
    input_root: Path = DEFAULT_INPUT_ROOT,
    input_seed: int = DEFAULT_INPUT_SEED,
    task_count: int | None = None,
    max_fragments: int = 4,
    payload_profile: str = DEFAULT_PAYLOAD_PROFILE,
    access_window_path: Path | None = None,
    provider_plans: Mapping[str, Mapping[str, str] | FrozenProviderPlan] | None = None,
) -> BaselineScenario:
    """Load one frozen scenario's global/local instances and provider plans.

    The global task file and event grid are shared by every local instance.
    Local instances expose exactly one physical provider, while the global
    instance exposes all relay routes and any manifest-enabled ground station
    routes.  If ``provider_plans`` is omitted, a deterministic fixed-state
    fallback is frozen once per provider.  Formal runs should pass a common
    explicit plan mapping shared by all compared methods.
    """

    input_root = Path(input_root)
    seed = int(input_seed)
    task_count = _infer_task_count(scenario) if task_count is None else int(task_count)
    if task_count <= 0:
        raise ValueError("task_count must be positive")
    if max_fragments < 1:
        raise ValueError("max_fragments must be at least one")
    seed_dir = input_root / "scenarios" / scenario / f"seed_{seed}"
    task_path = seed_dir / "tasks.csv"
    if not task_path.is_file():
        raise FileNotFoundError(f"frozen task input not found: {task_path}")
    access_window_path = (
        CODE_ROOT / "data/access_windows_seconds.csv"
        if access_window_path is None
        else Path(access_window_path)
    )
    if not access_window_path.is_file():
        raise FileNotFoundError(f"access-window input not found: {access_window_path}")

    relay_ids = tuple(scenario_relay_ids(input_root, scenario, seed))
    ground_ids = tuple(scenario_ground_station_ids(input_root, scenario, seed))
    ground_path = scenario_ground_windows_path(input_root, scenario, seed)
    validate_ground_station_inputs(ground_ids, ground_path)
    global_instance = build_instance(
        window_path=access_window_path,
        task_path=task_path,
        max_tasks=task_count,
        seed=seed,
        strict_task_count=True,
        max_volume_fragments=max_fragments,
        joint_resource_ids=relay_ids,
        ground_station_ids=ground_ids,
        ground_station_window_path=ground_path,
        payload_profile=payload_profile,
    )

    local_instances: dict[str, Any] = {}
    for provider in (*relay_ids, *ground_ids):
        is_ground = provider in ground_ids
        local_instances[provider] = build_instance(
            window_path=access_window_path,
            task_path=task_path,
            max_tasks=task_count,
            seed=seed,
            strict_task_count=True,
            max_volume_fragments=max_fragments,
            resource_id=None if is_ground else provider,
            joint_resource_ids=() if is_ground else None,
            ground_station_ids=(provider,) if is_ground else (),
            ground_station_window_path=ground_path if is_ground else None,
            fixed_association_input=True,
            events_override=global_instance.events,
            payload_profile=payload_profile,
        )

    if set(local_instances) != set(global_instance.configurations):
        raise RuntimeError("global and local provider portfolios disagree")
    plans: dict[str, FrozenProviderPlan] = {}
    for provider, local in local_instances.items():
        if provider_plans is not None and provider in provider_plans:
            candidate = _as_plain_plan(provider_plans[provider])
            plans[provider] = _validate_frozen_plan(
                provider, local, candidate, global_instance
            )
        elif provider_plans is not None:
            raise ValueError(f"provider_plans is missing provider {provider!r}")
        else:
            candidate = _default_frozen_plan(local, provider)
            plans[provider] = _validate_frozen_plan(
                provider, local, candidate.mapping, global_instance
            )

    return BaselineScenario(
        scenario=str(scenario),
        input_seed=seed,
        task_count=task_count,
        global_instance=global_instance,
        local_instances=MappingProxyType(dict(local_instances)),
        provider_plans=MappingProxyType(dict(plans)),
    )


def load_all_scenarios(
    *,
    input_root: Path = DEFAULT_INPUT_ROOT,
    input_seed: int = DEFAULT_INPUT_SEED,
    scenarios: Iterable[str] | None = None,
    **kwargs: Any,
) -> Mapping[str, BaselineScenario]:
    """Load the current 24-scenario release, or an explicitly chosen subset."""

    names = tuple(available_scenarios(input_root, input_seed=input_seed)) if scenarios is None else tuple(scenarios)
    if scenarios is None and len(names) != 24:
        raise ValueError(f"expected 24 frozen scenarios, found {len(names)}")
    return MappingProxyType(
        {
            name: load_scenario(
                name, input_root=input_root, input_seed=input_seed, **kwargs
            )
            for name in names
        }
    )


def _selected_solutions(
    patterns: Iterable[PlanColumn | V4Solution | Mapping[str, Any]],
    selected: Sequence[int] | Iterable[PlanColumn | V4Solution] | None,
) -> tuple[V4Solution, ...]:
    pool = tuple(patterns)
    chosen: Iterable[Any]
    if selected is None:
        chosen = pool
    else:
        selected_tuple = tuple(selected)
        if all(isinstance(item, int) for item in selected_tuple):
            chosen = tuple(pool[index] for index in selected_tuple)
        else:
            chosen = selected_tuple

    solutions = []
    for pattern in chosen:
        if isinstance(pattern, V4Solution):
            solution = pattern
        elif isinstance(pattern, PlanColumn):
            solution = pattern.solution
        elif isinstance(pattern, Mapping) and isinstance(pattern.get("solution"), V4Solution):
            solution = pattern["solution"]
        elif hasattr(pattern, "solution") and isinstance(pattern.solution, V4Solution):
            solution = pattern.solution
        else:
            raise TypeError(
                "selected patterns must be V4Solution, PlanColumn, or expose a V4Solution solution"
            )
        solutions.append(solution)
    return tuple(solutions)


def _frozen_assignments(
    instance: Any,
    provider_plans: Mapping[str, Mapping[str, str] | FrozenProviderPlan],
) -> tuple[ConfigAssignment, ...]:
    providers = set(instance.configurations)
    if set(provider_plans) != providers:
        raise ValueError(
            "provider_plans must cover exactly the global providers: "
            f"expected={sorted(providers)}, got={sorted(provider_plans)}"
        )
    assignments = []
    for provider in sorted(providers):
        plan = _as_plain_plan(provider_plans[provider])
        _validate_frozen_plan(provider, _provider_view(instance, provider), plan, instance)
        assignments.extend(
            ConfigAssignment(provider, event_id, config_id)
            for event_id, config_id in sorted(plan.items())
        )
    return tuple(assignments)


def _provider_view(instance: Any, provider: str) -> Any:
    """Expose a one-provider view only for plan validation."""

    class _View:
        configurations = {provider: instance.configurations[provider]}

    return _View()


def combine_selected_patterns(
    instance: Any,
    provider_plans: Mapping[str, Mapping[str, str] | FrozenProviderPlan],
    patterns: Iterable[PlanColumn | V4Solution | Mapping[str, Any]],
    selected: Sequence[int] | Iterable[PlanColumn | V4Solution] | None = None,
    *,
    metadata: Mapping[str, Any] | None = None,
    validate: bool = True,
) -> V4Solution:
    """Compose baseline-produced complete task patterns and strictly validate.

    ``patterns`` may be a pool of ``PlanColumn`` objects, complete
    task-pattern ``V4Solution`` objects, or small mappings containing a
    ``solution``.  ``selected`` is either a sequence of pool indices or the
    selected pattern objects themselves.  The function only concatenates
    services and installs the already-frozen provider assignments; it never
    repairs a service, materializes a segment, or changes a plan.
    """

    assignments = _frozen_assignments(instance, provider_plans)
    chosen = _selected_solutions(patterns, selected)
    completed = [task_id for solution in chosen for task_id in solution.completed_tasks]
    duplicates = sorted(
        task_id
        for task_id in set(completed)
        if completed.count(task_id) > 1
    )
    if duplicates:
        raise ValueError(f"selected patterns complete the same task more than once: {duplicates}")
    merged_metadata = {
        "adapter": "external-baseline-common",
        "provider_plan_scope": "frozen_per_provider",
        **dict(metadata or {}),
    }
    solution = V4Solution(
        configurations=assignments,
        volume_services=tuple(
            service for pattern in chosen for service in pattern.volume_services
        ),
        continuous_services=tuple(
            service for pattern in chosen for service in pattern.continuous_services
        ),
        completed_tasks=set(completed),
        metadata=merged_metadata,
    )
    if validate:
        assert_strict_feasible(instance, solution)
    return solution


def combine_selected_columns(
    instance: Any,
    provider_plans: Mapping[str, Mapping[str, str] | FrozenProviderPlan],
    columns: Sequence[PlanColumn],
    selected_indices: Sequence[int],
    **kwargs: Any,
) -> V4Solution:
    """Column-named convenience wrapper for :func:`combine_selected_patterns`."""

    return combine_selected_patterns(
        instance, provider_plans, columns, selected_indices, **kwargs
    )


def strict_errors(instance: Any, solution: V4Solution) -> tuple[str, ...]:
    """Return the shared strict physical/task validation errors."""

    return tuple(validate_joint_solution(instance, solution))


def assert_strict_feasible(instance: Any, solution: V4Solution) -> V4Solution:
    """Raise with all strict errors; return the unchanged solution on success."""

    errors = strict_errors(instance, solution)
    if errors:
        raise ValueError("strict validation failed: " + " | ".join(errors))
    return solution


def objective_tuple(instance: Any, solution: V4Solution) -> tuple[float, int, int, int, float]:
    """Return the common lexicographic objective for a completed solution."""

    configuration_switches = 0
    by_provider: dict[str, dict[str, str]] = {}
    for assignment in solution.configurations:
        by_provider.setdefault(assignment.antenna_id, {})[assignment.event_id] = assignment.config_id
    event_order = {event.event_id: index for index, event in enumerate(instance.events)}
    for plan in by_provider.values():
        ordered = sorted(plan, key=lambda event_id: event_order.get(event_id, len(event_order)))
        configuration_switches += sum(plan[left] != plan[right] for left, right in zip(ordered, ordered[1:]))

    routes = {route.route_id: route for route in instance.routes}
    by_task: dict[str, list[Any]] = {}
    for service in (*solution.volume_services, *solution.continuous_services):
        by_task.setdefault(service.task_id, []).append(service)
    handovers = 0
    for services in by_task.values():
        ordered = sorted(services, key=lambda item: (item.start_s is None, item.start_s or 0.0, item.event_id))
        providers = [
            (routes.get(service.route_id).relay_id or routes.get(service.route_id).gateway_id)
            for service in ordered
            if routes.get(service.route_id) is not None
        ]
        handovers += sum(left != right for left, right in zip(providers, providers[1:]))
    occupied = sum(float(service.duration_s) for service in (*solution.volume_services, *solution.continuous_services))
    return _objective_tuple(
        instance.tasks,
        set(solution.completed_tasks),
        configuration_switches=configuration_switches,
        handovers=handovers,
        occupied_time_s=occupied,
    )


def objective(instance: Any, solution: V4Solution) -> float:
    """Return the primary weighted-completion objective as a scalar."""

    return float(objective_tuple(instance, solution)[0])


def weighted_completion_rate(instance: Any, solution: V4Solution) -> float:
    total = sum(float(task.weight) for task in instance.tasks)
    completed = {task_id for task_id in solution.completed_tasks}
    value = sum(float(task.weight) for task in instance.tasks if task.task_id in completed)
    return value / total if total > 0 else 0.0


def task_completion_rate(instance: Any, solution: V4Solution) -> float:
    if not instance.tasks:
        return 0.0
    known = {task.task_id for task in instance.tasks}
    return len(set(solution.completed_tasks).intersection(known)) / len(instance.tasks)


def elapsed_runtime_s(started_at: float, ended_at: float | None = None) -> float:
    """Return nonnegative wall-clock runtime using ``time.perf_counter`` values."""

    return max(0.0, float(time.perf_counter() if ended_at is None else ended_at) - float(started_at))


def fingerprint_instance(instance: Any) -> str:
    return _fingerprint(_jsonable(instance))


def fingerprint_solution(solution: V4Solution) -> str:
    return _fingerprint(_jsonable(solution))


def solution_summary(
    instance: Any,
    solution: V4Solution,
    *,
    runtime_s: float | None = None,
    scenario: str | None = None,
    input_seed: int | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build one JSON-safe, common baseline result record."""

    errors = strict_errors(instance, solution)
    value = objective(instance, solution)
    record: dict[str, Any] = {
        "schema": "external-baseline-common-0.1",
        "scenario": scenario,
        "input_seed": input_seed,
        "objective": value,
        "objective_tuple": list(objective_tuple(instance, solution)),
        "weighted_completion_rate": weighted_completion_rate(instance, solution),
        "task_completion_rate": task_completion_rate(instance, solution),
        "runtime_s": None if runtime_s is None else float(runtime_s),
        "feasible": not errors,
        "strict_errors": list(errors),
        "instance_fingerprint": fingerprint_instance(instance),
        "solution_fingerprint": fingerprint_solution(solution),
        "completed_task_count": len(solution.completed_tasks),
    }
    record.update(dict(extra or {}))
    return _jsonable(record)


def serialize_summary(summary: Mapping[str, Any], *, indent: int | None = 2) -> str:
    """Serialize a summary deterministically for a result file or log."""

    return json.dumps(_jsonable(summary), ensure_ascii=False, indent=indent, sort_keys=True)


def write_summary(path: Path, summary: Mapping[str, Any], *, indent: int | None = 2) -> None:
    """Write a JSON-safe summary without changing any solution state."""

    Path(path).write_text(serialize_summary(summary, indent=indent) + "\n", encoding="utf-8")


def _jsonable(value: Any) -> Any:
    if is_dataclass(value):
        return {field.name: _jsonable(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in sorted(value.items(), key=lambda item: str(item[0]))}
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted((_jsonable(item) for item in value), key=lambda item: repr(item))
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if hasattr(value, "item"):
        return _jsonable(value.item())
    return str(value)


# Short metric names are convenient in baseline runners and make the shared
# vocabulary explicit without duplicating implementations.
wcr = weighted_completion_rate
tcr = task_completion_rate
validate_strict_solution = strict_errors
load_scenario_inputs = load_scenario
load_current_24 = load_all_scenarios


__all__ = [
    "BaselineScenario",
    "DEFAULT_INPUT_ROOT",
    "FrozenProviderPlan",
    "available_scenarios",
    "combine_selected_columns",
    "combine_selected_patterns",
    "elapsed_runtime_s",
    "fingerprint_instance",
    "fingerprint_solution",
    "load_all_scenarios",
    "load_current_24",
    "load_scenario",
    "load_scenario_inputs",
    "objective",
    "objective_tuple",
    "serialize_summary",
    "solution_summary",
    "strict_errors",
    "assert_strict_feasible",
    "task_completion_rate",
    "weighted_completion_rate",
    "write_summary",
    "wcr",
    "tcr",
    "validate_strict_solution",
]
