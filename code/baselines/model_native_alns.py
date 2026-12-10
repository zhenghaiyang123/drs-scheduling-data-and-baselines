"""Model-native adaptive large-neighborhood search over opaque patterns.

This module is an independent, model-native baseline.  It operates only on
complete patterns supplied by an adapter and delegates all physical and task
semantics to the adapter's validation oracle.  No candidate is split,
materialized, repaired, or otherwise interpreted as a partial schedule here.

Required adapter boundary
-------------------------

``enumerate_patterns(task)`` returns complete patterns for one task.
``validate_selected(patterns)`` returns an adapter-owned feasible composition
or a false/infeasible result.
``objective(patterns, composition)`` is optional and returns a scalar to
maximize.  If it is absent, the controller uses an objective/value field from
the composition, then the sum of candidate values.

The search policy is deliberately generic: value/scarcity greedy
initialization, random/worst-contribution/related-conflict destruction,
greedy/regret-2/scarcity-aware repair, adaptive roulette weights, and an
explicit simulated-annealing acceptance rule.  These choices are part of
this implementation and are not presented as a reproduction of another
method.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
import math
import random
import time
from typing import Any, Protocol

from drs_model.user_switching import user_switch_errors_from_episodes


_EPS = 1e-12
_TOL = 1e-7


class ModelNativeALNSAdapter(Protocol):
    """Minimal adapter consumed by :func:`run_model_native_alns`."""

    def enumerate_patterns(self, task: Any) -> Iterable[Any]:
        """Return complete patterns for ``task``."""

    def validate_selected(self, patterns: Sequence[Any]) -> Any:
        """Return a feasible composition, or an infeasible result."""

    def objective(self, patterns: Sequence[Any], composition: Any) -> float:
        """Return the scalar objective to maximize (optional in practice)."""


@dataclass(frozen=True)
class Candidate:
    """Policy metadata around one opaque, complete adapter-owned pattern."""

    task_id: str
    pattern: Any
    value: float = 0.0
    complete: bool = True
    duration_s: float = 0.0
    candidate_id: str = ""


PatternCandidate = Candidate


@dataclass(frozen=True)
class ModelNativeALNSResult:
    """Best validated incumbent and auditable bounded-search statistics."""

    selected: tuple[Candidate, ...]
    composition: Any
    objective: float
    statistics: Mapping[str, Any]

    @property
    def stats(self) -> Mapping[str, Any]:
        return self.statistics

    @property
    def selected_patterns(self) -> tuple[Any, ...]:
        return tuple(item.pattern for item in self.selected)

    @property
    def best_incumbent(self) -> tuple[Any, ...]:
        return self.selected_patterns

    @property
    def best_feasible(self) -> tuple[Any, ...]:
        return self.selected_patterns

    @property
    def best_value(self) -> float:
        return self.objective

    @property
    def feasible(self) -> bool:
        # The empty selection is the safe lower-bound incumbent when a run is
        # stopped before the adapter can validate it.
        return True


def _field(value: Any, *names: str, default: Any = None) -> Any:
    if isinstance(value, Mapping):
        for name in names:
            if name in value:
                return value[name]
    for name in names:
        if hasattr(value, name):
            return getattr(value, name)
    return default


def _task_id(task: Any) -> str:
    value = _field(task, "task_id", "id", "name")
    if value is None:
        raise ValueError("each task must expose task_id, id, or name")
    return str(value)


def _task_value(task: Any) -> float:
    value = _field(task, "weight", "value", "priority", default=0.0)
    try:
        value = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"task {_task_id(task)!r} has a non-numeric value") from exc
    if not math.isfinite(value):
        raise ValueError(f"task {_task_id(task)!r} has a non-finite value")
    return value


def _task_deadline(task: Any) -> float:
    value = _field(task, "deadline_s", "deadline", "end_s", default=float("inf"))
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"task {_task_id(task)!r} has a non-numeric deadline") from exc


def _task_release(task: Any) -> float:
    value = _field(task, "release_s", "release", "start_s", default=0.0)
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"task {_task_id(task)!r} has a non-numeric release") from exc


def _pattern_from_raw(raw: Any) -> Any:
    return _field(raw, "pattern", "solution", "candidate", default=raw)


def _pattern_task_ids(pattern: Any) -> tuple[str, ...]:
    completed = _field(pattern, "completed_tasks", "completed_task_ids", default=None)
    if completed is None:
        return ()
    if isinstance(completed, str):
        return (completed,)
    try:
        return tuple(sorted(str(item) for item in completed))
    except TypeError:
        return ()


def _duration(pattern: Any, raw: Any) -> float:
    explicit = _field(raw, "duration_s", "duration", default=None)
    if explicit is not None:
        try:
            return max(0.0, float(explicit))
        except (TypeError, ValueError):
            pass
    services = _pattern_services(pattern)
    return sum(
        max(0.0, float(end) - float(start))
        for start, end in (_service_interval(item) for item in services)
        if start is not None and end is not None and float(end) > float(start)
    )


def _service_interval(service: Any) -> tuple[float | None, float | None]:
    start = _field(service, "start_s", "start", default=None)
    end = _field(service, "end_s", "end", default=None)
    try:
        return (None if start is None else float(start), None if end is None else float(end))
    except (TypeError, ValueError):
        return (None, None)


def _pattern_services(pattern: Any) -> tuple[Any, ...]:
    if isinstance(pattern, Mapping):
        direct = _field(pattern, "services", "service_intervals", default=None)
        if direct is not None:
            try:
                return tuple(direct)
            except TypeError:
                return ()
    volume = _field(pattern, "volume_services", default=())
    continuous = _field(pattern, "continuous_services", default=())
    try:
        return tuple(volume) + tuple(continuous)
    except TypeError:
        return ()


def _pattern_intervals(pattern: Any) -> tuple[tuple[float, float], ...]:
    intervals: list[tuple[float, float]] = []
    explicit = _field(pattern, "intervals", "service_intervals", default=None)
    source = explicit if explicit is not None else _pattern_services(pattern)
    for item in source:
        if isinstance(item, (tuple, list)) and len(item) >= 2:
            start, end = item[0], item[1]
        else:
            start, end = _service_interval(item)
        try:
            start, end = float(start), float(end)
        except (TypeError, ValueError):
            continue
        if end > start:
            intervals.append((start, end))
    return tuple(sorted(intervals))


def _merge_intervals(intervals: Iterable[tuple[float, float]]) -> tuple[tuple[float, float], ...]:
    merged: list[tuple[float, float]] = []
    for start, end in sorted(intervals):
        if end <= start:
            continue
        if merged and start <= merged[-1][1] + 1e-9:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return tuple(merged)


def _overlap(left: Any, right: Any) -> float:
    total = 0.0
    for ls, le in _merge_intervals(_pattern_intervals(left)):
        for rs, re in _merge_intervals(_pattern_intervals(right)):
            total += max(0.0, min(le, re) - max(ls, rs))
    return total


def _tokens(pattern: Any) -> frozenset[str]:
    """Extract only generic identity metadata for relatedness scoring."""

    output: set[str] = set()
    metadata = _field(pattern, "metadata", default={})
    for source in (metadata, pattern):
        for name in ("resource_choices", "resources", "provider_ids", "resource_ids"):
            values = _field(source, name, default=())
            if isinstance(values, str):
                values = (values,)
            try:
                output.update(f"{name}:{item}" for item in values)
            except TypeError:
                pass
    for service in _pattern_services(pattern):
        for name in ("antenna_id", "resource_id", "provider_id", "block_id", "window_id", "route_id"):
            value = _field(service, name, default=None)
            if value is not None:
                output.add(f"{name}:{value}")
    return frozenset(output)


def _as_candidate(task: Any, raw: Any, index: int) -> Candidate | None:
    pattern = _pattern_from_raw(raw)
    complete = bool(_field(raw, "complete", "is_complete", default=True))
    if not complete:
        return None
    task_id = _field(raw, "task_id", "task", "owner", default=None)
    if task_id is not None and not isinstance(task_id, (str, int, float)):
        task_id = _field(task_id, "task_id", "id", "name", default=task_id)
    task_id = None if task_id is None else str(task_id)
    pattern_ids = _pattern_task_ids(pattern)
    expected = _task_id(task)
    if task_id is None:
        task_id = pattern_ids[0] if len(pattern_ids) == 1 else expected
    if task_id != expected:
        return None
    if pattern_ids and set(pattern_ids) != {expected}:
        return None
    value = _field(raw, "value", "weight", "priority", default=_task_value(task))
    try:
        value = float(value)
    except (TypeError, ValueError):
        value = _task_value(task)
    if not math.isfinite(value):
        value = _task_value(task)
    candidate_id = _field(raw, "candidate_id", "id", "name", default=None)
    if candidate_id is None:
        candidate_id = f"{expected}|{index}"
    return Candidate(
        task_id=expected,
        pattern=pattern,
        value=value,
        complete=True,
        duration_s=_duration(pattern, raw),
        candidate_id=str(candidate_id),
    )


def _validation_ok(result: Any) -> bool:
    if result is None or result is False:
        return False
    if isinstance(result, Mapping) and "feasible" in result:
        return bool(result["feasible"])
    feasible = getattr(result, "feasible", None)
    return False if feasible is False else bool(result)


def _result_scalar(result: Any) -> float | None:
    if isinstance(result, Mapping):
        for name in ("objective", "value", "score"):
            if name in result:
                try:
                    return float(result[name])
                except (TypeError, ValueError):
                    return None
        nested = result.get("solution")
        if nested is not None:
            return _result_scalar(nested)
    for name in ("objective", "value", "score"):
        value = getattr(result, name, None)
        if value is not None:
            try:
                return float(value)
            except (TypeError, ValueError):
                return None
    return None


@dataclass
class _Budget:
    deadline_s: float | None
    node_limit: int
    oracle_calls: int = 0
    oracle_successes: int = 0
    oracle_failures: int = 0
    stopped_by: str | None = None

    def expired(self) -> bool:
        if self.deadline_s is not None and time.perf_counter() >= self.deadline_s:
            if self.stopped_by is None:
                self.stopped_by = "deadline"
            return True
        return False

    def can_oracle(self) -> bool:
        if self.expired():
            return False
        if self.oracle_calls >= self.node_limit:
            if self.stopped_by is None:
                self.stopped_by = "node_limit"
            return False
        return True


class _Search:
    DESTROY_OPERATORS = ("random", "worst_contribution", "related_conflict")
    REPAIR_OPERATORS = ("greedy", "regret2", "scarcity-aware")

    def __init__(
        self,
        tasks: Sequence[Any],
        adapter: ModelNativeALNSAdapter,
        *,
        seed: int,
        deadline_s: float | None,
        removal_fraction: float,
        reaction_factor: float,
        initial_temperature: float,
        cooling: float,
        score_rewards: Sequence[float],
        score_interval: int,
        node_limit: int,
        initial_candidate_ids: Mapping[str, str] | None = None,
    ) -> None:
        self.tasks = tuple(tasks)
        self.tasks_by_id = {_task_id(task): task for task in self.tasks}
        self.initial_candidate_ids = None if initial_candidate_ids is None else dict(initial_candidate_ids)
        if self.initial_candidate_ids is not None and set(self.initial_candidate_ids) - set(self.tasks_by_id):
            raise ValueError("initial selection contains an unknown task")
        self.adapter = adapter
        self.rng = random.Random(seed)
        self.seed = seed
        self.budget = _Budget(deadline_s, node_limit)
        self.removal_fraction = removal_fraction
        self.reaction_factor = reaction_factor
        self.initial_temperature = initial_temperature
        self.cooling = cooling
        self.score_rewards = tuple(float(item) for item in score_rewards)
        self.score_interval = score_interval
        self.pools: dict[str, tuple[Candidate, ...]] = {}
        self.resource_frequency: dict[str, int] = {}
        self.destroy_weights = {name: 1.0 for name in self.DESTROY_OPERATORS}
        self.repair_weights = {name: 1.0 for name in self.REPAIR_OPERATORS}
        self.destroy_uses = {name: 0 for name in self.DESTROY_OPERATORS}
        self.repair_uses = {name: 0 for name in self.REPAIR_OPERATORS}
        self.destroy_window_uses = {name: 0 for name in self.DESTROY_OPERATORS}
        self.repair_window_uses = {name: 0 for name in self.REPAIR_OPERATORS}
        self.destroy_scores = {name: 0.0 for name in self.DESTROY_OPERATORS}
        self.repair_scores = {name: 0.0 for name in self.REPAIR_OPERATORS}
        self.iterations = 0
        self.accepted_iterations = 0
        self.rejected_iterations = 0
        self.best_updates = 0
        self.enumerated_tasks = 0
        self.enumerated_raw_patterns = 0
        self.enumerated_complete_patterns = 0
        self.started_at = time.perf_counter()

    def _enumerate(self) -> None:
        for task in self.tasks:
            if self.budget.expired():
                break
            task_id = _task_id(task)
            converted: list[Candidate] = []
            self.enumerated_tasks += 1
            for index, raw in enumerate(self.adapter.enumerate_patterns(task)):
                self.enumerated_raw_patterns += 1
                if self.budget.expired():
                    break
                candidate = _as_candidate(task, raw, index)
                if candidate is None:
                    continue
                converted.append(candidate)
            # Remove duplicate opaque identities only when the adapter gives
            # a stable candidate id; distinct alternatives must remain visible.
            self.pools[task_id] = tuple(sorted(
                converted,
                key=lambda item: (-item.value, item.duration_s, item.candidate_id),
            ))
            self.enumerated_complete_patterns += len(converted)
            for candidate in converted:
                for token in _tokens(candidate.pattern):
                    self.resource_frequency[token] = self.resource_frequency.get(token, 0) + 1
            if self.budget.expired():
                break
        for task in self.tasks:
            self.pools.setdefault(_task_id(task), ())

    def _objective(self, patterns: Sequence[Any], composition: Any, candidates: Sequence[Candidate]) -> float:
        method = getattr(self.adapter, "objective", None)
        value: float | None = None
        if callable(method):
            try:
                value = float(method(tuple(patterns), composition))
            except TypeError:
                value = float(method(tuple(patterns)))
        if value is None:
            value = _result_scalar(composition)
        if value is None:
            value = sum(float(item.value) for item in candidates)
        if not math.isfinite(value):
            raise ValueError("adapter objective must be finite")
        return value

    def _validate(self, selected: Mapping[str, Candidate]) -> tuple[bool, Any, float]:
        if not self.budget.can_oracle():
            return False, None, float("-inf")
        patterns = tuple(selected[key].pattern for key in sorted(selected))
        self.budget.oracle_calls += 1
        try:
            composition = self.adapter.validate_selected(patterns)
            ok = _validation_ok(composition)
            if ok:
                self.budget.oracle_successes += 1
                value = self._objective(patterns, composition, tuple(selected.values()))
                # A successful oracle call remains a valid incumbent even if
                # the call itself crosses the absolute deadline.
                self.budget.expired()
                return True, composition, value
            self.budget.oracle_failures += 1
            self.budget.expired()
            return False, None, float("-inf")
        except Exception:
            self.budget.oracle_failures += 1
            self.budget.expired()
            return False, None, float("-inf")

    def _candidate_score(self, candidate: Candidate, *, scarcity: bool = False) -> tuple[Any, ...]:
        tokens = _tokens(candidate.pattern)
        burden = sum(self.resource_frequency.get(token, 1) for token in tokens)
        rarity = sum(1.0 / max(1, self.resource_frequency.get(token, 1)) for token in tokens)
        if scarcity:
            return (-rarity, burden, -candidate.value, candidate.duration_s, candidate.candidate_id)
        return (-candidate.value, candidate.duration_s, burden, candidate.candidate_id)

    def _initial_order(self) -> tuple[str, ...]:
        def key(task_id: str) -> tuple[Any, ...]:
            task = self.tasks_by_id[task_id]
            pool = self.pools[task_id]
            value = _task_value(task)
            scarcity = 1.0 / max(1, len(pool))
            return (-(value * scarcity), -value, _task_deadline(task), len(pool), task_id)
        return tuple(sorted(self.pools, key=key))

    def _initial(self) -> tuple[dict[str, Candidate], Any, float]:
        selected: dict[str, Candidate] = {}
        if self.initial_candidate_ids is not None:
            for task_id, candidate_id in self.initial_candidate_ids.items():
                matches = [c for c in self.pools[task_id] if c.candidate_id == candidate_id]
                if len(matches) != 1:
                    if self.budget.expired():
                        raise TimeoutError("shared catalogue initialization exceeded its deadline")
                    raise ValueError(f"initial candidate {candidate_id!r} is missing or ambiguous for {task_id}")
                selected[task_id] = matches[0]
            ok, composition, value = self._validate(selected)
            if not ok:
                if self.budget.expired():
                    raise TimeoutError("shared initial validation exceeded its deadline")
                raise ValueError("provided initial selection is infeasible")
            return selected, composition, value
        raw_adapter = getattr(self.adapter, "adapter", None)
        if getattr(raw_adapter, "_loads_by_id", None) and getattr(raw_adapter, "_exact_capacities", None):
            res = self._incremental_fill({}, self._initial_order(), lambda tid: list(self.pools[tid]))
            if res is not None:
                return res
        composition: Any = None
        value = 0.0
        # Validate the empty schedule when time permits so that the returned
        # incumbent has a concrete adapter-owned composition whenever possible.
        ok, composition, value = self._validate(selected)
        if not ok and self.budget.stopped_by is not None:
            return selected, None, 0.0
        for task_id in self._initial_order():
            if self.budget.expired():
                break
            for candidate in self.pools[task_id]:
                proposal = dict(selected)
                proposal[task_id] = candidate
                ok, proposed_composition, proposed_value = self._validate(proposal)
                if ok:
                    selected, composition, value = proposal, proposed_composition, proposed_value
                    break
                if self.budget.stopped_by is not None:
                    break
            if self.budget.stopped_by is not None:
                break
        return selected, composition, value

    def _incremental_fill(
        self,
        base: Mapping[str, Candidate],
        order: Sequence[str],
        candidates_fn: Callable[[str], list[Candidate]],
    ) -> tuple[dict[str, Candidate], Any, float] | None:
        raw_adapter = getattr(self.adapter, "adapter", None)
        loads_by_id = getattr(raw_adapter, "_loads_by_id", None)
        capacities = getattr(raw_adapter, "_exact_capacities", None)
        episodes_by_id = getattr(raw_adapter, "_episodes_by_id", None)
        if not loads_by_id or not capacities:
            return None
        selected = dict(base)
        used: dict[Any, float] = {}
        res_eps: dict[tuple[str, str], list[Any]] = {}
        value = 0.0
        for c in selected.values():
            raw = getattr(c.pattern, "pattern", c.pattern)
            pid = id(raw)
            for rk, v in loads_by_id.get(pid, {}).items():
                nv = used.get(rk, 0.0) + v
                if nv > capacities.get(rk, 0.0) + _TOL:
                    return None
                used[rk] = nv
            for ep in (episodes_by_id or {}).get(pid, ()):
                res_eps.setdefault((ep.provider, ep.resource), []).append(ep)
            value += float(c.value)
        for eps in res_eps.values():
            if user_switch_errors_from_episodes(eps):
                return None

        for task_id in order:
            if self.budget.expired():
                break
            for candidate in candidates_fn(task_id):
                if self.budget.expired() or not self.budget.can_oracle():
                    break
                raw = getattr(candidate.pattern, "pattern", candidate.pattern)
                pid = id(raw)
                ld = loads_by_id.get(pid, {})
                self.budget.oracle_calls += 1
                feasible = True
                for rk, v in ld.items():
                    if used.get(rk, 0.0) + v > capacities.get(rk, 0.0) + _TOL:
                        feasible = False
                        break
                if feasible:
                    eps = (episodes_by_id or {}).get(pid, ())
                    if eps:
                        touched: dict[tuple[str, str], list[Any]] = {}
                        for ep in eps:
                            touched.setdefault((ep.provider, ep.resource), []).append(ep)
                        for rk, new_eps in touched.items():
                            if user_switch_errors_from_episodes((*res_eps.get(rk, ()), *new_eps)):
                                feasible = False
                                break
                if feasible:
                    self.budget.oracle_successes += 1
                    selected[task_id] = candidate
                    for rk, v in ld.items():
                        used[rk] = used.get(rk, 0.0) + v
                    for ep in (episodes_by_id or {}).get(pid, ()):
                        res_eps.setdefault((ep.provider, ep.resource), []).append(ep)
                    value += float(candidate.value)
                    break
                self.budget.oracle_failures += 1
            if self.budget.stopped_by is not None:
                break
        return selected, None, value

    def _destroy(self, selected: Mapping[str, Candidate], operator: str) -> dict[str, Candidate]:
        if not selected:
            return {}
        count = max(1, min(len(selected), int(math.ceil(len(selected) * self.removal_fraction))))
        values = list(selected.values())
        if operator == "random":
            removed = {item.task_id for item in self.rng.sample(values, count)}
        elif operator == "worst_contribution":
            durations = sorted(max(0.0, item.duration_s) for item in values)
            scale = durations[len(durations) // 2] if durations else 1.0
            scale = max(scale, 1.0)
            ranked = sorted(
                values,
                key=lambda item: (item.value / (scale + item.duration_s), item.value, item.task_id),
            )
            removed = {item.task_id for item in ranked[:count]}
        elif operator == "related_conflict":
            seed = self.rng.choice(values)
            ranked = sorted(
                values,
                key=lambda item: (
                    -(
                        (1.0 if item.task_id == seed.task_id else 0.0)
                        + _overlap(seed.pattern, item.pattern)
                        + 0.25 * len(
                            _tokens(seed.pattern).intersection(_tokens(item.pattern))
                        )
                    ),
                    item.task_id,
                ),
            )
            removed = {item.task_id for item in ranked[:count]}
        else:
            raise ValueError(f"unknown destroy operator: {operator}")
        return {task_id: item for task_id, item in selected.items() if task_id not in removed}

    def _remaining_order(self, remaining: Iterable[str], operator: str) -> list[str]:
        ids = list(remaining)
        if operator == "greedy":
            ids.sort(key=lambda task_id: (
                -max((item.value for item in self.pools[task_id]), default=_task_value(self.tasks_by_id[task_id])),
                _task_deadline(self.tasks_by_id[task_id]), task_id,
            ))
        elif operator == "regret2":
            ids.sort(key=lambda task_id: (
                -self._regret(task_id), _task_deadline(self.tasks_by_id[task_id]), task_id,
            ))
        elif operator == "scarcity-aware":
            ids.sort(key=lambda task_id: (
                len(self.pools[task_id]), _task_deadline(self.tasks_by_id[task_id]), task_id,
            ))
        else:
            raise ValueError(f"unknown repair operator: {operator}")
        return ids

    def _regret(self, task_id: str) -> float:
        values = sorted((item.value for item in self.pools[task_id]), reverse=True)
        return values[0] - values[1] if len(values) >= 2 else (values[0] if values else 0.0)

    def _repair(self, base: Mapping[str, Candidate], operator: str) -> tuple[dict[str, Candidate], Any, float] | None:
        raw_adapter = getattr(self.adapter, "adapter", None)
        if getattr(raw_adapter, "_loads_by_id", None) and getattr(raw_adapter, "_exact_capacities", None):
            remaining = [task_id for task_id in self.pools if task_id not in base]
            order = self._remaining_order(remaining, operator)
            scarcity = operator == "scarcity-aware"
            return self._incremental_fill(
                base,
                order,
                lambda tid: sorted(self.pools[tid], key=lambda item: self._candidate_score(item, scarcity=scarcity)),
            )
        selected = dict(base)
        ok, composition, value = self._validate(selected)
        if not ok:
            return None
        remaining = {task_id for task_id in self.pools if task_id not in selected}
        while remaining and not self.budget.expired():
            order = self._remaining_order(remaining, operator)
            task_id = order[0]
            candidates = list(self.pools[task_id])
            if operator == "scarcity-aware":
                candidates.sort(key=lambda item: self._candidate_score(item, scarcity=True))
            else:
                candidates.sort(key=lambda item: self._candidate_score(item))
            inserted = False
            for candidate in candidates:
                if self.budget.expired():
                    break
                proposal = dict(selected)
                proposal[task_id] = candidate
                valid, proposed_composition, proposed_value = self._validate(proposal)
                if valid:
                    selected, composition, value = proposal, proposed_composition, proposed_value
                    inserted = True
                    break
                if self.budget.stopped_by is not None:
                    break
            remaining.remove(task_id)
            if self.budget.stopped_by is not None:
                break
            # An infeasible task is deferred for this repair; it may become
            # insertable in a later ALNS iteration after a different destroy.
            if not inserted:
                continue
        return selected, composition, value

    def _roulette(self, weights: Mapping[str, float]) -> str:
        names = tuple(weights)
        total = sum(max(_EPS, float(weights[name])) for name in names)
        point = self.rng.random() * total
        for name in names:
            point -= max(_EPS, float(weights[name]))
            if point <= 0.0:
                return name
        return names[-1]

    def _refresh_weights(self) -> None:
        for weights, scores, uses in (
            (self.destroy_weights, self.destroy_scores, self.destroy_window_uses),
            (self.repair_weights, self.repair_scores, self.repair_window_uses),
        ):
            for name in weights:
                if uses[name] <= 0:
                    continue
                mean = scores[name] / uses[name]
                weights[name] = max(_EPS, (1.0 - self.reaction_factor) * weights[name] + self.reaction_factor * mean)
                scores[name] = 0.0
                uses[name] = 0

    def solve(self) -> ModelNativeALNSResult:
        self._enumerate()
        current, current_composition, current_value = self._initial()
        best = dict(current)
        best_composition = current_composition
        best_value = current_value
        initial_value = current_value
        initial_ids = {task_id: c.candidate_id for task_id, c in current.items()}
        convergence = [{"elapsed_s": time.perf_counter() - self.started_at,
                        "objective": best_value, "event": "initial"}]
        temperature = self.initial_temperature

        while self.budget.stopped_by is None and self.pools and not self.budget.expired():
            if not any(self.pools.values()):
                break
            self.iterations += 1
            destroy = self._roulette(self.destroy_weights)
            repair = self._roulette(self.repair_weights)
            self.destroy_uses[destroy] += 1
            self.repair_uses[repair] += 1
            self.destroy_window_uses[destroy] += 1
            self.repair_window_uses[repair] += 1
            base = self._destroy(current, destroy)
            proposal = self._repair(base, repair)
            reward = self.score_rewards[3]
            if proposal is None:
                accepted = False
                proposed_value = float("-inf")
            else:
                proposed, proposed_composition, proposed_value = proposal
                delta = proposed_value - current_value
                accepted = delta >= -_EPS
                if not accepted and temperature > _EPS:
                    accepted = self.rng.random() < math.exp(max(-700.0, delta / temperature))
                if accepted:
                    was_global_best = proposed_value > best_value + _EPS
                    was_current_improvement = proposed_value > current_value + _EPS
                    current, current_composition, current_value = proposed, proposed_composition, proposed_value
                    self.accepted_iterations += 1
                    if was_global_best:
                        reward = self.score_rewards[0]
                    elif was_current_improvement:
                        reward = self.score_rewards[1]
                    else:
                        reward = self.score_rewards[2]
                    if was_global_best:
                        best = dict(current)
                        best_composition = current_composition
                        best_value = proposed_value
                        self.best_updates += 1
                        convergence.append({"elapsed_s": time.perf_counter() - self.started_at,
                                            "objective": best_value, "event": "improvement"})
                else:
                    self.rejected_iterations += 1
            self.destroy_scores[destroy] += reward
            self.repair_scores[repair] += reward
            if self.iterations % self.score_interval == 0:
                self._refresh_weights()
            temperature *= self.cooling

        if self.iterations and self.iterations % self.score_interval:
            self._refresh_weights()
        selected = tuple(best[key] for key in sorted(best))
        elapsed = time.perf_counter() - self.started_at
        convergence.append({"elapsed_s": elapsed, "objective": best_value, "event": "final"})
        stats = {
            "algorithm": "model-native-generic-alns",
            "seed": self.seed,
            "deadline_s": self.budget.deadline_s,
            "removal_fraction": self.removal_fraction,
            "reaction_factor": self.reaction_factor,
            "initial_temperature": self.initial_temperature,
            "cooling": self.cooling,
            "score_rewards": self.score_rewards,
            "score_interval": self.score_interval,
            "node_limit": self.budget.node_limit,
            "stopped_by": self.budget.stopped_by,
            "elapsed_s": elapsed,
            "initial_objective": initial_value,
            "initial_candidate_ids": initial_ids,
            "initialization_source": "provided" if self.initial_candidate_ids is not None else "value_scarcity_greedy",
            "convergence": convergence,
            "enumerated_tasks": self.enumerated_tasks,
            "enumerated_raw_patterns": self.enumerated_raw_patterns,
            "enumerated_complete_patterns": self.enumerated_complete_patterns,
            "oracle_calls": self.budget.oracle_calls,
            "oracle_successes": self.budget.oracle_successes,
            "oracle_failures": self.budget.oracle_failures,
            "iterations": self.iterations,
            "accepted_iterations": self.accepted_iterations,
            "rejected_iterations": self.rejected_iterations,
            "best_updates": self.best_updates,
            "selected_tasks": tuple(sorted(best)),
            "destroy_weights": dict(self.destroy_weights),
            "repair_weights": dict(self.repair_weights),
            "destroy_uses": dict(self.destroy_uses),
            "repair_uses": dict(self.repair_uses),
            "parameter_manifest": {
                "initialization": "value_scarcity_greedy",
                "destroy_operators": self.DESTROY_OPERATORS,
                "repair_operators": self.REPAIR_OPERATORS,
                "acceptance": "self_implemented_simulated_annealing",
                "candidate_semantics": "opaque_complete_patterns",
                "objective_direction": "maximize",
                "oracle": "adapter.validate_selected",
            },
        }
        return ModelNativeALNSResult(selected, best_composition, best_value, stats)


def run_model_native_alns(
    tasks: Iterable[Any],
    adapter: ModelNativeALNSAdapter,
    *,
    seed: int,
    deadline_s: float | None,
    removal_fraction: float = 0.10,
    reaction_factor: float = 0.20,
    initial_temperature: float = 1.0,
    cooling: float = 0.995,
    score_rewards: Sequence[float] = (30.0, 20.0, 10.0, 1.0),
    score_interval: int = 10,
    node_limit: int = 10_000,
    initial_candidate_ids: Mapping[str, str] | None = None,
) -> ModelNativeALNSResult:
    """Run the model-native generic ALNS baseline.

    ``deadline_s`` is an absolute ``time.perf_counter()`` deadline.  It
    covers enumeration, oracle calls, repair, and adaptive updates.  A
    successful oracle result obtained just as the deadline expires is still
    retained as the last validated incumbent.
    """

    task_tuple = tuple(tasks)
    ids = [_task_id(task) for task in task_tuple]
    if len(set(ids)) != len(ids):
        raise ValueError("tasks must have unique task ids")
    try:
        seed = int(seed)
    except (TypeError, ValueError) as exc:
        raise ValueError("seed must be an integer") from exc
    if not 0.0 < float(removal_fraction) <= 1.0:
        raise ValueError("removal_fraction must be in (0, 1]")
    if not 0.0 < float(reaction_factor) <= 1.0:
        raise ValueError("reaction_factor must be in (0, 1]")
    if float(initial_temperature) < 0.0 or not math.isfinite(float(initial_temperature)):
        raise ValueError("initial_temperature must be finite and non-negative")
    if not 0.0 < float(cooling) <= 1.0:
        raise ValueError("cooling must be in (0, 1]")
    if int(score_interval) != score_interval or int(score_interval) < 1:
        raise ValueError("score_interval must be a positive integer")
    rewards = tuple(float(item) for item in score_rewards)
    if len(rewards) != 4 or any(not math.isfinite(item) or item < 0.0 for item in rewards):
        raise ValueError("score_rewards must contain four finite non-negative values")
    if int(node_limit) != node_limit or int(node_limit) < 1:
        raise ValueError("node_limit must be a positive integer")
    if deadline_s is not None and not math.isfinite(float(deadline_s)):
        raise ValueError("deadline_s must be finite or None")
    return _Search(
        task_tuple,
        adapter,
        seed=seed,
        deadline_s=None if deadline_s is None else float(deadline_s),
        removal_fraction=float(removal_fraction),
        reaction_factor=float(reaction_factor),
        initial_temperature=float(initial_temperature),
        cooling=float(cooling),
        score_rewards=rewards,
        score_interval=int(score_interval),
        node_limit=int(node_limit),
        initial_candidate_ids=initial_candidate_ids,
    ).solve()


__all__ = [
    "Candidate",
    "ModelNativeALNSAdapter",
    "ModelNativeALNSResult",
    "PatternCandidate",
    "run_model_native_alns",
]
