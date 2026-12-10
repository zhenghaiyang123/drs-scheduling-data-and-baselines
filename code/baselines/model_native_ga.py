"""Model-native standard genetic algorithm over opaque complete patterns.

This module is intentionally a policy-only baseline.  The adapter owns the
physical model and exposes complete task patterns; the GA never constructs a
partial service, imports a proposed-search helper, or interprets a pattern's
resources.  The public boundary is deliberately small::

    enumerate_patterns(task) -> iterable[pattern]
    validate_selected(patterns) -> composition or infeasible result
    objective(patterns, composition) -> scalar (larger is better)

The chromosome is a mapping from task id to a catalogue index or ``None``.
Every accepted chromosome has exactly one complete pattern per selected task,
and every feasibility decision is made by the adapter's strict oracle.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
import math
import random
import time
from typing import Any, Protocol

from drs_model.user_switching import user_switch_errors_from_episodes

_TOL = 1e-7


class ModelNativeGAAdapter(Protocol):
    """Adapter boundary for the model-native standard GA."""

    def enumerate_patterns(self, task: Any) -> Iterable[Any]:
        """Return complete, opaque alternatives for one task."""

    def validate_selected(self, patterns: Sequence[Any]) -> Any:
        """Return an adapter-owned composition, or an infeasible result."""

    def objective(self, patterns: Sequence[Any], composition: Any) -> float:
        """Return the scalar objective to maximize."""


@dataclass(frozen=True)
class StandardGACandidate:
    """Auditable catalogue entry used by the GA internally and in traces."""

    task_id: str
    pattern: Any
    value: float = 0.0
    complete: bool = True
    candidate_id: str = ""


Candidate = StandardGACandidate
ModelNativeGACandidate = StandardGACandidate
GACandidate = StandardGACandidate


@dataclass(frozen=True)
class ModelNativeGAResult:
    """Best validated incumbent returned by :func:`run_model_native_ga`."""

    selected_patterns: tuple[Any, ...]
    composition: Any
    objective: float
    stats: Mapping[str, Any]

    @property
    def selected(self) -> tuple[Any, ...]:
        """Compatibility alias used by other baseline result objects."""

        return self.selected_patterns

    @property
    def best_feasible(self) -> tuple[Any, ...]:
        return self.selected_patterns

    @property
    def best_value(self) -> float:
        return self.objective

    @property
    def feasible(self) -> bool:
        # The empty selection is the safe lower-bound incumbent.  If an
        # adapter rejects it, composition can be None, but no infeasible
        # non-empty selection is ever returned.
        return bool(self.stats.get("incumbent_validated", False))


StandardGAResult = ModelNativeGAResult
GAResult = ModelNativeGAResult


@dataclass(frozen=True)
class _Option:
    task_id: str
    pattern: Any
    value: float
    candidate_id: str
    ordinal: int


@dataclass(frozen=True)
class _Evaluated:
    genome: Mapping[str, _Option | None]
    composition: Any
    score: float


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
        raise ValueError("task must expose task_id, id, or name")
    return str(value)


def _task_value(task: Any) -> float:
    value = _field(task, "weight", "value", "priority", default=0.0)
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"task {_task_id(task)!r} has a non-numeric value") from exc
    if not math.isfinite(result):
        raise ValueError(f"task {_task_id(task)!r} has a non-finite value")
    return result


def _task_deadline(task: Any) -> float:
    value = _field(task, "deadline_s", "deadline", "end_s", default=float("inf"))
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"task {_task_id(task)!r} has a non-numeric deadline") from exc
    if math.isnan(result):
        raise ValueError(f"task {_task_id(task)!r} has a NaN deadline")
    return result


def _candidate_value(pattern: Any, task: Any) -> float:
    value = _field(pattern, "value", "weight", "priority", default=None)
    if value is None:
        value = _task_value(task)
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise TypeError(f"candidate for task {_task_id(task)!r} has a non-numeric value") from exc
    if not math.isfinite(result):
        raise ValueError(f"candidate for task {_task_id(task)!r} has a non-finite value")
    return result


def _candidate_id(pattern: Any, task_id: str, ordinal: int) -> str:
    value = _field(pattern, "candidate_id", "id", "name", default=None)
    return str(value) if value is not None else f"{task_id}|candidate-{ordinal}"


def _interpret_validation(result: Any) -> tuple[bool, Any]:
    """Normalize common adapter result styles without inspecting patterns."""

    if isinstance(result, Mapping) and "feasible" in result:
        feasible = bool(result["feasible"])
        if not feasible:
            return False, None
        composition = result.get(
            "composition", result.get("solution", result.get("result", result))
        )
        return True, composition
    if hasattr(result, "feasible"):
        feasible = bool(getattr(result, "feasible"))
        if not feasible:
            return False, None
        composition = getattr(result, "composition", getattr(result, "solution", result))
        return True, composition
    if result is None or result is False:
        return False, None
    return True, result


def _validate_parameters(
    seed: int,
    deadline_s: float,
    population_size: int,
    crossover_rate: float,
    mutation_rate: float,
    tournament_size: int,
    max_generations: int | None,
) -> tuple[int, float, int, float, float, int, int | None]:
    if isinstance(seed, bool):
        raise TypeError("seed must be an integer")
    try:
        seed_value = int(seed)
    except (TypeError, ValueError) as exc:
        raise TypeError("seed must be an integer") from exc
    if seed_value != seed:
        raise ValueError("seed must be an integer")
    try:
        deadline_value = float(deadline_s)
    except (TypeError, ValueError) as exc:
        raise TypeError("deadline_s must be a finite positive number") from exc
    if not math.isfinite(deadline_value) or deadline_value <= 0.0:
        raise ValueError("deadline_s must be a finite positive number")

    if isinstance(population_size, bool) or int(population_size) != population_size:
        raise TypeError("population_size must be an integer")
    population_value = int(population_size)
    if population_value < 1:
        raise ValueError("population_size must be at least one")

    def rate(name: str, value: float) -> float:
        try:
            converted = float(value)
        except (TypeError, ValueError) as exc:
            raise TypeError(f"{name} must be in [0, 1]") from exc
        if not math.isfinite(converted) or not 0.0 <= converted <= 1.0:
            raise ValueError(f"{name} must be in [0, 1]")
        return converted

    crossover_value = rate("crossover_rate", crossover_rate)
    mutation_value = rate("mutation_rate", mutation_rate)

    if isinstance(tournament_size, bool) or int(tournament_size) != tournament_size:
        raise TypeError("tournament_size must be an integer")
    tournament_value = int(tournament_size)
    if tournament_value < 1 or tournament_value > population_value:
        raise ValueError("tournament_size must be between 1 and population_size")

    if max_generations is not None:
        if isinstance(max_generations, bool) or int(max_generations) != max_generations:
            raise TypeError("max_generations must be an integer or None")
        max_generations = int(max_generations)
        if max_generations < 0:
            raise ValueError("max_generations must be non-negative")
    return (
        seed_value,
        deadline_value,
        population_value,
        crossover_value,
        mutation_value,
        tournament_value,
        max_generations,
    )


class _StandardGA:
    """Stateful implementation kept private so the public API stays small."""

    _SAFETY_GENERATIONS = 100_000

    def __init__(
        self,
        tasks: Sequence[Any],
        adapter: ModelNativeGAAdapter,
        *,
        seed: int,
        deadline_s: float,
        population_size: int,
        crossover_rate: float,
        mutation_rate: float,
        tournament_size: int,
        max_generations: int | None,
        initial_candidate_ids: Mapping[str, str] | None = None,
    ) -> None:
        self.tasks = tuple(tasks)
        self.adapter = adapter
        self.rng = random.Random(seed)
        self.seed = seed
        self.started_at = time.perf_counter()
        self.deadline = self.started_at + deadline_s
        self.population_size = population_size
        self.crossover_rate = crossover_rate
        self.mutation_rate = mutation_rate
        self.tournament_size = tournament_size
        self.max_generations = max_generations
        self.initial_candidate_ids = None if initial_candidate_ids is None else dict(initial_candidate_ids)
        self.task_ids = tuple(_task_id(task) for task in self.tasks)
        self.task_by_id = dict(zip(self.task_ids, self.tasks))
        self.task_rank = {task_id: rank for rank, task_id in enumerate(self.task_ids)}
        if self.initial_candidate_ids is not None and set(self.initial_candidate_ids) - set(self.task_ids):
            raise ValueError("initial selection contains an unknown task")
        self.catalog: dict[str, tuple[_Option, ...]] = {}
        self.stats: dict[str, Any] = {
            "algorithm": "model-native standard GA",
            "seed": seed,
            "deadline_s": deadline_s,
            "population_size": population_size,
            "crossover_rate": crossover_rate,
            "mutation_rate": mutation_rate,
            "tournament_size": tournament_size,
            "max_generations": max_generations,
            "task_count": len(self.tasks),
            "candidate_enumeration_calls": 0,
            "candidates_enumerated": 0,
            "incomplete_candidates_rejected": 0,
            "oracle_calls": 0,
            "objective_calls": 0,
            "feasible_evaluations": 0,
            "infeasible_evaluations": 0,
            "repair_attempts": 0,
            "repair_successes": 0,
            "initialization_evaluations": 0,
            "offspring_evaluated": 0,
            "generations": 0,
            "timed_out": False,
            "stop_reason": "completed",
            "incumbent_validated": False,
            "initialization_source": "provided" if initial_candidate_ids is not None else "greedy_and_random",
            "best_updates": 0,
            "convergence": [],
        }
        self.best: _Evaluated | None = None

    def expired(self) -> bool:
        if time.perf_counter() >= self.deadline:
            self.stats["timed_out"] = True
            self.stats["stop_reason"] = "absolute_deadline"
            return True
        return False

    def _enumerate_catalog(self) -> None:
        for task in self.tasks:
            if self.expired():
                break
            task_id = _task_id(task)
            self.stats["candidate_enumeration_calls"] += 1
            raw = self.adapter.enumerate_patterns(task)
            if raw is None:
                raise TypeError(f"enumerate_patterns({task_id!r}) returned None")
            options: list[_Option] = []
            for item in raw:
                if self.expired():
                    break
                complete = _field(item, "complete", default=True)
                if complete is False:
                    self.stats["incomplete_candidates_rejected"] += 1
                    continue
                ordinal = len(options)
                # The neutral layer hands baselines an opaque wrapper
                # (CompletePattern) around the exact solution.  Every other
                # model-native baseline unwraps to the inner V4Solution when
                # it stores a selected candidate, and the runner's final
                # strict compose (combine_selected_patterns) accepts only
                # V4Solution/PlanColumn or an object exposing ``.solution``.
                # Unwrap here so validation, the fast oracle, and the final
                # strict compose all receive the same exact pattern.
                solution = _field(item, "pattern", "solution", default=item)
                options.append(_Option(
                    task_id=task_id,
                    pattern=solution,
                    value=_candidate_value(solution, task),
                    candidate_id=_candidate_id(item, task_id, ordinal),
                    ordinal=ordinal,
                ))
                self.stats["candidates_enumerated"] += 1
            self.catalog[task_id] = tuple(options)
        for task_id in self.task_ids:
            self.catalog.setdefault(task_id, ())

    def _empty_genome(self) -> dict[str, _Option | None]:
        return {task_id: None for task_id in self.task_ids}

    def _patterns(self, genome: Mapping[str, _Option | None]) -> tuple[Any, ...]:
        return tuple(
            option.pattern
            for task_id in self.task_ids
            if (option := genome.get(task_id)) is not None
        )

    def _oracle(self, genome: Mapping[str, _Option | None]) -> tuple[bool, Any]:
        self.stats["oracle_calls"] += 1
        patterns = self._patterns(genome)
        try:
            raw_result = self.adapter.validate_selected(patterns)
        except Exception:
            self.stats["infeasible_evaluations"] += 1
            return False, None
        feasible, composition = _interpret_validation(raw_result)
        if feasible:
            self.stats["feasible_evaluations"] += 1
        else:
            self.stats["infeasible_evaluations"] += 1
        return feasible, composition

    def _score(self, genome: Mapping[str, _Option | None], composition: Any) -> float:
        self.stats["objective_calls"] += 1
        value = self.adapter.objective(self._patterns(genome), composition)
        try:
            score = float(value)
        except (TypeError, ValueError) as exc:
            raise TypeError("adapter objective must return a numeric scalar") from exc
        if not math.isfinite(score):
            raise ValueError("adapter objective must return a finite scalar")
        return score

    def _evaluate(self, genome: Mapping[str, _Option | None]) -> _Evaluated | None:
        feasible, composition = self._oracle(genome)
        if not feasible:
            return None
        score = self._score(genome, composition)
        return _Evaluated(dict(genome), composition, score)

    def _signature(self, genome: Mapping[str, _Option | None]) -> tuple[int, ...]:
        return tuple(
            -1 if genome.get(task_id) is None else genome[task_id].ordinal
            for task_id in self.task_ids
        )

    def _is_better(self, candidate: _Evaluated, incumbent: _Evaluated | None) -> bool:
        if incumbent is None:
            return True
        if candidate.score != incumbent.score:
            return candidate.score > incumbent.score
        candidate_count = sum(option is not None for option in candidate.genome.values())
        incumbent_count = sum(option is not None for option in incumbent.genome.values())
        if candidate_count != incumbent_count:
            return candidate_count > incumbent_count
        return self._signature(candidate.genome) < self._signature(incumbent.genome)

    def _record(self, evaluated: _Evaluated | None) -> None:
        if evaluated is not None and self._is_better(evaluated, self.best):
            improved = self.best is not None and evaluated.score > self.best.score
            self.best = evaluated
            self.stats["incumbent_validated"] = True
            if improved:
                self.stats["best_updates"] += 1
            trace = self.stats["convergence"]
            if not trace or evaluated.score > trace[-1]["objective"]:
                trace.append({"elapsed_s": time.perf_counter() - self.started_at,
                              "objective": evaluated.score, "event": "improvement" if trace else "initial"})

    def _provided_initial(self) -> _Evaluated:
        genome = self._empty_genome()
        for task_id, candidate_id in self.initial_candidate_ids.items():
            matches = [option for option in self.catalog[task_id] if option.candidate_id == candidate_id]
            if len(matches) != 1:
                if self.expired():
                    raise TimeoutError("shared catalogue initialization exceeded its deadline")
                raise ValueError(f"initial candidate {candidate_id!r} is missing or ambiguous for {task_id}")
            genome[task_id] = matches[0]
        evaluated = self._evaluate(genome)
        if evaluated is None:
            if self.expired():
                raise TimeoutError("shared initial validation exceeded its deadline")
            raise ValueError("provided initial selection is infeasible")
        return evaluated

    def _ordered_task_ids(self, *, randomized: bool = False) -> list[str]:
        ordered = sorted(
            self.task_ids,
            key=lambda task_id: (
                -_task_value(self.task_by_id[task_id]),
                _task_deadline(self.task_by_id[task_id]),
                task_id,
            ),
        )
        if randomized:
            self.rng.shuffle(ordered)
        return ordered

    def _option_order(self, task_id: str, *, randomized: bool = False) -> list[int]:
        indices = list(range(len(self.catalog[task_id])))
        indices.sort(
            key=lambda index: (
                -self.catalog[task_id][index].value,
                self.catalog[task_id][index].candidate_id,
                index,
            )
        )
        if randomized:
            self.rng.shuffle(indices)
        return indices

    def _incremental_build(
        self,
        task_ids: Sequence[str],
        option_order_fn: Callable[[str], list[int]],
        *,
        count_init: bool = False,
    ) -> dict[str, _Option | None] | None:
        raw_adapter = getattr(self.adapter, "adapter", None)
        loads_by_id = getattr(raw_adapter, "_loads_by_id", None)
        capacities = getattr(raw_adapter, "_exact_capacities", None)
        episodes_by_id = getattr(raw_adapter, "_episodes_by_id", None)
        if not loads_by_id or not capacities:
            return None
        genome = self._empty_genome()
        used: dict[Any, float] = {}
        res_eps: dict[tuple[str, str], list[Any]] = {}
        for task_id in task_ids:
            if self.expired():
                break
            for index in option_order_fn(task_id):
                if self.expired():
                    break
                opt = self.catalog[task_id][index]
                raw = getattr(opt.pattern, "pattern", opt.pattern)
                pid = id(raw)
                ld = loads_by_id.get(pid, {})
                self.stats["oracle_calls"] += 1
                if count_init:
                    self.stats["initialization_evaluations"] += 1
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
                    self.stats["feasible_evaluations"] += 1
                    genome[task_id] = opt
                    for rk, v in ld.items():
                        used[rk] = used.get(rk, 0.0) + v
                    for ep in (episodes_by_id or {}).get(pid, ()):
                        res_eps.setdefault((ep.provider, ep.resource), []).append(ep)
                    break
                self.stats["infeasible_evaluations"] += 1
        return genome

    def _greedy_initial(self) -> dict[str, _Option | None]:
        fast = self._incremental_build(
            self._ordered_task_ids(),
            lambda tid: self._option_order(tid),
            count_init=True,
        )
        if fast is not None:
            return fast
        genome = self._empty_genome()
        for task_id in self._ordered_task_ids():
            if self.expired():
                break
            for index in self._option_order(task_id):
                trial = dict(genome)
                trial[task_id] = self.catalog[task_id][index]
                evaluated = self._evaluate(trial)
                self.stats["initialization_evaluations"] += 1
                if evaluated is not None:
                    genome = trial
                    break
        return genome

    def _random_initial(self) -> dict[str, _Option | None]:
        fast = self._incremental_build(
            self._ordered_task_ids(randomized=True),
            lambda tid: self._option_order(tid, randomized=True),
            count_init=True,
        )
        if fast is not None:
            return fast
        genome = self._empty_genome()
        for task_id in self._ordered_task_ids(randomized=True):
            if self.expired():
                break
            indices = self._option_order(task_id, randomized=True)
            for index in indices:
                trial = dict(genome)
                trial[task_id] = self.catalog[task_id][index]
                evaluated = self._evaluate(trial)
                self.stats["initialization_evaluations"] += 1
                if evaluated is not None:
                    genome = trial
                    break
        return genome

    def _repair(self, genome: Mapping[str, _Option | None]) -> _Evaluated | None:
        """Strictly rebuild an infeasible genome by validated insertions."""

        candidate = self._evaluate(genome)
        if candidate is not None:
            return candidate
        self.stats["repair_attempts"] += 1
        task_ids = [task_id for task_id in self._ordered_task_ids() if genome.get(task_id) is not None]
        def _repair_opts(task_id: str) -> list[int]:
            original = genome[task_id]
            options = self._option_order(task_id, randomized=True)
            if original is not None and original.ordinal in options:
                options.remove(original.ordinal)
                options.insert(0, original.ordinal)
            return options
        fast = self._incremental_build(task_ids, _repair_opts, count_init=False)
        if fast is not None:
            if self.expired():
                return None
            repaired_result = self._evaluate(fast)
            if repaired_result is not None:
                self.stats["repair_successes"] += 1
            return repaired_result
        repaired = self._empty_genome()
        for task_id in task_ids:
            if self.expired():
                return None
            options = _repair_opts(task_id)
            accepted = False
            for index in options:
                trial = dict(repaired)
                trial[task_id] = self.catalog[task_id][index]
                evaluated = self._evaluate(trial)
                if evaluated is not None:
                    repaired = trial
                    accepted = True
                    break
            if not accepted:
                repaired[task_id] = None
        repaired_result = self._evaluate(repaired)
        if repaired_result is not None:
            self.stats["repair_successes"] += 1
        return repaired_result

    def _tournament(self, population: Sequence[_Evaluated]) -> _Evaluated:
        sample = self.rng.sample(
            list(population), min(self.tournament_size, len(population))
        )
        winner = sample[0]
        for item in sample[1:]:
            if self._is_better(item, winner):
                winner = item
        return winner

    def _crossover(
        self,
        first: Mapping[str, _Option | None],
        second: Mapping[str, _Option | None],
    ) -> dict[str, _Option | None]:
        if self.rng.random() >= self.crossover_rate:
            return dict(first)
        return {
            task_id: (first.get(task_id) if self.rng.random() < 0.5 else second.get(task_id))
            for task_id in self.task_ids
        }

    def _mutate(self, genome: dict[str, _Option | None]) -> None:
        for task_id in self.task_ids:
            if self.rng.random() >= self.mutation_rate:
                continue
            options = list(range(len(self.catalog[task_id])))
            if not options or self.rng.random() < 0.5:
                genome[task_id] = None
                continue
            current = genome.get(task_id)
            current_index = None if current is None else current.ordinal
            alternatives = [index for index in options if index != current_index]
            selected_index = self.rng.choice(alternatives or options)
            genome[task_id] = self.catalog[task_id][selected_index]

    def solve(self) -> ModelNativeGAResult:
        self._enumerate_catalog()

        # Validate the empty chromosome immediately.  This establishes the
        # lower-bound incumbent before any stochastic search begins.
        empty = None
        if self.initial_candidate_ids is None:
            empty = self._evaluate(self._empty_genome())
            self._record(empty)

        population: list[_Evaluated] = []
        if self.initial_candidate_ids is not None:
            initial = self._provided_initial()
            population.append(initial)
            self._record(initial)
            self.stats["initial_objective"] = initial.score
            self.stats["initial_candidate_ids"] = dict(self.initial_candidate_ids)
        elif not self.expired():
            heuristic = self._greedy_initial()
            heuristic_eval = self._repair(heuristic)
            if heuristic_eval is not None:
                population.append(heuristic_eval)
                self._record(heuristic_eval)
                self.stats["initial_objective"] = heuristic_eval.score
        while len(population) < self.population_size and not self.expired():
            individual = self._repair(self._random_initial())
            if individual is None:
                continue
            population.append(individual)
            self._record(individual)

        if not population:
            if empty is not None:
                population = [empty]
            else:
                # An adapter that rejects even the empty selection leaves no
                # validated composition.  Return a safe, explicit result.
                self.stats["stop_reason"] = "no_validated_incumbent"
                self.stats["elapsed_s"] = max(0.0, time.perf_counter() - self.started_at)
                return ModelNativeGAResult((), None, 0.0, dict(self.stats))

        self.stats["initialization_unique_genomes"] = len({self._signature(item.genome) for item in population})
        self.stats["population_initial_best_objective"] = self.best.score if self.best else 0.0
        generation = 0
        safety_limit = self._SAFETY_GENERATIONS
        while not self.expired() and (self.max_generations is None or generation < self.max_generations):
            if generation >= safety_limit:
                self.stats["stop_reason"] = "generation_safety_limit"
                break
            next_population: list[_Evaluated] = []
            elite = population[0]
            for item in population[1:]:
                if self._is_better(item, elite):
                    elite = item
            next_population.append(elite)
            while len(next_population) < self.population_size and not self.expired():
                first = self._tournament(population)
                second = self._tournament(population)
                child = self._crossover(first.genome, second.genome)
                self._mutate(child)
                evaluated = self._repair(child)
                self.stats["offspring_evaluated"] += 1
                if evaluated is None:
                    continue
                next_population.append(evaluated)
                self._record(evaluated)
            if not next_population:
                self.stats["stop_reason"] = "no_feasible_offspring"
                break
            population = next_population
            generation += 1
            self.stats["generations"] = generation
            if len(population) < self.population_size and self.expired():
                break

        if self.max_generations is not None and generation >= self.max_generations and not self.stats["timed_out"]:
            self.stats["stop_reason"] = "max_generations"
        if self.best is None:
            self.stats["elapsed_s"] = max(0.0, time.perf_counter() - self.started_at)
            return ModelNativeGAResult((), None, 0.0, dict(self.stats))
        selected = self._patterns(self.best.genome)
        self.stats["selected_count"] = len(selected)
        self.stats["best_objective"] = self.best.score
        self.stats["elapsed_s"] = max(0.0, time.perf_counter() - self.started_at)
        self.stats["convergence"].append({"elapsed_s": self.stats["elapsed_s"],
                                          "objective": self.best.score, "event": "final"})
        return ModelNativeGAResult(selected, self.best.composition, self.best.score, dict(self.stats))


def run_model_native_ga(
    tasks: Iterable[Any],
    adapter: ModelNativeGAAdapter,
    *,
    seed: int,
    deadline_s: float,
    population_size: int,
    crossover_rate: float,
    mutation_rate: float,
    tournament_size: int,
    max_generations: int | None = None,
    initial_candidate_ids: Mapping[str, str] | None = None,
) -> ModelNativeGAResult:
    """Run standard GA under one absolute wall-clock deadline.

    ``deadline_s`` is a relative duration at entry; the controller converts it
    once to an absolute ``perf_counter`` deadline.  Candidate enumeration,
    validation, objective calls, initialization, repair, and evolution all
    consume that same budget.  The returned incumbent is always the last
    adapter-validated composition.
    """

    if not callable(getattr(adapter, "enumerate_patterns", None)):
        raise TypeError("adapter must provide enumerate_patterns(task)")
    if not callable(getattr(adapter, "validate_selected", None)):
        raise TypeError("adapter must provide validate_selected(patterns)")
    if not callable(getattr(adapter, "objective", None)):
        raise TypeError("adapter must provide objective(patterns, composition)")
    task_list = tuple(tasks)
    task_ids = [_task_id(task) for task in task_list]
    if len(task_ids) != len(set(task_ids)):
        raise ValueError("tasks must have unique task ids")
    parameters = _validate_parameters(
        seed, deadline_s, population_size, crossover_rate, mutation_rate,
        tournament_size, max_generations,
    )
    return _StandardGA(task_list, adapter, seed=parameters[0], deadline_s=parameters[1],
                       population_size=parameters[2], crossover_rate=parameters[3],
                       mutation_rate=parameters[4], tournament_size=parameters[5],
                       max_generations=parameters[6],
                       initial_candidate_ids=initial_candidate_ids).solve()


def _self_test() -> None:
    """Small deterministic smoke test for local development."""

    class _Task:
        def __init__(self, task_id: str, value: float) -> None:
            self.task_id, self.weight = task_id, value

    tasks = (_Task("A", 3.0), _Task("B", 2.0), _Task("C", 1.0))
    catalog = {
        "A": ("A-0", "A-1"),
        "B": ("B-0", "B-1"),
        "C": ("C-0",),
    }
    calls = {"validate": 0, "objective": 0}

    class _Adapter:
        def enumerate_patterns(self, task: _Task):
            return catalog[task.task_id]

        def validate_selected(self, patterns: Sequence[str]):
            calls["validate"] += 1
            names = tuple(patterns)
            if "A-1" in names and "B-1" in names:
                return {"feasible": False}
            return {"feasible": True, "composition": names}

        def objective(self, patterns: Sequence[str], composition: Any) -> float:
            calls["objective"] += 1
            return sum(float(pattern[0] == "A") * 3 + float(pattern[0] == "B") * 2 + float(pattern[0] == "C") for pattern in patterns)

    first = run_model_native_ga(tasks, _Adapter(), seed=7, deadline_s=1.0,
                                population_size=6, crossover_rate=0.8,
                                mutation_rate=0.2, tournament_size=2,
                                max_generations=20)
    second = run_model_native_ga(tasks, _Adapter(), seed=7, deadline_s=1.0,
                                 population_size=6, crossover_rate=0.8,
                                 mutation_rate=0.2, tournament_size=2,
                                 max_generations=20)
    assert first.selected_patterns == second.selected_patterns
    assert first.objective == second.objective
    assert first.stats["oracle_calls"] == calls["validate"] // 2
    assert first.stats["objective_calls"] > 0
    assert first.stats["incumbent_validated"]


if __name__ == "__main__":
    _self_test()


__all__ = [
    "Candidate",
    "GACandidate",
    "ModelNativeGAAdapter",
    "ModelNativeGACandidate",
    "ModelNativeGAResult",
    "GAResult",
    "StandardGACandidate",
    "StandardGAResult",
    "run_model_native_ga",
]
