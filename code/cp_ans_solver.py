"""CP-ANS solver for joint relay-satellite and direct-ground scheduling.

Stage I selects MA configuration plans, constructs a packing-informed
complete-pattern catalog, and builds an initial feasible schedule.
Stage II applies D-UCB-guided multi-scale ruin--recreate search over the
joint catalog. Every candidate schedule is verified by the exact
solver-independent feasibility validator.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import multiprocessing as mp
import os
import platform
import subprocess
import sys
import time
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from dataclasses import asdict, fields
from pathlib import Path

from instance_builder import build_instance
from lns_operators import (
    _ejection_search,
    _greedy_select,
    _ruin_recreate,
    _alternative_shift_search,
)
from drs_model.joint_validator import validate_joint_solution
from drs_model.experiment_runtime import budget_compliant as runtime_budget_compliant
from drs_model.experiment_runtime import finalization_reserve_s, remaining_budget_s
from drs_model.provider_plan_artifact import (
    build_provider_plan_artifact,
    load_provider_plan_artifact,
    validate_provider_plan_artifact,
)
from drs_model.segment_semantics import materialize_service_bundle
from drs_model.search_variants import sa_only_instance
from drs_model.strict_audit import StrictAudit
from exact_resource_index import attach_exact_resource_loads
from drs_model.solver.configuration_plan import fixed_plan, select_provider_plan
from plan_signature import PlanColumn, _column_loads
from solution_utils import _dynamic_capacities
from drs_model.solution import (
    ConfigAssignment,
    ContinuousService,
    V4Solution,
    VolumeService,
)
from drs_model.scenario_inputs import (
    scenario_ground_station_ids,
    scenario_ground_windows_path,
    scenario_relay_ids,
    validate_ground_station_inputs,
)
from drs_model.service_index import indexed_task_windows
from drs_model.resource_rules import task_block_compatible
from drs_model.service_rules import EPS
from drs_model.user_switching import (
    selection_user_switch_oracle,
    service_episodes,
)
from pattern_generation.local_completion_dp import generate_complete_certificates
from two_stage_helper import (
    _combine_global,
    _local_columns,
    _split_columns,
)

CODE_ROOT = Path(__file__).resolve().parent
FINGERPRINT_SCHEMA = "cp-ans-run-fingerprint-1.0"

# SA-rate / GS-rate sensitivity: payload_profile is normally pinned to the
# published two-sa-50 profile; an environment override lets an ablation
# re-run the whole pipeline at a different relay SA rate without touching
# Default ground-station SA link rate in Mbps.
PAYLOAD_PROFILE = os.environ.get("TDRS_PAYLOAD_PROFILE", "two_sa_50_ma15")

SEARCH_EJECTION_CAP = 1
# Base construction is logically defined per task/provider pair, but sending
# every pair through a separate process-pool future repeats provider-static
# setup and IPC.  Small provider-homogeneous batches preserve the exact job
# set while amortizing that overhead.
BASE_TASK_BATCH_SIZE = 8
DEFAULT_ENRICHMENT_PATTERN_CAP = 3
DEFAULT_CATALOGUE_BUDGET_FRACTION = 0.62
# Runtime budget and validation headroom safeguards.
# These are fixed implementation guards and scheduling granularity, not
# search controls: they are not exposed as flags or config entries.  Only
# the paper-declared Optuna search controls remain configurable.
FORMAL_RICH_JOB_CAP = 2000
FORMAL_CERTIFICATE_NODE_LIMIT = 5000
FORMAL_PLAN_SELECTION_TASK_CAP = 200
FORMAL_EJECTION_CAP = 3
FORMAL_RUIN_ITERATIONS = 1
FORMAL_SHIFT_ITERATIONS = 1
FORMAL_EJECTION_ITERATIONS = 1
FORMAL_STAGE2_ITERATIONS = 1_000_000
FORMAL_MAX_FRAGMENTS = 2


def _effective_max_fragments(args) -> int:
    """Positive-segment limit K: CLI override when provided, else the frozen
    FORMAL_MAX_FRAGMENTS. Used by the K-sweep model-parameter experiment."""
    return int(args.max_fragments) if args.max_fragments else int(FORMAL_MAX_FRAGMENTS)


def _ruin_scales(task_count: int) -> tuple[int, ...]:
    """Return scenario-agnostic ruin sizes derived only from problem scale."""
    return tuple(sorted({
        max(4, min(64, round(int(task_count) / divisor)))
        for divisor in (32, 16, 8)
    }))


def _catalogue_budget_s(max_runtime_s: float, fraction: float) -> float:
    """Return the declared Stage-I catalogue budget."""
    if not 0.0 < float(fraction) < 1.0:
        raise ValueError("catalogue budget fraction must lie in (0, 1)")
    return float(fraction) * float(max_runtime_s)


def _adaptive_catalogue_phase_budgets(
    available_s: float,
    *,
    base_jobs: int,
    split_tasks: int,
    rich_jobs: int,
) -> dict[str, float]:
    """Allocate Stage-I time from the realized problem workload.

    Every active phase receives a minimum share; the remaining budget follows
    the square root of its logical workload so large scenes receive more work
    without allowing one phase to starve all later phases. Unused time is
    work-conserving because phase cutoffs are cumulative.
    """
    available = max(0.0, float(available_s))
    work = {
        "base": max(0, int(base_jobs)),
        "split": max(0, int(split_tasks)),
        "rich": max(0, int(rich_jobs)),
    }
    active = [name for name, amount in work.items() if amount > 0]
    if not active or available <= 0.0:
        return {name: 0.0 for name in work}
    minimum_share = {"base": 0.40, "split": 0.12, "rich": 0.20}
    shares = {
        name: (minimum_share[name] if name in active else 0.0)
        for name in work
    }
    floor_total = sum(shares.values())
    if floor_total > 1.0:
        shares = {name: share / floor_total for name, share in shares.items()}
    else:
        residual = 1.0 - floor_total
        scale = sum(math.sqrt(work[name]) for name in active)
        for name in active:
            shares[name] += residual * math.sqrt(work[name]) / scale
    return {name: available * shares[name] for name in work}


def _file_sha256(path: Path) -> str | None:
    if not path or not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _git_provenance() -> dict:
    def run(*arguments):
        return subprocess.run(
            ("git", *arguments), cwd=CODE_ROOT.parent,
            check=False, capture_output=True, text=True,
        )

    revision = run("rev-parse", "HEAD")
    status = run("status", "--porcelain")
    return {
        "commit": revision.stdout.strip() if revision.returncode == 0 else None,
        "dirty": bool(status.stdout.strip()) if status.returncode == 0 else None,
    }


def _run_fingerprint(args, *, task_path, ground_path) -> dict:
    access_path = CODE_ROOT / "data/access_windows_seconds.csv"
    seed_root = (
        Path(args.input_root) / "scenarios" / args.scenario
        / f"seed_{args.input_seed}"
    )
    provider_plan_path = getattr(args, "provider_plan_artifact", None)
    arguments = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in sorted(vars(args).items())
        # The path remains in the command/provenance payload, but it is not
        # part of the reusable identity.  The content SHA below is the sole
        # shared-plan identity used by the driver gate.
        if key != "provider_plan_artifact"
    }
    return {
        "schema": FINGERPRINT_SCHEMA,
        "cpu_placement": "single_core" if len(os.sched_getaffinity(0)) == 1 else "shared_affinity",
        "cpu_affinity": sorted(os.sched_getaffinity(0)),
        "git": _git_provenance(),
        "command": [sys.executable, *sys.argv],
        "arguments": arguments,
        "provider_plan_artifact_sha256": _file_sha256(provider_plan_path),
        "fixed_provider_assignment_sha256": _file_sha256(
            getattr(args, "fixed_provider_assignment", None)
        ),
        "inputs_sha256": {
            "tasks": _file_sha256(task_path),
            "access_windows": _file_sha256(access_path),
            "ground_windows": _file_sha256(ground_path),
            "manifest": _file_sha256(seed_root / "manifest.json"),
            "relay_candidates": _file_sha256(seed_root / "relay_candidates.csv"),
        },
        "payload_profile": PAYLOAD_PROFILE,
        "ground_sa_rate_mbps": float(
            os.environ.get("TDRS_GS_SA_RATE_MBPS", "50.0")
        ),
        "python": platform.python_version(),
        "algorithm_solver": "none",
    }


def _load_fixed_provider_assignments(
    path: Path | None,
    *,
    task_ids: set[str],
    provider_ids: set[str],
) -> dict[str, str] | None:
    """Load and validate a frozen task-to-provider association map."""
    if path is None:
        return None
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"invalid fixed-provider assignment artifact {path}: {exc}") from exc
    mapping = document.get("task_to_provider") if isinstance(document, dict) else None
    if not isinstance(mapping, dict):
        raise ValueError(f"fixed-provider artifact lacks task_to_provider: {path}")
    normalized = {str(task_id): str(provider) for task_id, provider in mapping.items()}
    missing = sorted(task_ids.difference(normalized))
    extra = sorted(set(normalized).difference(task_ids))
    invalid = sorted({provider for provider in normalized.values() if provider not in provider_ids})
    if missing or extra or invalid:
        raise ValueError(
            "fixed-provider assignment does not match the global instance: "
            f"missing={missing[:3]} extra={extra[:3]} invalid_providers={invalid}"
        )
    return normalized


def _prefix(relay_id: str, key: tuple) -> tuple:
    return key if key and key[0] == "terminal" else ("relay", relay_id, *key)


def _catalogue_fingerprint(columns, *, restored=False) -> str:
    """Hash the semantic catalogue independently of collection order."""
    records = []
    service_fields = {cls: tuple(f.name for f in fields(cls))
                      for cls in (VolumeService, ContinuousService)} if restored else {}
    for column in columns:
        services = []
        for service in (
            *column.solution.volume_services,
            *column.solution.continuous_services,
        ):
            services.append({
                "kind": type(service).__name__,
                "fields": ({name: getattr(service, name) for name in service_fields[type(service)]}
                           if type(service) in service_fields else asdict(service)),
            })
        services.sort(
            key=lambda item: json.dumps(item, sort_keys=True, separators=(",", ":"))
        )
        loads = sorted(
            (repr(key), float(value)) for key, value in column.loads.items()
        )
        records.append({
            "task_id": column.task_id,
            "plan_id": column.plan_id,
            "services": services,
            "loads": loads,
        })
    if restored:
        # Reuse each canonical record encoding for sorting and the final list.
        encoded_records = sorted(json.dumps(item, sort_keys=True, separators=(",", ":"),
                                             ensure_ascii=True) for item in records)
        encoded = ("[" + ",".join(encoded_records) + "]").encode("utf-8")
    else:
        records.sort(
            key=lambda item: json.dumps(item, sort_keys=True, separators=(",", ":"))
        )
        encoded = json.dumps(
            records, sort_keys=True, separators=(",", ":"), ensure_ascii=True
        ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _selection_fingerprint(selected) -> str:
    encoded = json.dumps(
        sorted(int(index) for index in selected), separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _solution_from_payload(payload: dict) -> V4Solution:
    def records(cls, rows):
        names = {item.name for item in fields(cls)}
        return tuple(
            cls(**{key: value for key, value in row.items() if key in names})
            for row in rows
        )

    return V4Solution(
        configurations=records(ConfigAssignment, payload.get("configurations", [])),
        volume_services=records(VolumeService, payload.get("volume_services", [])),
        continuous_services=records(
            ContinuousService, payload.get("continuous_services", [])
        ),
        completed_tasks=set(payload.get("completed_tasks", [])),
        metadata=payload.get("metadata", {}),
    )


def _stage1_column_payload(column: PlanColumn) -> dict:
    return {
        "plan_id": column.plan_id,
        "task_id": column.task_id,
        "solution": {
            "configurations": [],
            "volume_services": [asdict(item) for item in column.solution.volume_services],
            "continuous_services": [
                asdict(item) for item in column.solution.continuous_services
            ],
            "completed_tasks": sorted(column.solution.completed_tasks),
            "metadata": dict(column.solution.metadata or {}),
        },
        "loads": [[list(key), float(value)] for key, value in column.loads.items()],
    }


def _write_stage1_artifact(
    path: Path,
    *,
    args,
    columns,
    capacities,
    selected,
    objective,
    catalogue_fingerprint: str,
    stage_times: dict,
    exact_atomic_count: int,
    provider_plan_artifact_sha256: str | None,
    stage1_elapsed_s: float | None = None,
    total_task_weight: float | None = None,
    initial_full_model_feasible: bool = False,
    input_fingerprint: dict | None = None,
) -> None:
    if stage1_elapsed_s is None:
        stage1_elapsed_s = float(time.monotonic() - stage_times["run_started_monotonic"])
    initial_selected_fingerprint = _selection_fingerprint(selected)
    payload = {
        "schema": "cp-ans-stage1-artifact-1.0",
        "scenario": args.scenario,
        "input_seed": int(args.input_seed),
        "run_seed": int(args.run_seed),
        "task_count": int(args.task_count),
        "method_budget_s": float(args.max_runtime_s),
        "max_fragments": _effective_max_fragments(args),
        "provider_plan_artifact_sha256": provider_plan_artifact_sha256,
        "catalogue_fingerprint": catalogue_fingerprint,
        "column_count": len(columns),
        "columns": [_stage1_column_payload(column) for column in columns],
        "capacities": [[list(key), float(value)] for key, value in capacities.items()],
        "selected": [int(index) for index in selected],
        "initial_selected_fingerprint": initial_selected_fingerprint,
        "initial_objective": float(objective),
        "initial_selected_count": len(selected),
        "total_task_weight": total_task_weight,
        "initial_full_model_feasible": initial_full_model_feasible,
        "input_fingerprint": input_fingerprint,
        "construction_parameters": {name: getattr(args, name) for name in
            ("base_job_cap", "rich_task_cap", "columns_per_task", "catalogue_cap",
             "placements", "rich_selection_strategy", "m2_deterministic_rich")},
        "variant_parameters": {"access_resources": getattr(args, "access_resources", "full"),
                               "disabled_initial_ranking": getattr(args, "disable_initial_ranking", None)},
        "exact_atomic_resource_count": int(exact_atomic_count),
        "stage1_elapsed_s": stage1_elapsed_s,
        "stage_times": {
            key: value for key, value in stage_times.items()
            if key != "run_started_monotonic"
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    encoded = json.dumps(payload)
    if path.suffix == ".gz":
        with gzip.open(path, "wt", encoding="utf-8") as handle:
            handle.write(encoded)
    else:
        path.write_text(encoded, encoding="utf-8")
    metadata = {
        key: payload[key]
        for key in (
            "schema", "scenario", "input_seed", "run_seed", "task_count",
            "method_budget_s",
            "max_fragments", "provider_plan_artifact_sha256",
            "catalogue_fingerprint", "column_count",
            "initial_selected_fingerprint", "initial_objective",
            "initial_selected_count", "total_task_weight", "initial_full_model_feasible",
            "construction_parameters",
            "variant_parameters",
            "input_fingerprint",
            "exact_atomic_resource_count", "stage1_elapsed_s",
        )
    }
    path.with_name(path.name + ".meta.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )


def _load_stage1_artifact(path: Path) -> dict:
    if path.suffix == ".gz":
        with gzip.open(path, "rt", encoding="utf-8") as handle:
            payload = json.load(handle)
    else:
        payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != "cp-ans-stage1-artifact-1.0":
        raise ValueError(f"unsupported Stage-I artifact schema: {path}")
    columns = []
    for item in payload["columns"]:
        columns.append(
            PlanColumn(
                str(item["plan_id"]),
                str(item["task_id"]),
                _solution_from_payload(item["solution"]),
                {tuple(key): float(value) for key, value in item["loads"]},
            )
        )
    capacities = {
        tuple(key): float(value) for key, value in payload["capacities"]
    }
    if len(columns) != int(payload["column_count"]):
        raise ValueError(f"Stage-I artifact column count mismatch: {path}")
    if any(index < 0 or index >= len(columns) for index in payload["selected"]):
        raise ValueError(f"Stage-I artifact selected index out of range: {path}")
    return {
        **payload,
        "columns": tuple(columns),
        "capacities": capacities,
        "selected": tuple(int(index) for index in payload["selected"]),
    }


def _task_coverage_job_order(
    jobs, *, scores, task_priority, provider_priority
):
    """Order provider jobs in rounds so the first round covers every task."""
    by_task = defaultdict(list)
    for provider, task_id in jobs:
        by_task[task_id].append((provider, task_id))
    for task_id, alternatives in by_task.items():
        alternatives.sort(key=lambda item: (
            -float(scores.get(item, 0.0)),
            provider_priority[item[0]],
        ))
    ordered = []
    max_alternatives = max((len(items) for items in by_task.values()), default=0)
    task_ids = sorted(by_task, key=lambda task_id: task_priority[task_id])
    for alternative_index in range(max_alternatives):
        for task_id in task_ids:
            alternatives = by_task[task_id]
            if alternative_index < len(alternatives):
                ordered.append(alternatives[alternative_index])
    return ordered


def _bounded_task_pool(
    task_jobs, *, max_workers, deadline, initializer, initargs, worker_fn=None,
    job_weight_fn=None,
):
    """Collect provider/task jobs without an unbounded ``executor.map``.

    ``ProcessPoolExecutor.map`` submits the whole job list and its context
    manager waits for every submitted child during shutdown.  That defeats an
    end-to-end deadline on large scenes.  This collector keeps only a small
    in-flight window, returns completed jobs as they arrive, and terminates
    remaining workers once the deadline is reached.
    """
    task_jobs = tuple(task_jobs)
    worker_fn = worker_fn or _provider_task_columns
    job_weight_fn = job_weight_fn or (lambda _job: 1)
    worker_count = max(1, int(max_workers))
    requested = sum(int(job_weight_fn(job)) for job in task_jobs)

    # A one-worker experiment is the formal fair-comparison protocol.  Going
    # through ProcessPoolExecutor in that case adds process startup, pickling,
    # pipe copies, and duplicated cache warm-up without providing parallelism.
    # Execute the identical initializer/job functions in-process instead.
    if worker_count == 1:
        initializer(*initargs)
        results = []
        submitted = completed = failed = 0
        failure_examples = []
        physical_submitted = physical_completed = 0
        for job in task_jobs:
            if time.monotonic() >= deadline:
                break
            weight = int(job_weight_fn(job))
            submitted += weight
            physical_submitted += 1
            try:
                results.append(worker_fn(job))
            except Exception as exc:
                failed += weight
                if len(failure_examples) < 8:
                    failure_examples.append({
                        "job": repr(job),
                        "type": type(exc).__name__,
                        "message": str(exc)[:500],
                    })
            completed += weight
            physical_completed += 1
        expired = time.monotonic() >= deadline
        results.sort(key=lambda item: tuple(str(value) for value in item[:2]))
        return results, {
            "requested": requested,
            "submitted": submitted,
            "completed": completed,
            "cancelled": 0,
            "failed": failed,
            "failure_examples": failure_examples,
            "expired": expired,
            "complete": completed == requested and failed == 0,
            "execution_mode": "in_process_single_worker",
            "physical_requested": len(task_jobs),
            "physical_submitted": physical_submitted,
            "physical_completed": physical_completed,
            "physical_cancelled": 0,
        }

    jobs = iter(task_jobs)
    executor = ProcessPoolExecutor(
        max_workers=worker_count,
        mp_context=mp.get_context("fork"),
        initializer=initializer,
        initargs=initargs,
    )
    inflight = {}
    submitted = completed = cancelled = failed = 0
    physical_submitted = physical_completed = physical_cancelled = 0
    failure_examples = []
    max_inflight = max(1, 2 * worker_count)

    def submit_more():
        nonlocal submitted, physical_submitted
        while len(inflight) < max_inflight and time.monotonic() < deadline:
            try:
                job = next(jobs)
            except StopIteration:
                break
            future = executor.submit(worker_fn, job)
            inflight[future] = job
            submitted += int(job_weight_fn(job))
            physical_submitted += 1

    submit_more()
    results = []
    try:
        while inflight:
            remaining = max(0.0, deadline - time.monotonic())
            if remaining <= 0.0:
                break
            done, _ = wait(
                tuple(inflight),
                timeout=remaining,
                return_when=FIRST_COMPLETED,
            )
            if not done:
                break
            for future in done:
                job = inflight.pop(future, None)
                physical_completed += 1
                weight = int(job_weight_fn(job))
                completed += weight
                try:
                    results.append(future.result())
                except Exception as exc:
                    # A failed candidate job is not a valid column; record it
                    # in telemetry while allowing other jobs to continue.
                    failed += weight
                    if len(failure_examples) < 8:
                        failure_examples.append({
                            "job": repr(job),
                            "type": type(exc).__name__,
                            "message": str(exc)[:500],
                        })
                    continue
            submit_more()
    finally:
        for future in inflight:
            if future.cancel():
                cancelled += int(job_weight_fn(inflight[future]))
                physical_cancelled += 1
        expired = time.monotonic() >= deadline
        processes = tuple(getattr(executor, "_processes", {}).values())
        if expired:
            # ``shutdown(wait=False)`` alone leaves currently running workers
            # alive.  Terminate and reap them at the hard cutoff; otherwise a
            # following catalogue phase can overlap with this pool and double
            # the per-cell resident-memory peak.
            for process in processes:
                if process.is_alive():
                    process.terminate()
            for process in processes:
                process.join(timeout=5.0)
                if process.is_alive():
                    process.kill()
                    process.join()
        # A completed pool must also be fully reaped before the next pool is
        # created.  Python refcount writes break copy-on-write sharing in these
        # workers, so even a brief overlap is material on 8-cell sweeps.
        executor.shutdown(wait=True, cancel_futures=True)
    results.sort(key=lambda item: tuple(str(value) for value in item[:2]))
    return results, {
        "requested": requested,
        "submitted": submitted,
        "completed": completed,
        "cancelled": cancelled,
        "failed": failed,
        "failure_examples": failure_examples,
        "expired": expired,
        "complete": completed == requested and failed == 0,
        "execution_mode": "bounded_process_pool",
        "physical_requested": len(task_jobs),
        "physical_submitted": physical_submitted,
        "physical_completed": physical_completed,
        "physical_cancelled": physical_cancelled,
    }


def _batch_provider_task_jobs(task_jobs, batch_size=BASE_TASK_BATCH_SIZE):
    """Group a fixed logical job set without changing its membership.

    Batches are provider-homogeneous so one worker invocation can reuse the
    provider plan, configuration lookup, event ordering, and validation cache.
    Ordering by the first original position retains the task-coverage frontier
    used by non-deterministic deadline-bounded runs.
    """
    by_provider = defaultdict(list)
    for position, (provider, task_id) in enumerate(task_jobs):
        by_provider[provider].append((position, task_id))
    batches = []
    size = max(1, int(batch_size))
    for provider, items in by_provider.items():
        for offset in range(0, len(items), size):
            chunk = items[offset:offset + size]
            batches.append((chunk[0][0], provider, tuple(task for _, task in chunk)))
    batches.sort(key=lambda item: item[0])
    return tuple((provider, task_ids) for _, provider, task_ids in batches)


def _global_capacities(local_instances, plans):
    capacities = {}
    for relay_id, instance in local_instances.items():
        for key, amount in _dynamic_capacities(instance, plans[relay_id]).items():
            key = _prefix(relay_id, key)
            capacities[key] = amount if key not in capacities else max(capacities[key], amount)
    return capacities


def _optimistic_provider_upper_bound(local_instance, task, plan, max_fragments):
    """Cheap, sharing-free upper bound for one task/provider pair.

    The bound groups event intersections by original route/window and uses the
    best compatible block under the frozen provider plan.  It intentionally
    ignores terminal/resource conflicts, so pruning is safe: a pair is skipped
    only when even this optimistic envelope cannot complete the task.
    """
    config_by_id = {
        config.config_id: config
        for library in local_instance.configurations.values()
        for config in library
    }
    grouped = defaultdict(float)
    for event, window in indexed_task_windows(local_instance, task):
        config = config_by_id.get(plan.get(event.event_id))
        if config is None:
            continue
        rates = [
            block.rate_mbps * window.rate_factor
            for block in config.service_blocks
            if task_block_compatible(task, config, block)
            and block.rate_mbps * window.rate_factor + EPS
            >= task.minimum_rate_mbps
        ]
        if not rates:
            continue
        amount = max(0.0, window.end_s - window.start_s)
        if task.kind == "volume":
            grouped[window.route_id] += amount * max(rates)
        else:
            grouped[window.route_id] += amount
    if task.kind == "volume":
        return sum(sorted(grouped.values(), reverse=True)[: max(1, int(max_fragments))])
    return max(grouped.values(), default=0.0)


def _shared_aware_provider_upper_bound(
    local_instance,
    provider,
    task,
    plan,
    max_fragments,
    committed,
    endpoints,
):
    """Shared-aware upper bound: service the frozen plan can still deliver for
    one task/provider pair after subtracting its committed exact loads.

    Mirrors ``_optimistic_provider_upper_bound`` (same route grouping, fragment
    cap, and demand normalization) but every candidate window is intersected
    with the endpoint-refined atom grid that carries the frozen plan's committed
    loads.  The achievable rate in a window is the best compatible block rate
    scaled by the minimum residual-capacity ratio across aggregate rate,
    frequency, code, beam, correlator and interference, taken over all atoms the
    window spans; a window whose user terminal or dedicated MA/SA cell is
    already committed contributes nothing.  This is the residual-capacity
    "easy to complete" signal the sharing-free optimistic bound cannot provide.
    """
    config_by_id = {
        config.config_id: config
        for library in local_instance.configurations.values()
        for config in library
    }
    terminal = (task.user_id.strip() if task.user_id else "") or task.task_id
    n_atoms = max(0, len(endpoints) - 1)
    if n_atoms == 0:
        return _optimistic_provider_upper_bound(
            local_instance, task, plan, max_fragments
        )

    def atom_overlap(start_s, end_s):
        # ``lo`` uses bisect_right so a start landing exactly on a boundary
        # picks the atom beginning there; ``hi`` uses bisect_left so an end
        # landing exactly on a boundary picks the atom ending there instead of
        # the non-overlapping atom to its right.
        lo = max(0, bisect_right(endpoints, float(start_s)) - 1)
        hi = min(n_atoms - 1, bisect_left(endpoints, float(end_s)) - 1)
        return range(lo, hi + 1) if hi >= lo else ()

    grouped = defaultdict(float)
    for event, window in indexed_task_windows(local_instance, task):
        config = config_by_id.get(plan.get(event.event_id))
        if config is None:
            continue
        atoms = atom_overlap(window.start_s, window.end_s)
        if not atoms:
            continue
        # Terminal exclusivity: one beam per user terminal.  If the frozen plan
        # already commits this terminal in any atom of the window, the window is
        # unusable regardless of provider-side capacity.
        if any(
            committed.get(("exact_terminal", terminal, atom), 0.0) >= 1.0 - EPS
            for atom in atoms
        ):
            continue
        best_amount = 0.0
        for block in config.service_blocks:
            if not task_block_compatible(task, config, block):
                continue
            block_rate = block.rate_mbps * window.rate_factor
            if block_rate + EPS < task.minimum_rate_mbps:
                continue
            if (block.access_type or "MA").upper() == "SA":
                if any(
                    committed.get(
                        ("exact_sa", provider, block.block_id, atom), 0.0
                    ) >= 1.0 - EPS
                    for atom in atoms
                ):
                    continue
                achievable = block_rate
            else:
                if block.code_slot is not None and any(
                    committed.get(
                        (
                            "exact_block",
                            provider,
                            block.frequency_slice,
                            block.code_slot,
                            atom,
                        ),
                        0.0,
                    ) >= 1.0 - EPS
                    for atom in atoms
                ):
                    continue
                ratio = 1.0
                for atom in atoms:
                    agg_res = max(
                        0.0,
                        float(config.aggregate_rate_mbps)
                        - committed.get(("exact_aggregate", provider, atom), 0.0),
                    )
                    atom_ratio = agg_res / max(block_rate, EPS)
                    freq_res = max(
                        0.0,
                        float(config.frequency_capacities.get(block.frequency_slice, 0.0))
                        - committed.get(
                            ("exact_frequency", provider, block.frequency_slice, atom), 0.0
                        ),
                    )
                    if block.frequency_load > 0:
                        atom_ratio = min(atom_ratio, freq_res / block.frequency_load)
                    if block.code_slot is not None and block.code_load > 0:
                        code_res = max(
                            0.0,
                            float(config.code_capacities.get(block.code_slot, 0.0))
                            - committed.get(
                                ("exact_code", provider, block.code_slot, atom), 0.0
                            ),
                        )
                        atom_ratio = min(atom_ratio, code_res / block.code_load)
                    beam_res = max(
                        0.0,
                        float(config.max_beams)
                        - committed.get(("exact_beam", provider, atom), 0.0),
                    )
                    if block.beam_load > 0:
                        atom_ratio = min(atom_ratio, beam_res / block.beam_load)
                    corr_res = max(
                        0.0,
                        float(config.max_correlators)
                        - committed.get(("exact_correlator", provider, atom), 0.0),
                    )
                    if block.correlator_load > 0:
                        atom_ratio = min(atom_ratio, corr_res / block.correlator_load)
                    if block.interference_group and block.interference_load > 0:
                        ifr_res = max(
                            0.0,
                            float(
                                config.interference_capacities.get(
                                    block.interference_group, 0.0
                                )
                            )
                            - committed.get(
                                (
                                    "exact_interference",
                                    provider,
                                    block.interference_group,
                                    atom,
                                ),
                                0.0,
                            ),
                        )
                        atom_ratio = min(atom_ratio, ifr_res / block.interference_load)
                    ratio = min(ratio, atom_ratio)
                if ratio <= EPS:
                    continue
                achievable = block_rate * min(1.0, ratio)
            amount = max(0.0, window.end_s - window.start_s)
            if task.kind == "volume":
                best_amount = max(best_amount, amount * achievable)
            else:
                if achievable >= task.minimum_rate_mbps - EPS:
                    best_amount = max(best_amount, amount)
        if best_amount <= 0.0:
            continue
        grouped[window.route_id] += best_amount
    if task.kind == "volume":
        return sum(sorted(grouped.values(), reverse=True)[: max(1, int(max_fragments))])
    return max(grouped.values(), default=0.0)


def _cap_catalogue_columns(columns, *, task_cap: int) -> list:
    """Bound the frozen pool per task before expensive exact indexing.

    Rich/split generation can legitimately return many strict columns for one
    task.  Keeping all of them makes the endpoint-refined index and subsequent
    packing superlinear without improving the incumbent proportionally.  Keep
    a deterministic, source-diverse frontier: rich patterns first, then split
    patterns, then base stream patterns.
    """
    grouped = defaultdict(list)
    for column in columns:
        grouped[column.task_id].append(column)
    kept = []
    priority = {
        "joint-rich": 0,
        # Split patterns carry the multi-window volume completions (including
        # relay-SA across passes).  The source is
        # ``original-two-stage-global-split-pattern``; a literal ``"split:"``
        # prefix never matched it, silently demoting these high-value columns
        # below global-stream under a tight per-task cap.
        "original-two-stage-global-split": 1,
        "direct-volume-sa": 1,
        "direct-continuous-sa": 1,
        "global-stream": 2,
    }
    for task_id in sorted(grouped):
        items = grouped[task_id]
        def rank(column):
            source_rank = min(
                (
                    value
                    for prefix, value in priority.items()
                    if str(column.solution.metadata.get("source", "")).startswith(prefix)
                ),
                default=3,
            )
            footprint = sum(abs(float(value)) for value in column.loads.values())
            return source_rank, footprint, column.plan_id

        items.sort(key=rank)
        limit = max(1, int(task_cap))
        chosen = []
        chosen_ids = set()

        def provider_key(column):
            services = (
                *column.solution.volume_services,
                *column.solution.continuous_services,
            )
            return tuple(sorted({item.antenna_id for item in services}))

        def add(column):
            if len(chosen) >= limit or id(column) in chosen_ids:
                return
            chosen.append(column)
            chosen_ids.add(id(column))

        # A capped joint catalogue must not silently turn into a one-provider
        # catalogue.  Reserve the first slot for each provider (up to the
        # declared cap), then spend remaining slots on source/block/placement
        # diversity and finally the quality ordering.
        providers = defaultdict(list)
        for column in items:
            providers[provider_key(column)].append(column)
        for column in sorted((bucket[0] for bucket in providers.values()), key=rank):
            add(column)

        diversity_heads = {}
        for column in items:
            services = (
                *column.solution.volume_services,
                *column.solution.continuous_services,
            )
            source = str(column.solution.metadata.get("source", "")).split(":", 1)[0]
            placement = column.solution.metadata.get(
                "placement",
                column.solution.metadata.get("direct_sa_placement", "default"),
            )
            blocks = tuple(sorted({item.block_id for item in services}))
            key = (provider_key(column), source, placement, blocks)
            diversity_heads.setdefault(key, column)
        for column in sorted(diversity_heads.values(), key=rank):
            add(column)
        for column in items:
            add(column)
        kept.extend(chosen)
    return kept


def _loads(selected, columns):
    loads = defaultdict(float)
    by_task = {}
    for column_id in selected:
        column = columns[column_id]
        by_task[column.task_id] = column_id
        for key, amount in column.loads.items():
            loads[key] += amount
    return loads, by_task


def _strict_filter_columns(global_instance, columns, *, deadline=None):
    """Keep catalogue columns that were already strictly validated at source.

    Local, split, and rich column builders all materialize and validate before
    returning a column.  Re-materializing and re-validating every column here
    duplicated the dominant cost and could consume the entire run budget.  At
    this boundary we therefore perform only a cheap serialization check; the
    final combined incumbent is still audited by ``_strict_repair_selection``.
    """
    kept = []
    for column in columns:
        if deadline is not None and time.monotonic() >= deadline:
            break
        services = (*column.solution.volume_services, *column.solution.continuous_services)
        if all(
            item.start_s is not None
            and item.end_s is not None
            and item.segment_id
            and item.window_id
            for item in services
        ):
            kept.append(column)
    return kept


def _strict_repair_selection(
    global_instance, plans, columns, selected, weights, *, strict_validation=True, audit=None
):
    """Audit an exact-resource selection without silently changing it.

    Search and validation now share the endpoint-refined resource index.  Any
    selected combination that fails the independent validator is therefore an
    implementation inconsistency, not a schedule to be rescued by an
    unbounded quadratic task-deletion loop.  Return it as failed and require
    zero dropped columns for every publishable run.
    """
    current = list(dict.fromkeys(selected))
    errors = (
        (audit.validate if audit is not None else validate_joint_solution)(
            global_instance,
            _combine_global(global_instance, plans, columns, current),
        )
        if strict_validation else []
    )
    objective = sum(float(weights[columns[index].task_id]) for index in current)
    return tuple(current), objective, (), errors


MODEL_SCOPES = ("full", "rate", "concurrency", "nodyn")


def _scope_allows_resource(key, scope: str) -> bool:
    """Project the full exact resource index onto an ablation scope.

    The service patterns themselves are always generated from the same frozen
    catalogue and the independent validator remains full-model.  Only the
    resource constraints presented to the heuristic selector are projected:
    ``rate`` keeps aggregate MA rate, ``concurrency`` keeps simultaneous MA
    users, and ``nodyn`` removes the explicit preparation-conflict row.
    """
    if scope == "full":
        return True
    kind = key[0] if key else None
    if scope == "nodyn":
        return kind != "exact_ma_preparation_conflict"
    if scope == "rate":
        return kind in {
            "exact_terminal", "exact_sa", "exact_ma_preparation_conflict",
            "exact_aggregate",
        }
    if scope == "concurrency":
        return kind in {
            "exact_terminal", "exact_sa", "exact_ma_preparation_conflict",
            "exact_concurrency",
        }
    raise ValueError(f"unknown model scope {scope!r}")


def _project_model_scope(columns, capacities, scope: str):
    """Return columns/capacities for the declared nominal search model."""
    if scope == "full":
        return columns, capacities
    projected_columns = [
        PlanColumn(
            column.plan_id,
            column.task_id,
            column.solution,
            {
                key: amount
                for key, amount in column.loads.items()
                if _scope_allows_resource(key, scope)
            },
        )
        for column in columns
    ]
    projected_capacities = {
        key: amount
        for key, amount in capacities.items()
        if _scope_allows_resource(key, scope)
    }
    return projected_columns, projected_capacities


def _validation_error_counts(errors) -> dict[str, int]:
    """Classify independent full-model validator errors for result tables."""
    counts = Counter()
    for error in errors:
        text = str(error).lower()
        if "frequency" in text:
            label = "frequency"
        elif "code" in text:
            label = "code"
        elif "interference" in text:
            label = "interference"
        elif "beam" in text or "concurrent" in text:
            label = "beam_concurrency"
        elif "correlator" in text:
            label = "correlator"
        elif "preparation" in text or "dwell" in text or "transition" in text:
            label = "configuration_transition"
        elif "aggregate" in text or "rate" in text:
            label = "aggregate_rate"
        else:
            label = "other"
        counts[label] += 1
    return dict(sorted(counts.items()))


def _full_model_repair_subset(
    global_instance,
    plans,
    columns,
    selected,
    capacities,
    weights,
):
    """Keep a high-value full-model-feasible subset of a relaxed schedule.

    Each catalogue column is already independently strict.  The incremental
    test therefore only needs full exact resource loads plus the sequence
    dependent switching oracle; the final independent validator below remains
    the publication-facing check.
    """
    accepted = []
    loads = defaultdict(float)
    switching_feasible = selection_user_switch_oracle(global_instance, columns)
    for index in sorted(
        selected,
        key=lambda item: (-float(weights[columns[item].task_id]), columns[item].task_id, item),
    ):
        column = columns[index]
        if any(
            loads[key] + amount > float(capacities.get(key, 0.0)) + 1e-8
            for key, amount in column.loads.items()
        ):
            continue
        candidate = tuple((*accepted, index))
        if not switching_feasible(candidate):
            continue
        accepted.append(index)
        for key, amount in column.loads.items():
            loads[key] += amount
    accepted = tuple(accepted)
    objective = sum(float(weights[columns[index].task_id]) for index in accepted)
    return accepted, objective


def _solve_frozen_catalogue_rmp(
    instance,
    plans,
    columns,
    capacities,
    initial_selected,
    weights,
    *,
    time_limit_s,
    output_dir,
    diagnostic_only=True,
):
    """Solve a bounded master selection over one frozen catalogue.

    The additive model retains task uniqueness and every endpoint-refined
    capacity constraint.  A second solve adds lazy no-good cuts whenever a
    candidate incumbent fails the exact user-switching oracle.  The latter
    cuts exclude the infeasible selection and all of its supersets, which is
    valid because adding service episodes cannot repair a switching
    violation.  The caller decides whether the result is diagnostic-only or
    is used as a validated intensification incumbent.
    """
    try:
        import gurobipy as gp
        from gurobipy import GRB
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise RuntimeError("Gurobi is required for the frozen-catalogue RMP") from exc

    task_columns = defaultdict(list)
    resource_columns = defaultdict(list)
    for column_id, column in enumerate(columns):
        task_columns[column.task_id].append(column_id)
        for key, amount in column.loads.items():
            if amount > 0.0:
                resource_columns[key].append((column_id, float(amount)))

    episodes_by_column = tuple(
        service_episodes(
            instance,
            (*column.solution.volume_services, *column.solution.continuous_services),
        )
        for column in columns
    )
    sa_by_resource = defaultdict(list)
    for column_id, episodes in enumerate(episodes_by_column):
        for episode in episodes:
            if episode.access_type == "SA":
                sa_by_resource[(episode.provider, episode.resource)].append(
                    (column_id, episode)
                )
    sa_conflicts = set()
    for rows in sa_by_resource.values():
        for left_pos, (left_id, left) in enumerate(rows):
            for right_id, right in rows[left_pos + 1:]:
                if left_id == right_id:
                    continue
                overlap = (
                    left.start_s < right.end_s - 1e-7
                    and right.start_s < left.end_s - 1e-7
                )
                insufficient_gap = False
                if left.user_id != right.user_id and not overlap:
                    required = max(left.switch_s, right.switch_s)
                    if left.end_s <= right.start_s + 1e-7:
                        insufficient_gap = right.start_s - left.end_s < required - 1e-7
                    elif right.end_s <= left.start_s + 1e-7:
                        insufficient_gap = left.start_s - right.end_s < required - 1e-7
                if overlap or insufficient_gap:
                    sa_conflicts.add(tuple(sorted((left_id, right_id))))

    def build_model(name, *, include_sa_switching=False):
        model = gp.Model(name)
        model.Params.OutputFlag = 1 if diagnostic_only else 0
        model.Params.Threads = 1
        model.Params.MIPGap = 0.0
        variables = model.addVars(len(columns), vtype=GRB.BINARY, name="z")
        model.setObjective(
            gp.quicksum(
                float(weights[columns[column_id].task_id]) * variables[column_id]
                for column_id in range(len(columns))
            ),
            GRB.MAXIMIZE,
        )
        for task_id, indices in task_columns.items():
            model.addConstr(
                gp.quicksum(variables[index] for index in indices) <= 1,
                name=f"task_{len(model.getConstrs())}",
            )
        for key, entries in resource_columns.items():
            capacity = float(capacities[key])
            model.addConstr(
                gp.quicksum(amount * variables[index] for index, amount in entries)
                <= capacity + 1e-8,
                name=f"resource_{len(model.getConstrs())}",
            )
        if include_sa_switching:
            for left_id, right_id in sorted(sa_conflicts):
                model.addConstr(
                    variables[left_id] + variables[right_id] <= 1,
                    name=f"sa_switch_{left_id}_{right_id}",
                )
        initial = set(map(int, initial_selected))
        for column_id in range(len(columns)):
            variables[column_id].Start = 1.0 if column_id in initial else 0.0
        return model, variables

    total_limit = max(1.0, float(time_limit_s))

    def result_payload(model, variables):
        selected = []
        if model.SolCount:
            selected = [
                index for index in range(len(columns))
                if variables[index].X > 0.5
            ]
        return {
            "status_code": int(model.Status),
            "solution_count": int(model.SolCount),
            "objective": float(model.ObjVal) if model.SolCount else None,
            "best_bound": float(model.ObjBound),
            "mip_gap": float(model.MIPGap) if model.SolCount else None,
            "runtime_s": float(model.Runtime),
            "selected_column_count": len(selected),
            "selected": selected,
        }

    additive = None
    if diagnostic_only:
        additive_limit = min(120.0, max(20.0, 0.25 * total_limit))
        additive_model, additive_vars = build_model("frozen_catalogue_additive")
        additive_model.Params.TimeLimit = additive_limit
        additive_model.optimize()
        additive = result_payload(additive_model, additive_vars)
    switching_oracle = selection_user_switch_oracle(instance, columns)
    strict_model, strict_vars = build_model(
        "frozen_catalogue_switching", include_sa_switching=True
    )
    strict_model.Params.TimeLimit = total_limit
    strict_model.Params.LazyConstraints = 1
    callback_stats = {
        "incumbents_checked": 0,
        "lazy_cuts": 0,
        "sa_pair_constraints": len(sa_conflicts),
        "smallest_lazy_core": None,
    }

    def shrink_infeasible_core(selected):
        core = list(selected)
        block = max(1, len(core) // 2)
        while block >= 1 and len(core) > 1:
            removed_one = False
            start = 0
            while start < len(core):
                trial = core[:start] + core[start + block:]
                if trial and not switching_oracle(trial):
                    core = trial
                    removed_one = True
                    start = 0
                else:
                    start += block
            if not removed_one:
                block //= 2
            else:
                block = min(block, max(1, len(core) // 2))
        return tuple(core)

    def switching_callback(model, where):
        if where != GRB.Callback.MIPSOL:
            return
        values = model.cbGetSolution(strict_vars)
        selected = tuple(
            index for index in range(len(columns)) if values[index] > 0.5
        )
        callback_stats["incumbents_checked"] += 1
        if switching_oracle(selected):
            return
        core = shrink_infeasible_core(selected)
        model.cbLazy(
            gp.quicksum(strict_vars[index] for index in core)
            <= len(core) - 1
        )
        callback_stats["lazy_cuts"] += 1
        current_smallest = callback_stats["smallest_lazy_core"]
        callback_stats["smallest_lazy_core"] = (
            len(core) if current_smallest is None else min(current_smallest, len(core))
        )

    strict_model.optimize(switching_callback)
    strict = result_payload(strict_model, strict_vars)
    strict_selected = tuple(strict.pop("selected"))
    if additive is not None:
        additive.pop("selected", None)
    strict_solution = _combine_global(instance, plans, columns, strict_selected)
    strict_errors = validate_joint_solution(instance, strict_solution)
    report = {
        "schema": "cp-ans-frozen-catalogue-rmp-1.0",
        "diagnostic_only": bool(diagnostic_only),
        "catalogue_fingerprint": _catalogue_fingerprint(columns),
        "column_count": len(columns),
        "task_count": len(instance.tasks),
        "initial_objective": sum(
            float(weights[columns[index].task_id]) for index in initial_selected
        ),
        "time_limit_s": total_limit,
        "additive_rmp": additive,
        "switching_rmp": {
            **strict,
            **callback_stats,
            "strict_validation_errors": strict_errors,
            "strictly_feasible": bool(strict_selected and not strict_errors),
        },
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    report_name = (
        "rmp_diagnostic.json" if diagnostic_only else "rmp_intensification.json"
    )
    (output_dir / report_name).write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    if diagnostic_only and strict_selected and not strict_errors:
        payload = {
            "configurations": [asdict(item) for item in strict_solution.configurations],
            "volume_services": [asdict(item) for item in strict_solution.volume_services],
            "continuous_services": [
                asdict(item) for item in strict_solution.continuous_services
            ],
            "completed_tasks": sorted(strict_solution.completed_tasks),
            "metadata": {
                **dict(strict_solution.metadata or {}),
                "diagnostic": "frozen_catalogue_switching_rmp",
            },
        }
        (output_dir / "rmp_solution.json").write_text(
            json.dumps(payload, indent=2), encoding="utf-8"
        )
    return report, strict_selected


def _reselect(
    instance,
    columns,
    capacities,
    seed,
    ruin_iterations,
    *,
    neighborhood_size=16,
    deadline=None,
    shift_iterations=40,
    selection_feasible=None,
    search_ejection_cap=SEARCH_EJECTION_CAP,
    ejection_iterations=30,
    initial_selected=None,
    ablated: frozenset[str] = frozenset(),
    pair_conflicts=None,
):
    """Apply one bounded catalogue-neighborhood cycle.

    When ``initial_selected`` is absent, the cycle starts from a fresh greedy
    packing for the legacy one-pass protocol.  The fixed-work Stage-II outer
    loop supplies its current incumbent so every cycle continues from the
    schedule produced by the preceding iteration.
    """
    if deadline is not None and time.monotonic() >= deadline:
        return tuple(), 0.0, {
            "ejection_accepted": 0,
            "ejection_evaluated": 0,
            "shift_accepted": 0,
            "shift_evaluated": 0,
            "deadline_hit": True,
        }
    if initial_selected is None:
        selected, objective, _orders = _greedy_select(
            instance,
            columns,
            capacities,
            seed,
            selection_feasible=selection_feasible,
        )
    else:
        selected = tuple(sorted(map(int, initial_selected)))
        task_weights = {
            task.task_id: float(task.weight) for task in instance.tasks
        }
        objective = sum(
            task_weights[columns[column_id].task_id]
            for column_id in selected
        )
    if deadline is not None and time.monotonic() >= deadline:
        return tuple(selected), objective, {
            "ejection_accepted": 0,
            "ejection_evaluated": 0,
            "shift_accepted": 0,
            "shift_evaluated": 0,
            "deadline_hit": True,
        }
    ejection_accepted = ejection_evaluated = 0
    if ejection_iterations > 0 and "ejection" not in ablated:
        selected, objective, ejection_accepted, ejection_evaluated = (
            _ejection_search(
                instance,
                columns,
                capacities,
                selected,
                max_ejections=max(1, int(search_ejection_cap)),
                conflict_cap=neighborhood_size,
                max_iterations=ejection_iterations,
                deadline=deadline,
                selection_feasible=selection_feasible,
                pair_conflicts=pair_conflicts,
            )
        )
    if ruin_iterations > 0 and "ruin" not in ablated:
        for ruin_size in sorted({
            max(4, min(64, round(len(instance.tasks) / divisor)))
            for divisor in (32, 16, 8)
        }):
            if deadline is not None and time.monotonic() >= deadline:
                break
            candidate, candidate_objective, _accepted = _ruin_recreate(
                instance, columns, capacities, selected,
                iterations=ruin_iterations, ruin_size=ruin_size, seed=seed,
                deadline=deadline,
                selection_feasible=selection_feasible,
            )
            if (
                candidate_objective > objective + 1e-9
                or (
                    abs(candidate_objective - objective) <= 1e-9
                    and len(candidate) > len(selected)
                )
            ):
                selected, objective = candidate, candidate_objective
    # Conflict-core shift as a final polish: re-slot a blocking column onto an
    # alternative strict catalogue column of the same task (different time
    # placement / completion pattern) so an insertion admits a new task without
    # ejecting the blocker.  It runs after ruin--recreate so each outer
    # iteration has a fixed, deterministic neighborhood order.
    shift_accepted = 0
    shift_evaluated = 0
    if shift_iterations > 0 and "shift" not in ablated and (
        deadline is None or time.monotonic() < deadline
    ):
        selected, objective, shift_accepted, shift_evaluated = _alternative_shift_search(
            instance, columns, capacities, selected,
            conflict_cap=neighborhood_size,
            max_iterations=shift_iterations,
            deadline=deadline,
            selection_feasible=selection_feasible,
            pair_conflicts=pair_conflicts,
        )
    return tuple(selected), objective, {
        "ejection_accepted": ejection_accepted,
        "ejection_evaluated": ejection_evaluated,
        "shift_accepted": shift_accepted,
        "shift_evaluated": shift_evaluated,
        "deadline_hit": deadline is not None and time.monotonic() >= deadline,
    }


def _shared_baseline_search(method, instance, columns, capacities, selected,
                            seed, deadline, *, selection_feasible, parameters):
    from baselines.shared_catalogue import SharedCatalogueAdapter
    from baselines.model_native_ga import run_model_native_ga
    from baselines.model_native_alns import run_model_native_alns

    adapter = SharedCatalogueAdapter(instance.tasks, columns, capacities, selection_feasible, instance=instance)
    initial_ids = adapter.initial_candidate_ids(selected)
    initial_objective = sum(adapter.weights[columns[i].task_id] for i in selected)
    remaining = max(0.0, deadline - time.monotonic())
    if remaining <= 0:
        return tuple(selected), initial_objective, {
            "initial_objective": initial_objective, "initial_candidate_ids": initial_ids,
            "stopped_by": "budget_exhausted_before_search",
            "convergence": [{"elapsed_s": 0.0, "objective": initial_objective, "event": "initial"},
                            {"elapsed_s": 0.0, "objective": initial_objective, "event": "final"}]}
    policy_started = time.monotonic()
    try:
        if method == "ga":
            result = run_model_native_ga(instance.tasks, adapter, seed=seed, deadline_s=remaining,
                                         initial_candidate_ids=initial_ids, **parameters)
        elif method == "alns":
            result = run_model_native_alns(instance.tasks, adapter, seed=seed,
                deadline_s=time.perf_counter() + remaining, initial_candidate_ids=initial_ids, **parameters)
        elif method == "gu_tfh_ialns":
            from baselines.gu_tfh_ialns import run_tfh_ialns
            result = run_tfh_ialns(instance.tasks, adapter, seed=seed,
                deadline_s=time.perf_counter() + remaining, initial_candidate_ids=initial_ids, parameters=parameters)
        elif method == "wang_vns":
            from baselines.wang_vns import run_wang_vns
            result = run_wang_vns(instance.tasks, adapter, seed=seed,
                deadline_s=time.perf_counter() + remaining, initial_candidate_ids=initial_ids, parameters=parameters)
        else:
            raise ValueError(f"unsupported shared search policy: {method}")
    except TimeoutError:
        return tuple(selected), initial_objective, {
            "initial_objective": initial_objective, "initial_candidate_ids": initial_ids,
            "stopped_by": "budget_exhausted_during_initialization",
            "convergence": [{"elapsed_s": 0.0, "objective": initial_objective, "event": "initial"},
                            {"elapsed_s": time.monotonic() - policy_started, "objective": initial_objective, "event": "final"}]}
    if abs(result.stats["initial_objective"] - initial_objective) > 1e-8:
        raise ValueError("shared baseline changed the supplied initial objective")
    return adapter.selected_indices(result.selected_patterns), result.objective, dict(result.stats)


def _adaptive_reselect(
    instance,
    columns,
    capacities,
    seed,
    *,
    neighborhood_size=16,
    deadline=None,
    selection_feasible=None,
    search_ejection_cap=SEARCH_EJECTION_CAP,
    ejection_enabled=True,
    ruin_enabled=True,
    shift_enabled=True,
    initial_selected=(),
    ejection_batch=2,
    ruin_batch=8,
    shift_batch=2,
    ducb_discount=0.80,
    ducb_exploration=0.50,
    time_slice_s=5.0,
    max_batches=None,
    pair_conflicts=None,
    task_gain_reward=False,
    only_arm=None,
    target_objective=None,
    selection_rule="ducb",
):
    """Allocate Stage-II micro-batches with discounted UCB (D-UCB).

    The active arms are single-pattern ejection, alternative-pattern shift,
    and up to three distinct ruin--recreate scales.  Every active arm is pulled once before
    the standard discounted empirical reward and discounted effective pull
    count determine its upper-confidence index.  Rewards are time-normalised
    and clipped to [0, 1].  Individual calls are time-sliced so an expensive
    arm cannot monopolise the remaining budget.
    """
    if selection_rule not in {"ducb", "cycle"}:
        raise ValueError("neighborhood selection must be ducb or cycle")
    selected = tuple(sorted(map(int, initial_selected)))
    controller_started = time.monotonic()
    controller_budget_s = (
        max(float(deadline) - controller_started, 1e-9)
        if deadline is not None else None
    )
    task_weights = {
        task.task_id: float(task.weight) for task in instance.tasks
    }
    reward_weight_scale = max(task_weights.values(), default=1.0)
    if not task_gain_reward:
        reward_weight_scale *= max(
            int(ejection_batch), int(ruin_batch), int(shift_batch)
        )

    def selection_objective(column_ids):
        return sum(
            task_weights[columns[column_id].task_id]
            for column_id in column_ids
        )

    objective = selection_objective(selected)
    convergence = [{"elapsed_s": 0.0, "objective": objective, "event": "initial"}]
    if target_objective is not None and objective >= float(target_objective) - 1e-9:
        return selected, objective, {
            "deadline_hit": False,
            "aos_batches": 0,
            "aos_improving_batches": 0,
            "aos_active_arms": 0,
            "aos_warmup_complete": False,
            "aos_termination_reason": "target_objective_reached",
        }
    ruin_sizes = _ruin_scales(len(instance.tasks))
    arms = []
    if ruin_enabled:
        for _index, size in enumerate(ruin_sizes):
            if only_arm is None or only_arm == f"ruin_{_index}":
                arms.append((f"ruin_{size}", "ruin", size))
    if ejection_enabled and (only_arm is None or only_arm == "ejection"):
        arms.append(("ejection", "ejection", None))
    if shift_enabled and (only_arm is None or only_arm == "shift"):
        arms.append(("shift", "shift", None))
    if not arms:
        return selected, objective, {
            "deadline_hit": False,
            "aos_batches": 0,
            "aos_improving_batches": 0,
            "aos_active_arms": 0,
            "aos_warmup_complete": True,
            "aos_termination_reason": "no_active_arm",
        }

    names = [arm[0] for arm in arms]
    arm_by_name = {arm[0]: arm for arm in arms}
    if deadline is not None and time.monotonic() >= deadline:
        return selected, objective, {
            "deadline_hit": True,
            "aos_batches": 0,
            "aos_improving_batches": 0,
            "aos_active_arms": len(names),
            "aos_warmup_complete": False,
            "aos_termination_reason": "deadline_before_start",
        }
    pulls = Counter()
    accepted = Counter()
    evaluated = Counter()
    elapsed_by_arm = Counter()
    gain_by_arm = Counter()
    discounted_pulls = {name: 0.0 for name in names}
    discounted_rewards = {name: 0.0 for name in names}
    last_reward = {name: 0.0 for name in names}
    last_index = {name: 0.0 for name in names}
    batches = improving_batches = terminal_batch_rolled_back = 0

    # Ruin arms are warmed first because they are bounded reconstruction
    # passes; the two catalogue-wide conflict scans then receive equal access.
    warmup = list(names)
    stop_guard_s = min(2.0, max(0.25, 0.10 * float(time_slice_s)))
    termination_reason = "no_active_arm"
    while max_batches is None or batches < int(max_batches):
        now = time.monotonic()
        if deadline is not None and now >= deadline - stop_guard_s:
            termination_reason = "deadline_guard"
            break
        if warmup:
            name = warmup.pop(0)
        elif selection_rule == "cycle":
            name = names[batches % len(names)]
        else:
            effective_total = max(sum(discounted_pulls.values()), 1.0)
            log_total = math.log(effective_total)

            def ducb_index(candidate_name):
                effective_count = max(
                    discounted_pulls[candidate_name], 1e-12
                )
                mean_reward = (
                    discounted_rewards[candidate_name] / effective_count
                )
                exploration = float(ducb_exploration)
                confidence = 2.0 * math.sqrt(
                    exploration * log_total / effective_count
                )
                last_index[candidate_name] = mean_reward + confidence
                return (
                    last_index[candidate_name],
                    -pulls[candidate_name],
                    -names.index(candidate_name),
                )

            name = max(names, key=ducb_index)

        _name, kind, ruin_size = arm_by_name[name]
        before_selected = selected
        before_objective = objective
        call_started = time.monotonic()
        call_deadline = call_started + float(time_slice_s)
        if deadline is not None:
            call_deadline = min(call_deadline, deadline - stop_guard_s)
        call_seed = int(seed) + 7919 * (batches + 1) + 101 * names.index(name)

        if kind == "ejection":
            candidate, candidate_objective, n_accepted, n_evaluated = (
                _ejection_search(
                    instance,
                    columns,
                    capacities,
                    selected,
                    max_ejections=max(1, int(search_ejection_cap)),
                    conflict_cap=neighborhood_size,
                    max_iterations=int(ejection_batch),
                    deadline=call_deadline,
                    selection_feasible=selection_feasible,
                    pair_conflicts=pair_conflicts,
                )
            )
        elif kind == "ruin":
            candidate, candidate_objective, n_accepted = _ruin_recreate(
                instance,
                columns,
                capacities,
                selected,
                iterations=int(ruin_batch),
                ruin_size=int(ruin_size),
                seed=call_seed,
                deadline=call_deadline,
                selection_feasible=selection_feasible,
            )
            n_evaluated = int(ruin_batch)
        elif kind == "shift":
            candidate, candidate_objective, n_accepted, n_evaluated = (
                _alternative_shift_search(
                    instance,
                    columns,
                    capacities,
                    selected,
                    conflict_cap=neighborhood_size,
                    max_iterations=int(shift_batch),
                    deadline=call_deadline,
                    selection_feasible=selection_feasible,
                    pair_conflicts=pair_conflicts,
                )
            )
        call_elapsed = max(time.monotonic() - call_started, 1e-9)
        # The common terminal guard is transactional at micro-batch level.
        # A locally time-sliced operator still returns a complete feasible
        # incumbent and is eligible for reward/commit.
        if deadline is not None and time.monotonic() >= deadline - 1e-6:
            selected, objective = before_selected, before_objective
            terminal_batch_rolled_back += 1
            termination_reason = "deadline_terminal_rollback"
            break

        candidate = tuple(sorted(map(int, candidate)))
        improves = (
            candidate_objective > before_objective + 1e-9
            or (
                abs(candidate_objective - before_objective) <= 1e-9
                and len(candidate) > len(before_selected)
            )
        )
        if improves:
            selected, objective = candidate, candidate_objective
            improving_batches += 1
            if objective > convergence[-1]["objective"] + 1e-9:
                convergence.append({"elapsed_s": time.monotonic() - controller_started,
                                    "objective": objective, "event": "improvement"})
        gain = max(0.0, objective - before_objective)
        reward = min(
            1.0,
            (gain / max(reward_weight_scale, 1e-9))
            * (float(time_slice_s) / call_elapsed),
        )
        pull_exposure = 1.0

        # Standard discounted sufficient statistics: all historical rewards
        # and effective pulls age by gamma before the new observation enters.
        for other in names:
            discounted_pulls[other] *= float(ducb_discount)
            discounted_rewards[other] *= float(ducb_discount)
        discounted_pulls[name] += pull_exposure
        discounted_rewards[name] += reward
        last_reward[name] = reward
        pulls[name] += 1
        accepted[name] += int(n_accepted)
        evaluated[name] += int(n_evaluated)
        elapsed_by_arm[name] += call_elapsed
        gain_by_arm[name] += gain
        batches += 1
        if target_objective is not None and objective >= float(target_objective) - 1e-9:
            termination_reason = "target_objective_reached"
            break

    else:
        termination_reason = "safety_cap"

    stats = {
        "deadline_hit": False,
        "convergence": convergence + [{"elapsed_s": time.monotonic() - controller_started,
                                        "objective": objective, "event": "final"}],
        "aos_batches": batches,
        "aos_improving_batches": improving_batches,
        "aos_terminal_batch_rolled_back": terminal_batch_rolled_back,
        "aos_active_arms": len(names),
        "aos_warmup_complete": not warmup,
        "aos_termination_reason": termination_reason,
    }
    for name in names:
        prefix = f"aos_{name}"
        stats.update({
            f"{prefix}_pulls": pulls[name],
            f"{prefix}_accepted": accepted[name],
            f"{prefix}_evaluated": evaluated[name],
            f"{prefix}_elapsed_s": elapsed_by_arm[name],
            f"{prefix}_objective_gain": gain_by_arm[name],
            f"{prefix}_discounted_pulls": discounted_pulls[name],
            f"{prefix}_discounted_reward_sum": discounted_rewards[name],
            f"{prefix}_discounted_mean_reward": (
                discounted_rewards[name]
                / max(discounted_pulls[name], 1e-12)
            ),
            f"{prefix}_last_index": last_index[name],
            f"{prefix}_last_reward": last_reward[name],
        })
    return tuple(selected), objective, stats


_POOL_CTX = {}


_LOCAL_POOL_CTX = {}


def _init_local_pool(global_instance, local_instances, plans, count, seed, deadline):
    _LOCAL_POOL_CTX["global_instance"] = global_instance
    _LOCAL_POOL_CTX["local_instances"] = local_instances
    _LOCAL_POOL_CTX["plans"] = plans
    _LOCAL_POOL_CTX["count"] = count
    _LOCAL_POOL_CTX["seed"] = seed
    _LOCAL_POOL_CTX["deadline"] = deadline
    _LOCAL_POOL_CTX["task_maps"] = {
        relay_id: {task.task_id: task for task in instance.tasks}
        for relay_id, instance in local_instances.items()
    }


def _provider_local_columns(relay_id):
    """Generate one provider's base columns in a separate CPU process."""
    local = _LOCAL_POOL_CTX["local_instances"][relay_id]
    plan = _LOCAL_POOL_CTX["plans"][relay_id]
    columns = _local_columns(
        _LOCAL_POOL_CTX["global_instance"],
        local,
        relay_id,
        plan,
        _LOCAL_POOL_CTX["count"],
        _LOCAL_POOL_CTX["seed"],
        deadline=_LOCAL_POOL_CTX["deadline"],
    )
    return relay_id, columns


def _provider_task_columns(job):
    """Generate one task/provider column batch for fine-grained parallelism."""
    relay_id, task_id = job
    local = _LOCAL_POOL_CTX["local_instances"][relay_id]
    plan = _LOCAL_POOL_CTX["plans"][relay_id]
    if task_id not in _LOCAL_POOL_CTX["task_maps"][relay_id]:
        return relay_id, task_id, ()
    columns = _local_columns(
        _LOCAL_POOL_CTX["global_instance"],
        local,
        relay_id,
        plan,
        _LOCAL_POOL_CTX["count"],
        _LOCAL_POOL_CTX["seed"],
        deadline=_LOCAL_POOL_CTX["deadline"],
        task_ids=(task_id,),
    )
    # The complete provider plan has already been used for materialization and
    # strict single-column validation.  Do not pickle thousands of identical
    # ConfigAssignment records back to the parent for every task; the parent
    # reattaches one shared global tuple before exact indexing.
    for column in columns:
        column.solution.configurations = ()
    return relay_id, task_id, columns


def _provider_task_batch_columns(job):
    """Generate a provider-homogeneous batch while preserving job outputs."""
    relay_id, task_ids = job
    local = _LOCAL_POOL_CTX["local_instances"][relay_id]
    plan = _LOCAL_POOL_CTX["plans"][relay_id]
    existing = _LOCAL_POOL_CTX["task_maps"][relay_id]
    retained_ids = tuple(task_id for task_id in task_ids if task_id in existing)
    columns = _local_columns(
        _LOCAL_POOL_CTX["global_instance"],
        local,
        relay_id,
        plan,
        _LOCAL_POOL_CTX["count"],
        _LOCAL_POOL_CTX["seed"],
        deadline=_LOCAL_POOL_CTX["deadline"],
        task_ids=retained_ids,
        optimistic_prefilter=False,
    )
    grouped = defaultdict(list)
    for column in columns:
        column.solution.configurations = ()
        grouped[column.task_id].append(column)
    rows = tuple(
        (relay_id, task_id, tuple(grouped.get(task_id, ())))
        for task_id in task_ids
    )
    return relay_id, task_ids, rows


def _init_pool_worker(
    local_instances, plans, task_time_s, deadline=None, placements=("default",),
    deterministic=False, certificate_node_limit=30000,
    enrichment_pattern_cap=DEFAULT_ENRICHMENT_PATTERN_CAP,
):
    _POOL_CTX["local_instances"] = local_instances
    _POOL_CTX["plans"] = plans
    _POOL_CTX["task_maps"] = {
        provider: {task.task_id: task for task in instance.tasks}
        for provider, instance in local_instances.items()
    }
    _POOL_CTX["task_time_s"] = task_time_s
    _POOL_CTX["deadline"] = deadline
    _POOL_CTX["placements"] = tuple(placements)
    _POOL_CTX["deterministic"] = bool(deterministic)
    _POOL_CTX["certificate_node_limit"] = int(certificate_node_limit)
    _POOL_CTX["enrichment_pattern_cap"] = int(enrichment_pattern_cap)


def _task_relay_patterns(job):
    task_id, relay_id = job
    remaining_budget = _POOL_CTX.get("deadline")
    if remaining_budget is not None:
        remaining_budget = remaining_budget - time.monotonic()
        if remaining_budget <= 0.0:
            return relay_id, task_id, (), "deadline"
    local = _POOL_CTX["local_instances"][relay_id]
    plan = _POOL_CTX["plans"][relay_id]
    task = _POOL_CTX["task_maps"][relay_id][task_id]
    try:
        deterministic = _POOL_CTX.get("deterministic", False)
        certs, stats = generate_complete_certificates(
            local, plan, task,
            max_certificates=_POOL_CTX["enrichment_pattern_cap"],
            node_limit=_POOL_CTX["certificate_node_limit"],
            time_limit_s=(
                None
                if deterministic
                else min(
                    _POOL_CTX["task_time_s"],
                    remaining_budget
                    if remaining_budget is not None
                    else _POOL_CTX["task_time_s"],
                )
            ),
            dominance_frontier=max(
                4, min(12, 2 * int(getattr(task, "max_fragments", 3)))
            ),
        )
        status = "timeout" if stats.deadline_hit else "success" if certs else "infeasible"
    except Exception as exc:
        certs = []
        status = f"exception:{type(exc).__name__}"
    for certificate in certs:
        certificate.configurations = ()
    return relay_id, task_id, certs, status


def _enrich_joint_pool(
    global_instance, local_instances, plans, relay_ids, workers, task_time_s,
    task_cap=None, *, deadline=None, task_ids=None, placements=("default",),
    deterministic=False, job_cap=None, certificate_node_limit=30000,
    enrichment_pattern_cap=DEFAULT_ENRICHMENT_PATTERN_CAP,
    materialization_deadline=None,
    task_priority=None,
):
    if deadline is not None and time.monotonic() >= deadline:
        return [], {
            "requested": 0,
            "submitted": 0,
            "completed": 0,
            "cancelled": 0,
            "failed": 0,
            "expired": True,
            "complete": False,
            "available_jobs": 0,
            "job_cap": job_cap if deterministic else None,
            "statuses": {},
        }
    requested = None if task_ids is None else frozenset(task_ids)
    tasks = [
        task for task in global_instance.tasks
        if requested is None or task.task_id in requested
    ]
    if task_cap is not None and task_cap > 0 and len(tasks) > task_cap:
        tasks = sorted(tasks, key=lambda task: (-float(task.weight), task.deadline_s, task.task_id))[:task_cap]
    jobs = []
    task_maps = {
        provider: {task.task_id: task for task in instance.tasks}
        for provider, instance in local_instances.items()
    }
    for task in tasks:
        for provider in relay_ids:
            local = local_instances[provider]
            local_task = task_maps[provider].get(task.task_id)
            if local_task is None:
                continue
            provider_is_ground = bool(local.routes) and all(
                (route.path_kind or "").strip().lower() == "ground_direct"
                for route in local.routes
            )
            if provider_is_ground and local_task.kind != "volume":
                continue
            demand = (
                local_task.required_volume_mbit
                if local_task.kind == "volume"
                else local_task.required_duration_s
            )
            optimistic_bound = _optimistic_provider_upper_bound(
                local, local_task, plans[provider],
                int(getattr(local_task, "max_fragments", 3)),
            )
            if optimistic_bound + EPS < demand:
                continue
            jobs.append((task.task_id, provider))
    task_rank = {task.task_id: index for index, task in enumerate(sorted(
        tasks, key=lambda task: (-float(task.weight), task.deadline_s, task.task_id)
    ))}
    provider_rank = {provider: index for index, provider in enumerate(relay_ids)}
    if task_priority is not None:
        # Selective enrichment: spend the scarce rich-pool time budget on the
        # high-value tasks that are actually completable under the frozen plan
        # (weight times provider-optimistic bound ratio), not blind weight order.
        jobs.sort(key=lambda item: (
            -float(task_priority.get(item[0], 0.0)),
            task_rank[item[0]],
            provider_rank[item[1]],
        ))
    else:
        jobs.sort(key=lambda item: (task_rank[item[0]], provider_rank[item[1]]))
    available_jobs = len(jobs)
    if deterministic and job_cap is not None:
        jobs = jobs[: max(0, int(job_cap))]
    columns = []
    seen = set()
    frozen_assignments = tuple(
        ConfigAssignment(provider, event_id, config_id)
        for provider, plan in plans.items()
        for event_id, config_id in plan.items()
    )
    rich_results, rich_pool_stats = _bounded_task_pool(
        jobs,
        max_workers=max(1, min(workers, len(jobs))),
        deadline=deadline if deadline is not None else time.monotonic() + task_time_s,
        initializer=_init_pool_worker,
        initargs=(
            local_instances, plans, task_time_s, deadline, placements,
            deterministic, certificate_node_limit, enrichment_pattern_cap,
        ),
        worker_fn=_task_relay_patterns,
    )
    rich_statuses = Counter()
    materialized_certificates = 0
    materialization_truncated = False
    for relay_id, task_id, certs, status in rich_results:
        if (
            materialization_deadline is not None
            and time.monotonic() >= materialization_deadline
        ):
            materialization_truncated = True
            break
        rich_statuses[status] += 1
        for index, cert in enumerate(certs):
            if (
                materialization_deadline is not None
                and time.monotonic() >= materialization_deadline
            ):
                materialization_truncated = True
                break
            if not cert.completed_tasks:
                continue
            signature = (task_id, relay_id, index)
            if signature in seen:
                continue
            seen.add(signature)
            # Materialize exact segments (segment_id + intervals) and
            # enforce the strict joint semantics at pool build time so an
            # infeasible within-window split never enters the search pool.
            for placement in placements:
                if (
                    materialization_deadline is not None
                    and time.monotonic() >= materialization_deadline
                ):
                    materialization_truncated = True
                    break
                volume, continuous = materialize_service_bundle(
                    global_instance,
                    cert.volume_services,
                    cert.continuous_services,
                    configuration_assignments=frozen_assignments,
                    placement=placement,
                )
                compact = V4Solution(
                    configurations=frozen_assignments,
                    volume_services=volume,
                    continuous_services=continuous,
                    completed_tasks={task_id},
                    metadata={
                        "source": f"joint-rich:{relay_id}",
                        "joint_solution": True,
                        "strict_joint_semantics": True,
                        "placement": placement,
                    },
                )
                if not validate_joint_solution(
                    global_instance, compact, catalogue_column=True
                ):
                    loads = {
                        _prefix(relay_id, key): amount
                        for key, amount in _column_loads(global_instance, compact).items()
                    }
                    columns.append(PlanColumn(
                        f"rich:{relay_id}:{task_id}:{index}:{placement}", task_id, compact, loads
                    ))
            materialized_certificates += 1
    return columns, {
        **rich_pool_stats,
        "available_jobs": available_jobs,
        "job_cap": job_cap if deterministic else None,
        "statuses": dict(sorted(rich_statuses.items())),
        "materialized_certificates": materialized_certificates,
        "materialization_truncated": materialization_truncated,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", required=True)
    parser.add_argument("--input-seed", type=int, default=42,
                        help="Frozen scenario-input seed; does not control search randomness.")
    parser.add_argument("--run-seed", type=int, default=42,
                        help="Algorithm random seed used on the frozen input.")
    parser.add_argument("--max-fragments", type=int, default=None,
                        help="Override the frozen positive-segment limit K "
                             "(default: FORMAL_MAX_FRAGMENTS).")
    parser.add_argument("--task-count", type=int, required=True)
    parser.add_argument("--pool-task-time-s", type=float, default=0.5)
    parser.add_argument("--pool-workers", type=int, default=8)
    parser.add_argument(
        "--deterministic-catalogue",
        action="store_true",
        help=(
            "Use fixed, canonically ordered catalogue work instead of "
            "accepting a wall-clock-dependent partial job prefix."
        ),
    )
    parser.add_argument(
        "--ducb-operator-selection",
        "--adaptive-operator-selection",
        dest="adaptive_operator_selection",
        action="store_true",
        help=(
            "Allocate the enabled Stage-II neighborhoods with a discounted-UCB "
            "controller instead of a fixed cycle."
        ),
    )
    parser.add_argument(
        "--ducb-exploration", type=float, default=0.50,
        help="D-UCB confidence coefficient xi for adaptive operator selection.",
    )
    parser.add_argument(
        "--ducb-discount", type=float, default=0.80,
        help="D-UCB discount factor gamma applied to rewards and effective pulls.",
    )
    parser.add_argument(
        "--aos-ejection-batch", type=int, default=2,
        help="Maximum ejection iterations in one adaptive micro-batch.",
    )
    parser.add_argument(
        "--aos-ruin-batch", type=int, default=8,
        help="Maximum ruin--recreate iterations in one adaptive micro-batch.",
    )
    parser.add_argument(
        "--aos-shift-batch", type=int, default=2,
        help="Maximum alternative-shift iterations in one adaptive micro-batch.",
    )
    parser.add_argument(
        "--aos-time-slice-s", type=float, default=5.0,
        help="Wall-clock safeguard for one adaptive operator micro-batch.",
    )
    parser.add_argument(
        "--base-job-cap", type=int, default=300,
        help="Fixed base task/provider jobs in deterministic catalogue mode.",
    )
    parser.add_argument(
        "--rich-task-cap",
        type=int,
        default=None,
        help=(
            "Maximum unfinished tasks receiving rich patterns. By default "
            "this scales with the wall budget (64 at short budgets) and is "
            "capped at 256 from a 400 s budget onward."
        ),
    )
    parser.add_argument(
        "--rich-selection-strategy",
        type=str,
        default="weight",
        choices=("weight", "weight_x_slack", "weight_x_completability"),
        help=(
            "How the rich enrichment task frontier is ranked. 'weight' keeps "
            "the legacy high-weight-first order. 'weight_x_slack' scores each "
            "unserved task by weight times its access-window slack ratio "
            "(total usable window seconds / required service seconds, capped), "
            "so enrichment is spent on high-value tasks that are actually "
            "feasible to complete rather than blind weight order. "
            "'weight_x_completability' additionally scores each unserved task "
            "by the best optimistic provider bound ratio under the frozen "
            "plan (max over providers of bound/demand), so enrichment targets "
            "high-value tasks that the current commitments can actually "
            "deliver, and feeds the same score into the rich-pool job order."
        ),
    )
    parser.add_argument(
        "--m2-deterministic-rich", action="store_true",
        help=(
            "M2 mechanism: materialize the rich pool to a fixed deterministic "
            "count (bounded by job cap) instead of stopping at the wall-clock "
            "generation deadline, so the final catalogue no longer depends on "
            "machine load.  A hard work-deadline backstop keeps the run "
            "budget-compliant on slow machines."
        ),
    )
    parser.add_argument("--columns-per-task", type=int, default=8)
    parser.add_argument("--max-runtime-s", type=float, default=400.0)
    parser.add_argument(
        "--target-objective",
        type=float,
        default=None,
        help=(
            "Optional known reference objective. Stop after the first fully "
            "committed feasible incumbent reaches this value."
        ),
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--summary-only", action="store_true",
                        help="Write metrics and validation results without exporting schedules.")
    parser.add_argument(
        "--export-stage1-artifact", type=Path, default=None,
        help="Write the completed Stage-I catalogue and initial solution for paired ablation.",
    )
    parser.add_argument(
        "--export-stage1-only", action="store_true",
        help="Stop after exporting the Stage-I artifact.",
    )
    parser.add_argument(
        "--stage1-artifact", type=Path, default=None,
        help="Reuse a Stage-I catalogue and initial solution exported by this runner.",
    )
    parser.add_argument(
        "--stage2-budget-s", type=float, default=None,
        help="Stage-II budget when a Stage-I artifact is reused.",
    )
    parser.add_argument("--stage2-policy", choices=("cp_ans", "ga", "alns", "gu_tfh_ialns", "wang_vns", "segment"), default="cp_ans",
                        help="Search policy for a shared Stage-I artifact.")
    parser.add_argument("--access-resources", choices=("full", "sa_only"), default="full")
    parser.add_argument("--disable-initial-ranking", choices=("weight_to_burden",), default=None)
    parser.add_argument("--shared-baseline-config", type=Path,
                        default=CODE_ROOT / "experiments/configs_fair_baselines_20260820.json",
                        help="Frozen method parameters for shared-catalogue GA/ALNS.")
    parser.add_argument(
        "--input-root",
        type=Path,
        default=CODE_ROOT / "result/v4_8_joint_relay_scenario_inputs_v05_tracking_window_repaired_20260805",
    )
    parser.add_argument(
        "--force-plan",
        type=str,
        default=None,
        help=(
            "Force every provider to use one fixed configuration plan instead "
            "of the 1 s selector.  Values: demand_aware | fixed:CDM-4 | "
            "fixed:FDM-2 | fixed:CF-2X3 (the fixed:<config> form matches "
            "select_provider_plan's candidate labels).  Diagnostic for the "
            "configuration-plan portfolio ablation (M1)."
        ),
    )
    parser.add_argument(
        "--provider-plan-artifact",
        type=Path,
        default=None,
        help="Load the exact frozen provider/event plans from this JSON artifact.",
    )
    parser.add_argument(
        "--fixed-provider-assignment",
        type=Path,
        default=None,
        help=(
            "Restrict each task to the single provider named by a frozen "
            "task-to-provider assignment artifact."
        ),
    )
    parser.add_argument(
        "--model-scope",
        choices=MODEL_SCOPES,
        default="full",
        help=(
            "Nominal resource representation used by catalogue selection. "
            "The independent publication validator remains full-model; "
            "useful for model-scope ablations."
        ),
    )
    parser.add_argument(
        "--neighborhood-size",
        type=int,
        default=16,
        help=(
            "Maximum conflict-core width inspected by single-ejection and "
            "alternative-shift neighborhoods."
        ),
    )
    parser.add_argument(
        "--ducb-task-gain-reward",
        action="store_true",
        help=(
            "Experimental reward normalization: scale an operator batch's "
            "objective gain by the maximum single-task weight rather than by "
            "an internal iteration cap."
        ),
    )
    parser.add_argument(
        "--diagnose-frozen-catalogue-rmp",
        action="store_true",
        help=(
            "Diagnostic only: after Stage-I, solve the frozen completion-pattern "
            "catalogue as an exact additive RMP and as a switching-validated "
            "lazy-cut RMP, then exit without running Stage II."
        ),
    )
    parser.add_argument(
        "--rmp-time-limit-s",
        type=float,
        default=600.0,
        help="Time limit for the switching-validated diagnostic RMP.",
    )
    parser.add_argument(
        "--placements",
        type=str,
        default="default",
        help=(
            "Comma-separated time-placement anchor modes for rich-pool "
            "certificates: default (existing boundary anchor), earliest, "
            "latest.  Each mode materialises an independent exact column so "
            "the catalogue covers multiple time placements per pattern "
            "(M2b conflict-core shift direction)."
        ),
    )
    parser.add_argument(
        "--catalogue-cap",
        type=int,
        default=None,
        help=(
            "Override the per-task catalogue cap. The default is bounded by "
            "--columns-per-task (normally 8) while preserving providers and "
            "SA block/placement diversity."
        ),
    )
    parser.add_argument(
        "--initial-random-starts",
        type=int,
        default=0,
        help=(
            "Additional seeded resource-aware greedy orderings evaluated once "
            "during Stage-I initial packing."
        ),
    )
    parser.add_argument(
        "--ablate",
        type=str,
        default="none",
        help=(
            "Comma-separated components to disable for the ablation study: "
            "split | rich | ejection | ruin | shift | ducb | stage2.  "
            "'none' (default) runs the complete current algorithm."
        ),
    )
    parser.add_argument(
        "--aos-only-arm",
        type=str,
        default=None,
        choices=("ejection", "shift", "ruin_0", "ruin_1", "ruin_2"),
        help=(
            "Ablation: restrict the D-UCB operator set to a single arm.  "
            "ruin_0/ruin_1/ruin_2 select the ruin scale by position "
            "(smallest / mid / largest); N800 scales are 25/50/64 and "
            "N600 scales are 19/38/64.  Diagnostic switch; the formal "
            "protocol runs unrestricted (default None)."
        ),
    )
    args = parser.parse_args()
    ablated = frozenset(
        item.strip() for item in args.ablate.split(",") if item.strip() and item != "none"
    )
    unknown_ablate = sorted(
        ablated - {"split", "rich", "ejection", "ruin", "shift", "ducb", "stage2"}
    )
    if unknown_ablate:
        parser.error(f"unknown --ablate components: {', '.join(unknown_ablate)}")
    use_ducb = (
        args.adaptive_operator_selection
        and "ducb" not in ablated
        and "stage2" not in ablated
    )
    use_controller = use_ducb
    if args.provider_plan_artifact is not None and args.force_plan is not None:
        parser.error("--provider-plan-artifact cannot be combined with --force-plan")
    if args.max_runtime_s <= 0:
        parser.error("--max-runtime-s must be positive")
    if args.target_objective is not None and args.target_objective <= 0:
        parser.error("--target-objective must be positive")
    if args.export_stage1_only and args.export_stage1_artifact is None:
        parser.error("--export-stage1-only requires --export-stage1-artifact")
    if args.stage2_budget_s is not None and args.stage2_budget_s < 0:
        parser.error("--stage2-budget-s must be nonnegative")
    if args.stage2_policy in {"ga", "alns", "gu_tfh_ialns", "wang_vns"} and args.stage1_artifact is None:
        parser.error("shared baseline policies require --stage1-artifact")
    if args.stage1_artifact is not None and args.model_scope != "full":
        parser.error("paired Stage-I artifacts require --model-scope full")
    if args.rmp_time_limit_s <= 0:
        parser.error("--rmp-time-limit-s must be positive")
    if args.ducb_exploration <= 0:
        parser.error("--ducb-exploration must be positive")
    if not 0.0 < args.ducb_discount < 1.0:
        parser.error("--ducb-discount must lie in (0, 1)")
    if min(
        args.aos_ejection_batch,
        args.aos_ruin_batch,
        args.aos_shift_batch,
    ) <= 0:
        parser.error("adaptive operator micro-batches must be positive")
    if args.aos_time_slice_s <= 0:
        parser.error("--aos-time-slice-s must be positive")
    if args.deterministic_catalogue and args.base_job_cap <= 0:
        parser.error("deterministic catalogue base-job cap must be positive")
    if (
        args.deterministic_catalogue
        and os.environ.get("PYTHONHASHSEED") != "0"
    ):
        parser.error(
            "--deterministic-catalogue requires PYTHONHASHSEED=0 to be set "
            "before the Python interpreter starts"
        )
    if args.neighborhood_size < 1:
        parser.error("--neighborhood-size must be positive")
    rich_task_cap_source = "explicit"
    if args.rich_task_cap is None:
        rich_task_cap_source = "budget_adaptive"
        args.rich_task_cap = min(
            int(args.task_count),
            256,
            max(
                64,
                int(round(64.0 + max(0.0, args.max_runtime_s - 120.0) * 192.0 / 280.0)),
            ),
        )
    if args.rich_task_cap < 0:
        parser.error("--rich-task-cap must be nonnegative")
    original_caps = {name: getattr(args, name) for name in
                     ("base_job_cap", "rich_task_cap", "columns_per_task", "catalogue_cap")}
    requested_ablated = ablated
    # Match the constructive solver's clock so the base stage and all later
    # stages share one enforceable end-to-end deadline.
    started = time.monotonic()
    process_cpu_started = time.process_time()
    stage_times = {"run_started_monotonic": started}
    run_allowance_s = min(args.max_runtime_s, args.stage2_budget_s) if args.stage1_artifact is not None and args.stage2_budget_s is not None else args.max_runtime_s
    deadline = started + run_allowance_s
    # Some bounded neighbourhood calls finish their current certificate before
    # observing the deadline, and JSON serialization is non-trivial for a
    # multi-provider solution.  Reserve an explicit finalization tail so the
    # externally observed run, not merely the search loop, respects the wall.
    safety_margin_s = min(finalization_reserve_s(args.max_runtime_s), run_allowance_s)
    work_deadline = max(started, deadline - safety_margin_s)
    # Reserve a small tail of the budget for strict filtering, selection, and
    # serialization.  Without this, catalogue construction can consume the
    # entire deadline and leave no feasible incumbent to write.
    catalogue_reserve_s = max(10.0, min(40.0, 0.20 * args.max_runtime_s))
    catalogue_deadline = max(started, work_deadline - catalogue_reserve_s)
    # Use explicit phase cutoffs so the base pool cannot consume the whole
    # catalogue budget before enrichment/search starts.  The cutoffs are
    # engineering guards, not problem constraints: unfinished jobs are simply
    # cancelled and the best strict incumbent is retained.
    catalogue_budget_s = _catalogue_budget_s(
        args.max_runtime_s, DEFAULT_CATALOGUE_BUDGET_FRACTION
    )
    enrichment_deadline = min(
        catalogue_deadline,
        work_deadline,
        started + catalogue_budget_s,
    )
    input_root = args.input_root
    task_path = input_root / "scenarios" / args.scenario / f"seed_{args.input_seed}" / "tasks.csv"
    relay_ids = scenario_relay_ids(input_root, args.scenario, args.input_seed)
    ground_ids = scenario_ground_station_ids(input_root, args.scenario, args.input_seed)
    ground_path = scenario_ground_windows_path(input_root, args.scenario, args.input_seed)
    validate_ground_station_inputs(ground_ids, ground_path)
    provider_ids = (*relay_ids, *ground_ids)
    stage_start = time.monotonic()
    stage_cpu_start = time.process_time()
    global_instance = build_instance(
        window_path=CODE_ROOT / "data/access_windows_seconds.csv",
        task_path=task_path, max_tasks=args.task_count, seed=args.input_seed,
        strict_task_count=True, max_volume_fragments=_effective_max_fragments(args),
        joint_resource_ids=relay_ids,
        ground_station_ids=ground_ids,
        ground_station_window_path=ground_path,
        payload_profile=PAYLOAD_PROFILE,
    )
    if args.access_resources == "sa_only":
        global_instance = sa_only_instance(global_instance)
    fixed_provider_assignments = _load_fixed_provider_assignments(
        args.fixed_provider_assignment,
        task_ids={task.task_id for task in global_instance.tasks},
        provider_ids=set(provider_ids),
    )
    local_instances, plans = {}, {}
    plan_selection = {}
    provider_plan_artifact = (
        load_provider_plan_artifact(args.provider_plan_artifact)
        if args.provider_plan_artifact is not None
        else None
    )
    columns = []
    for relay_id in provider_ids:
        is_ground = relay_id in ground_ids
        local = build_instance(
            window_path=CODE_ROOT / "data/access_windows_seconds.csv",
            task_path=task_path, max_tasks=args.task_count, seed=args.input_seed,
            strict_task_count=True, max_volume_fragments=_effective_max_fragments(args),
            resource_id=(None if is_ground else relay_id),
            joint_resource_ids=(() if is_ground else None),
            ground_station_ids=((relay_id,) if is_ground else ()),
            ground_station_window_path=(ground_path if is_ground else None),
            fixed_association_input=True,
            task_provider_assignments=fixed_provider_assignments,
            task_provider=relay_id if fixed_provider_assignments is not None else None,
            events_override=global_instance.events, payload_profile=PAYLOAD_PROFILE,
        )
        if args.access_resources == "sa_only":
            local = sa_only_instance(local)
        if provider_plan_artifact is not None:
            # Artifact validation happens after every local portfolio has been
            # built, so provider and configuration coverage is checked as one
            # closed set before any search work begins.
            local_instances[relay_id] = local
            continue
        if args.force_plan is not None and not is_ground:
            # M1 configuration-plan ablation: bypass the 1 s selector and pin
            # the relay provider to the requested plan so its capacity profile
            # can be evaluated in isolation.  Ground stations keep their own
            # single GS-SA plan and are never forced onto a relay configuration.
            if args.force_plan == "demand_aware":
                from drs_model.solver.configuration_plan import demand_aware_plan

                plan = demand_aware_plan(local)
                _plan_label = "demand_aware"
            elif args.force_plan.startswith("fixed:"):
                config_id = args.force_plan.split(":", 1)[1]
                plan = fixed_plan(local, config_id)
                _plan_label = f"fixed:{config_id}"
            else:
                parser.error(
                    f"unknown --force-plan {args.force_plan!r}; "
                    "use demand_aware or fixed:<config_id>"
                )
            _plan_scores = {_plan_label: 0.0}
            plan_selection[relay_id] = {
                "label": _plan_label,
                "scores": _plan_scores,
                "forced": True,
            }
        else:
            plan, _plan_label, _plan_scores = select_provider_plan(
                local,
                time_limit_s=None if args.deterministic_catalogue else 1.0,
                seed=args.run_seed,
                task_cap=(
                    FORMAL_PLAN_SELECTION_TASK_CAP
                    if args.deterministic_catalogue else None
                ),
            )
            plan_selection[relay_id] = {"label": _plan_label, "scores": _plan_scores}
        local_instances[relay_id], plans[relay_id] = local, plan
    if provider_plan_artifact is not None:
        config_ids = {
            provider: {
                config.config_id
                for library in local_instances[provider].configurations.values()
                for config in library
            }
            for provider in provider_ids
        }
        artifact_plans = validate_provider_plan_artifact(
            provider_plan_artifact,
            scenario=args.scenario,
            input_seed=int(args.input_seed),
            run_seed=int(args.run_seed),
            task_count=len(global_instance.tasks),
            max_fragments=_effective_max_fragments(args),
            payload_profile=PAYLOAD_PROFILE,
            provider_ids=provider_ids,
            event_ids=(event.event_id for event in global_instance.events),
            provider_config_ids=config_ids,
        )
        plans = {provider: dict(artifact_plans[provider]) for provider in provider_ids}
        plan_selection = {
            provider: {
                "label": "provider_plan_artifact",
                "artifact_fingerprint": provider_plan_artifact.content_fingerprint,
                "assignment_count": len(plans[provider]),
            }
            for provider in provider_ids
        }
    effective_provider_plan_artifact = provider_plan_artifact or build_provider_plan_artifact(
        scenario=args.scenario,
        input_seed=int(args.input_seed),
        run_seed=int(args.run_seed),
        task_count=len(global_instance.tasks),
        max_fragments=_effective_max_fragments(args),
        payload_profile=PAYLOAD_PROFILE,
        providers=plans,
        source={"mode": "runner_selection", "runner": "global_unified"},
    )
    stage_times["instance_and_plan_s"] = time.monotonic() - stage_start
    stage_times["instance_and_plan_cpu_s"] = time.process_time() - stage_cpu_start

    task_kind = {task.task_id: task.kind for task in global_instance.tasks}
    if args.stage1_artifact is None:
        # Base columns are independent across task/provider pairs.  The old
        # implementation generated every task/provider pair serially in the
        # parent process; provider-level parallelism still left one worker with
        # all 200 tasks.  Fine-grained jobs keep all workers busy and make the
        # catalogue stage scale with the available cores.
        task_jobs = []
        base_job_scores = {}
        stage_start = time.monotonic()
        stage_cpu_start = time.process_time()
        for relay_id in provider_ids:
            local = local_instances[relay_id]
            provider_is_ground = bool(local.routes) and all(
                (route.path_kind or "").strip().lower() == "ground_direct"
                for route in local.routes
            )
            for task in local.tasks:
                # Duration-demand tasks are formally relay-only.  Do not submit
                # impossible ground-station jobs to the process pool at all.
                if provider_is_ground and task.kind != "volume":
                    continue
                demand = (
                    task.required_volume_mbit
                    if task.kind == "volume"
                    else task.required_duration_s
                )
                optimistic_bound = _optimistic_provider_upper_bound(
                    local, task, plans[relay_id], _effective_max_fragments(args)
                )
                if optimistic_bound + 1e-7 < demand:
                    continue
                job = (relay_id, task.task_id)
                task_jobs.append(job)
                base_job_scores[job] = optimistic_bound
        task_priority = {
            task.task_id: index
            for index, task in enumerate(sorted(
                global_instance.tasks,
                key=lambda item: (-float(item.weight), item.deadline_s, item.task_id),
            ))
        }
        provider_priority = {
            provider: index for index, provider in enumerate(provider_ids)
        }
        task_jobs = _task_coverage_job_order(
            task_jobs,
            scores=base_job_scores,
            task_priority=task_priority,
            provider_priority=provider_priority,
        )
        available_base_jobs = len(task_jobs)
        if args.deterministic_catalogue:
            task_jobs = task_jobs[: int(args.base_job_cap)]
        stage_times["job_prefilter_s"] = time.monotonic() - stage_start
        stage_times["job_prefilter_cpu_s"] = time.process_time() - stage_cpu_start
        stage_start = time.monotonic()
        stage_cpu_start = time.process_time()
        volume_task_count = sum(
            task.kind == "volume" for task in global_instance.tasks
        )
        anticipated_rich_jobs = (
            min(int(FORMAL_RICH_JOB_CAP), int(args.rich_task_cap) * len(provider_ids))
            if args.deterministic_catalogue else int(args.rich_task_cap)
        )
        adaptive_phase_budgets = _adaptive_catalogue_phase_budgets(
            max(0.0, enrichment_deadline - stage_start),
            base_jobs=len(task_jobs),
            split_tasks=volume_task_count if "split" not in ablated else 0,
            rich_jobs=(anticipated_rich_jobs if "rich" not in ablated else 0),
        )
        base_pool_budget_s = adaptive_phase_budgets["base"]
        split_pool_budget_s = adaptive_phase_budgets["split"]
        rich_pool_budget_s = adaptive_phase_budgets["rich"]
        # Cumulative cutoffs make the allocation work-conserving: time saved by
        # base construction is immediately available to split/rich construction.
        base_pool_deadline = min(
            enrichment_deadline, stage_start + base_pool_budget_s
        )
        split_pool_deadline = min(
            enrichment_deadline,
            stage_start + base_pool_budget_s + split_pool_budget_s,
        )
        pool_stats = {
            "requested": 0,
            "submitted": 0,
            "completed": 0,
            "cancelled": 0,
            "failed": 0,
            "failure_examples": [],
            "expired": False,
            "complete": True,
        }
        first_pass_pairs = set()
        if time.monotonic() < base_pool_deadline and task_jobs:
            batched_task_jobs = _batch_provider_task_jobs(task_jobs)
            batch_results, pool_stats = _bounded_task_pool(
                batched_task_jobs,
                # Honour the declared per-scenario worker budget.  Doubling this
                # value made an 8-scenario matrix silently launch up to 128 worker
                # processes and degraded both wall time and reproducibility.
                max_workers=max(1, min(args.pool_workers, len(task_jobs))),
                deadline=base_pool_deadline,
                initializer=_init_local_pool,
                initargs=(
                    global_instance,
                    local_instances,
                    plans,
                    1,
                    args.run_seed,
                    base_pool_deadline,
                ),
                worker_fn=_provider_task_batch_columns,
                job_weight_fn=lambda job: len(job[1]),
            )
            for _relay_id, _task_ids, rows in batch_results:
                for _row_relay_id, _task_id, task_columns in rows:
                    if task_columns:
                        first_pass_pairs.add((_row_relay_id, _task_id))
                    columns.extend(task_columns)
        retry_jobs = (
            [] if args.deterministic_catalogue
            else [job for job in task_jobs if job not in first_pass_pairs]
        )
        retry_task_ids = {task_id for _provider, task_id in retry_jobs}
        retry_stats = {
            "requested": 0,
            "submitted": 0,
            "completed": 0,
            "cancelled": 0,
            "failed": 0,
            "failure_examples": [],
            "expired": False,
            "complete": True,
        }
        retry_columns = []
        if time.monotonic() < base_pool_deadline and retry_jobs:
            batched_retry_jobs = _batch_provider_task_jobs(retry_jobs)
            retry_batch_results, retry_stats = _bounded_task_pool(
                batched_retry_jobs,
                max_workers=max(1, min(args.pool_workers, len(retry_jobs))),
                deadline=base_pool_deadline,
                initializer=_init_local_pool,
                initargs=(
                    global_instance,
                    local_instances,
                    plans,
                    3,
                    args.run_seed,
                    base_pool_deadline,
                ),
                worker_fn=_provider_task_batch_columns,
                job_weight_fn=lambda job: len(job[1]),
            )
            for _relay_id, _task_ids, rows in retry_batch_results:
                for _row_relay_id, _task_id, task_columns in rows:
                    retry_columns.extend(task_columns)
            columns.extend(retry_columns)
        stage_times["base_pool_s"] = time.monotonic() - stage_start
        stage_times["base_pool_cpu_s"] = time.process_time() - stage_cpu_start
        stage_times["base_pool_budget_s"] = base_pool_budget_s
        stage_times["split_pool_budget_s"] = split_pool_budget_s
        stage_times["rich_pool_budget_s"] = rich_pool_budget_s
        stage_times["stage1_budget_policy"] = "workload_adaptive_sqrt_work_conserving"
        stage_times["stage1_budget_workload"] = {
            "base_jobs": len(task_jobs),
            "split_tasks": volume_task_count if "split" not in ablated else 0,
            "rich_jobs": anticipated_rich_jobs if "rich" not in ablated else 0,
        }
        stage_times["base_pool_stats"] = pool_stats
        stage_times["base_jobs_total"] = len(task_jobs)
        stage_times["base_jobs_available"] = available_base_jobs
        stage_times["base_retry_tasks"] = len(retry_task_ids)
        stage_times["base_retry_jobs"] = len(retry_jobs)
        stage_times["base_retry_columns"] = len(retry_columns)
        base_task_ids = {column.task_id for column in columns}
        volume_tasks = [task for task in global_instance.tasks if task.kind == "volume"]
        missing_base = {
            task.task_id for task in volume_tasks if task.task_id not in base_task_ids
        }
        # Preserve every task that requires cross-provider completion, then add a
        # bounded high-value frontier whose alternative split patterns may relieve
        # resource contention.  Generating eight split patterns for every volume
        # task consumed half of a 120-second run and several GB of memory.
        split_frontier = {
            task.task_id
            for task in sorted(
                volume_tasks,
                key=lambda item: (-float(item.weight), item.deadline_s, item.task_id),
            )[: max(0, int(args.rich_task_cap))]
        }
        split_task_ids = missing_base | split_frontier
        stage_start = time.monotonic()
        stage_cpu_start = time.process_time()
        if "split" not in ablated:
            split_columns = _split_columns(
                global_instance,
                local_instances,
                plans,
                _effective_max_fragments(args),
                deadline=split_pool_deadline,
                task_ids=split_task_ids,
                pattern_cap=min(
                    int(DEFAULT_ENRICHMENT_PATTERN_CAP),
                    max(1, int(args.columns_per_task)),
                ),
            )
        else:
            split_columns = ()
        columns.extend(split_columns)
        stage_times["split_pool_s"] = time.monotonic() - stage_start
        stage_times["split_pool_cpu_s"] = time.process_time() - stage_cpu_start
        stage_times["split_columns"] = len(split_columns)
        stage_times["split_tasks_requested"] = len(split_task_ids)
        # Build a cheap one-pattern-per-task incumbent before enrichment.  Rich
        # generation is then directed at tasks that are actually unfinished under
        # the current resource conflicts, rather than at a static weight prefix
        # that may already be fully served by the base catalogue.
        stage_start = time.monotonic()
        stage_cpu_start = time.process_time()
        if args.deterministic_catalogue:
            columns.sort(key=lambda column: (column.task_id, column.plan_id))
        for column in columns:
            column.solution.configurations = ()
        preliminary_columns = []
        preliminary_seen = set()
        for column in columns:
            if column.task_id in preliminary_seen:
                continue
            preliminary_seen.add(column.task_id)
            preliminary_columns.append(column)
        preliminary_columns, preliminary_capacities, _preliminary_atoms, preliminary_endpoints = (
            attach_exact_resource_loads(
                global_instance, plans, preliminary_columns, exact_only=True,
                return_endpoints=True,
            )
        )
        preliminary_selected, preliminary_objective, _ = _greedy_select(
            global_instance,
            preliminary_columns,
            preliminary_capacities,
            args.run_seed,
            disabled_rankings=(() if args.disable_initial_ranking is None else (args.disable_initial_ranking,)),
            selection_feasible=selection_user_switch_oracle(
                global_instance, preliminary_columns
            ),
        )
        preliminary_served = {
            preliminary_columns[index].task_id for index in preliminary_selected
        }
        # Committed resource load of the preliminary plan: the exact (atom-granular)
        # loads summed over the greedy-selected columns.  The shared-aware
        # completability scorer subtracts these from each candidate window to obtain
        # the true residual capacity the enrichment search can still exploit.
        committed_loads: dict[tuple, float] = defaultdict(float)
        for _index in preliminary_selected:
            for _key, _amount in preliminary_columns[_index].loads.items():
                committed_loads[_key] += _amount
        # Targeted-enrichment ranking criteria.
        # 'weight_x_slack' scores unserved tasks by weight times access-window
        # slack (usable window seconds / required service seconds, capped) so the
        # scarce enrichment budget goes to high-value tasks that are actually
        # feasible to complete.  Window availability is read from the same
        # task--route geometry used by planning (one-time, cached per task).
        # 'weight_x_completability' instead scores each unserved task by weight
        # times the best optimistic provider bound ratio under the frozen plan
        # (max over providers of bound/demand, capped at 1.0).  This measures
        # whether the current commitments can actually deliver the task, which is
        # the real determinant of "easy to complete": a task with a large raw
        # window is useless if every relay is already committed during it.  The
        # same score is fed into the rich-pool job order so the time-bounded pool
        # spends its budget on these high-value completable tasks rather than the
        # pure priority-weight order.
        rich_task_priority: dict[str, float] | None = None
        if args.rich_selection_strategy == "weight_x_slack":
            _rich_scores: dict[str, float] = {}
            for task in global_instance.tasks:
                if task.task_id in preliminary_served:
                    continue
                if task.kind == "volume":
                    required_s = task.required_volume_mbit / max(
                        task.minimum_rate_mbps, EPS
                    )
                else:
                    required_s = task.required_duration_s
                usable_s = 0.0
                for _event, _win in indexed_task_windows(global_instance, task):
                    usable_s += max(0.0, _win.end_s - _win.start_s)
                slack = usable_s / max(required_s, EPS)
                _rich_scores[task.task_id] = float(task.weight) * min(slack, 10.0)
            _rich_order_key = lambda item: (
                -_rich_scores.get(item.task_id, 0.0), item.task_id,
            )
            stage_times["rich_selection_strategy"] = "weight_x_slack"
            stage_times["rich_slack_scored_tasks"] = len(_rich_scores)
        elif args.rich_selection_strategy == "weight_x_completability":
            # Default priority is plain weight so alternative-quota served tasks
            # preserve relative order; unserved tasks are prioritized by
            # weight x completability so the scarce budget favours tasks the
            # frozen plan can actually deliver.
            _rich_scores = {
                task.task_id: float(task.weight) for task in global_instance.tasks
            }
            _provider_task_maps = {
                provider: {task.task_id: task for task in instance.tasks}
                for provider, instance in local_instances.items()
            }
            _wxc_ratios: list[float] = []
            for task in global_instance.tasks:
                if task.task_id in preliminary_served:
                    continue
                demand = (
                    task.required_volume_mbit
                    if task.kind == "volume"
                    else task.required_duration_s
                )
                best_ratio = 0.0
                for provider in provider_ids:
                    local = local_instances[provider]
                    local_task = _provider_task_maps[provider].get(task.task_id)
                    if local_task is None:
                        continue
                    provider_is_ground = bool(local.routes) and all(
                        (route.path_kind or "").strip().lower() == "ground_direct"
                        for route in local.routes
                    )
                    if provider_is_ground and task.kind != "volume":
                        continue
                    bound = _shared_aware_provider_upper_bound(
                        local, provider, local_task, plans[provider],
                        int(getattr(local_task, "max_fragments", 3)),
                        committed_loads, preliminary_endpoints,
                    )
                    ratio = bound / max(demand, EPS)
                    best_ratio = max(best_ratio, ratio)
                capped = min(best_ratio, 1.0)
                _rich_scores[task.task_id] = float(task.weight) * capped
                _wxc_ratios.append(capped)
            rich_task_priority = _rich_scores
            _rich_order_key = lambda item: (
                -_rich_scores.get(item.task_id, 0.0), item.task_id,
            )
            stage_times["rich_selection_strategy"] = "weight_x_completability"
            stage_times["rich_completability_scored_tasks"] = len(_wxc_ratios)
            # Telemetry for the selective-enrichment ablation: how much the
            # completability factor re-weights the frontier versus plain weight.
            if _wxc_ratios:
                stage_times["rich_completability_ratio_min"] = min(_wxc_ratios)
                stage_times["rich_completability_ratio_mean"] = (
                    sum(_wxc_ratios) / len(_wxc_ratios)
                )
                stage_times["rich_completability_ratio_max"] = max(_wxc_ratios)
                stage_times["rich_completability_tasks_below_half"] = sum(
                    1 for r in _wxc_ratios if r < 0.5
                )
                # Bucket counts so the ablation shows how strongly the shared-aware
                # factor re-weights the enrichment frontier versus plain weight.
                for _label, _threshold in (
                    ("lt095", 0.95), ("lt090", 0.90),
                    ("lt075", 0.75), ("lt050", 0.50),
                ):
                    stage_times[f"rich_completability_ratio_{_label}"] = sum(
                        1 for r in _wxc_ratios if r < _threshold
                    )
            stage_times["rich_completability_served_defaults"] = (
                len(_rich_scores) - len(_wxc_ratios)
            )
        else:
            _rich_order_key = lambda item: (
                -float(item.weight), item.deadline_s, item.task_id,
            )
            stage_times["rich_selection_strategy"] = "weight"
        unserved_order = [
            task.task_id
            for task in sorted(global_instance.tasks, key=_rich_order_key)
            if task.task_id not in preliminary_served
        ]
        global_weight_order = [
            task.task_id
            for task in sorted(
                global_instance.tasks,
                key=lambda item: (-float(item.weight), item.deadline_s, item.task_id),
            )
        ]
        rich_cap = 0 if "rich" in ablated else max(0, int(args.rich_task_cap))
        # Small scenes benefit from alternative patterns for already served
        # high-value tasks (they unlock swaps); on large scenes those jobs dilute
        # the much larger unfinished frontier.  Both branches are deterministic
        # and recorded in the run telemetry.
        alternative_quota = (
            min(rich_cap, max(8, rich_cap // 4))
            if rich_cap and len(global_instance.tasks) <= 300
            else 0
        )
        targeted_quota = max(0, rich_cap - alternative_quota)
        rich_task_ids = list(unserved_order[:targeted_quota])
        for task_id in global_weight_order[:alternative_quota]:
            if task_id not in rich_task_ids:
                rich_task_ids.append(task_id)
        for task_id in unserved_order[targeted_quota:]:
            if len(rich_task_ids) >= rich_cap:
                break
            if task_id not in rich_task_ids:
                rich_task_ids.append(task_id)
        stage_times["preliminary_incumbent_s"] = time.monotonic() - stage_start
        stage_times["preliminary_incumbent_cpu_s"] = time.process_time() - stage_cpu_start
        stage_times["preliminary_objective"] = preliminary_objective
        stage_times["preliminary_selected_tasks"] = len(preliminary_served)
        stage_times["rich_tasks_requested"] = len(rich_task_ids)
        stage_times["rich_targeted_quota"] = targeted_quota
        stage_times["rich_alternative_quota"] = alternative_quota
        stage_start = time.monotonic()
        stage_cpu_start = time.process_time()
        placement_modes = tuple(
            item.strip() for item in args.placements.split(",") if item.strip()
        )
        # Certificate generation is followed by parent-side materialisation and
        # strict single-column validation.  On large scenes that tail is material
        # (roughly proportional to logical jobs times placement anchors), so the
        # generation pool must stop before the overall catalogue cutoff.  This is
        # a workload-derived reserve, not a scenario-specific cap: completed jobs
        # are retained and only work that has not started is truncated.
        rich_materialization_reserve_s = min(
            50.0,
            max(
                12.0,
                0.05
                * max(1, int(FORMAL_RICH_JOB_CAP))
                * max(1, len(placement_modes)),
            ),
        )
        rich_generation_deadline = max(
            stage_start,
            enrichment_deadline - rich_materialization_reserve_s,
        )
        # M2: with --m2-deterministic-rich the generation pool may run to the full
        # catalogue budget instead of stopping at the generation deadline, so the
        # complete deterministic job list (bounded by job_cap) materializes and the
        # catalogue no longer depends on machine load.  Materialisation must still
        # receive a dedicated window after generation, so both deadlines move
        # together and the tail is capped at the catalogue cutoff; otherwise the
        # results loop would break the instant generation finished and the pool
        # would return empty.
        _rich_deadline = rich_generation_deadline
        _rich_mat_deadline = enrichment_deadline
        if args.m2_deterministic_rich:
            _rich_deadline = enrichment_deadline
            _rich_mat_deadline = min(
                catalogue_deadline,
                enrichment_deadline + rich_materialization_reserve_s,
            )
        stage_times["rich_materialization_reserve_s"] = rich_materialization_reserve_s
        stage_times["rich_generation_deadline_s"] = rich_generation_deadline - started
        stage_times["rich_deadline_s"] = _rich_deadline - started
        stage_times["rich_mat_deadline_s"] = _rich_mat_deadline - started
        stage_times["rich_deterministic_m2"] = bool(args.m2_deterministic_rich)
        if rich_cap:
            rich, rich_pool_stats = _enrich_joint_pool(
                global_instance, local_instances, plans, provider_ids,
                args.pool_workers, args.pool_task_time_s,
                rich_cap,
                deadline=_rich_deadline,
                task_ids=rich_task_ids,
                placements=placement_modes,
                deterministic=args.deterministic_catalogue,
                job_cap=FORMAL_RICH_JOB_CAP,
                certificate_node_limit=FORMAL_CERTIFICATE_NODE_LIMIT,
                enrichment_pattern_cap=DEFAULT_ENRICHMENT_PATTERN_CAP,
                materialization_deadline=_rich_mat_deadline,
                task_priority=rich_task_priority,
            )
        else:
            rich = []
            rich_pool_stats = dict(requested=0, submitted=0, completed=0, cancelled=0,
                failed=0, expired=False, complete=True, statuses={},
                skipped_reason="rich_disabled")
        columns.extend(rich)
        stage_times["rich_pool_s"] = time.monotonic() - stage_start
        stage_times["rich_pool_cpu_s"] = time.process_time() - stage_cpu_start
        stage_times["rich_columns"] = len(rich)
        stage_times["rich_pool_stats"] = rich_pool_stats
        # Exact indexing consumes the shared provider plans directly.  Catalogue
        # columns no longer need to retain any per-column copy of the full plan.
        for column in columns:
            column.solution.configurations = ()
        n_before = len(columns)
        if getattr(args, "catalogue_cap", None) is not None and args.catalogue_cap > 0:
            catalogue_task_cap = int(args.catalogue_cap)
        else:
            catalogue_task_cap = max(
                2,
                min(int(args.columns_per_task), 8),
            )
        stage_start = time.monotonic()
        stage_cpu_start = time.process_time()
        columns = _cap_catalogue_columns(
            columns,
            task_cap=catalogue_task_cap,
        )
        stage_times["catalogue_task_cap"] = catalogue_task_cap
        stage_times["catalogue_columns_before_filter"] = len(columns)
        columns = _strict_filter_columns(
            global_instance,
            columns,
            deadline=None if args.deterministic_catalogue else work_deadline,
        )
        n_after = len(columns)
        catalogue_task_ids = {column.task_id for column in columns}
        stage_times["catalogue_tasks_covered"] = len(catalogue_task_ids)
        stage_times["catalogue_volume_tasks_covered"] = sum(
            task_kind.get(task_id) == "volume" for task_id in catalogue_task_ids
        )
        stage_times["catalogue_duration_tasks_covered"] = sum(
            task_kind.get(task_id) != "volume" for task_id in catalogue_task_ids
        )
        stage_times["catalogue_filter_s"] = time.monotonic() - stage_start
        stage_times["catalogue_filter_cpu_s"] = time.process_time() - stage_cpu_start
        # Endpoint-refined capacities below are the authoritative strict search
        # model. Rebuilding the full event-integrated capacity map would add
        # 18 seconds on B01-N600 and duplicated the same SA/MA/terminal limits.
        # Completion feasibility is intrinsic to each validated column.
        capacities = {}
        stage_times["event_capacity_s"] = 0.0
        # Use the same endpoint-refined resource index as the validated catalogue
        # and strict final audit.  This keeps MA preparation intervals, SA setup,
        # terminal conflicts, and instantaneous MA loads identical across search
        # and reference paths.
        stage_start = time.monotonic()
        stage_cpu_start = time.process_time()
        full_model_columns, full_model_capacities, exact_atomic_count = attach_exact_resource_loads(
            global_instance, plans, columns, exact_only=True
        )
        columns, capacities = _project_model_scope(
            full_model_columns, full_model_capacities, args.model_scope
        )
        catalogue_fingerprint = _catalogue_fingerprint(full_model_columns)
        stage_times["exact_index_s"] = time.monotonic() - stage_start
        stage_times["exact_index_cpu_s"] = time.process_time() - stage_cpu_start
        stage_times["model_scope"] = args.model_scope
        stage_times["full_model_resource_key_count"] = len(full_model_capacities)
        stage_times["nominal_resource_key_count"] = len(capacities)
    else:
        # Restore the shared catalogue directly; no disposable construction.
        rich = []
        available_base_jobs = 0
        base_pool_budget_s = 0.0
        pool_stats = dict(requested=0, submitted=0, completed=0, failed=0,
            expired=False, complete=True, skipped_reason="shared_stage1")
        retry_stats = dict(pool_stats)
        rich_pool_stats = dict(pool_stats, statuses={})
        stage_times["replay_catalogue_construction_skipped"] = True
    reused_stage1 = None
    if args.stage1_artifact is not None:
        restore_started = time.monotonic()
        reused_stage1 = _load_stage1_artifact(args.stage1_artifact)
        stage_times["stage1_artifact_load_s"] = time.monotonic() - restore_started
        variant = dict(access_resources=args.access_resources, disabled_initial_ranking=args.disable_initial_ranking)
        if reused_stage1.get("variant_parameters", dict(access_resources="full", disabled_initial_ranking=None)) != variant:
            raise ValueError("Stage-I artifact construction variant does not match the run")
        current_inputs = _run_fingerprint(args, task_path=task_path, ground_path=ground_path)["inputs_sha256"]
        if reused_stage1.get("input_fingerprint") != current_inputs:
            raise ValueError("Stage-I artifact input hashes do not match the current instance")
        if reused_stage1["scenario"] != args.scenario:
            raise ValueError("Stage-I artifact scenario does not match the run")
        if int(reused_stage1["input_seed"]) != int(args.input_seed):
            raise ValueError("Stage-I artifact input seed does not match the run")
        if int(reused_stage1["run_seed"]) != int(args.run_seed):
            raise ValueError("Stage-I artifact run seed does not match the run")
        if int(reused_stage1["max_fragments"]) != _effective_max_fragments(args):
            raise ValueError("Stage-I artifact fragment limit does not match the run")
        if (
            reused_stage1.get("provider_plan_artifact_sha256")
            and reused_stage1["provider_plan_artifact_sha256"]
            != effective_provider_plan_artifact.content_fingerprint
        ):
            raise ValueError("Stage-I artifact provider-plan fingerprint mismatch")
        full_model_columns = tuple(reused_stage1["columns"])
        full_model_capacities = dict(reused_stage1["capacities"])
        columns = full_model_columns
        capacities = full_model_capacities
        catalogue_fingerprint = str(reused_stage1["catalogue_fingerprint"])
        exact_atomic_count = int(reused_stage1["exact_atomic_resource_count"])
        for name, value in original_caps.items():
            setattr(args, name, value)
        ablated = requested_ablated
        stage_times["shared_stage1_original_stage_times"] = reused_stage1["stage_times"]
        stage_times["catalogue_task_cap"] = reused_stage1["stage_times"].get("catalogue_task_cap", args.catalogue_cap)
        stage_times["stage1_reused"] = True
        stage_times["stage1_artifact"] = str(args.stage1_artifact)
        stage_times["stage1_original_elapsed_s"] = float(
            reused_stage1["stage1_elapsed_s"]
        )
        residual = remaining_budget_s(args.max_runtime_s, reused_stage1["stage1_elapsed_s"])
        if args.stage2_budget_s is None:
            args.stage2_budget_s = residual
        else:
            args.stage2_budget_s = min(args.stage2_budget_s, residual)
        # Exclude test-harness deserialization I/O from the algorithm's residual
        # Stage-II search allowance so shared-catalogue replay matches end-to-end
        # Stage-II wall time identically across all paired methods.
        replay_setup_overhead_s = time.monotonic() - started
        stage_times["replay_setup_overhead_s"] = replay_setup_overhead_s
        effective_started = started + replay_setup_overhead_s
        run_allowance_s = float(args.stage2_budget_s)
        deadline = effective_started + run_allowance_s
        safety_margin_s = min(finalization_reserve_s(args.max_runtime_s), run_allowance_s)
        work_deadline = max(effective_started, deadline - safety_margin_s)
    else:
        replay_setup_overhead_s = 0.0
        effective_started = started
        stage_times["stage1_reused"] = False
    weights = {task.task_id: float(task.weight) for task in global_instance.tasks}
    by_task = defaultdict(list)
    for column_id, column in enumerate(columns):
        by_task[column.task_id].append(column_id)

    # 1. Greedy incumbent.
    stage_start = time.monotonic()
    stage_cpu_start = time.process_time()
    switching_feasible = selection_user_switch_oracle(global_instance, columns)
    pair_conflicts = None
    if reused_stage1 is not None:
        selected = tuple(reused_stage1["selected"])
        objective = float(reused_stage1["initial_objective"])
        dropped = []
        errors = []
    else:
        selected, objective, _orders = _greedy_select(
            global_instance,
            columns,
            capacities,
            args.run_seed,
            random_starts=args.initial_random_starts,
            disabled_rankings=(() if args.disable_initial_ranking is None else (args.disable_initial_ranking,)),
            selection_feasible=switching_feasible,
        )
        selected, objective, dropped, errors = _strict_repair_selection(
            global_instance, plans, columns, selected, weights,
            strict_validation=args.model_scope == "full",
        )
    stage_times["initial_selection_s"] = time.monotonic() - stage_start
    stage_times["initial_selection_cpu_s"] = time.process_time() - stage_cpu_start
    stage_times["initial_objective"] = float(objective)
    stage_times["initial_selected_fingerprint"] = _selection_fingerprint(selected)
    if reused_stage1 is not None:
        expected_selected = tuple(reused_stage1["selected"])
        expected_objective = float(reused_stage1["initial_objective"])
        if tuple(selected) != expected_selected or abs(objective - expected_objective) > 1e-8:
            raise ValueError("reused Stage-I initial solution changed during load")
        if _selection_fingerprint(selected) != reused_stage1["initial_selected_fingerprint"]:
            raise ValueError("reused Stage-I selected-pattern fingerprint changed during load")
        if _catalogue_fingerprint(full_model_columns, restored=True) != catalogue_fingerprint:
            raise ValueError("reused Stage-I catalogue fingerprint changed during load")
    solution = _combine_global(global_instance, plans, columns, selected)
    best = (selected, objective, solution, errors)
    repair_drops = list(dropped)
    stage_times["stage1_cpu_s"] = time.process_time() - process_cpu_started
    stage_times["stage1_elapsed_s"] = float(reused_stage1["stage1_elapsed_s"]) if reused_stage1 is not None else time.monotonic() - started
    if reused_stage1 is not None:
        # Align Stage-II start to the exact post-Stage-I point so replay setup
        # (artifact load, switch oracle, fingerprint check, combine) is excluded.
        replay_setup_overhead_s = time.monotonic() - started
        stage_times["replay_setup_overhead_s"] = replay_setup_overhead_s
        effective_started = started + replay_setup_overhead_s
        deadline = effective_started + run_allowance_s
        work_deadline = max(effective_started, deadline - safety_margin_s)
    convergence = [{"elapsed_s": time.monotonic() - effective_started,
                    "objective": objective, "event": "initial"}]

    stage1_export = None
    if args.export_stage1_artifact is not None:
        stage1_export = dict(
            args=args,
            columns=full_model_columns,
            capacities=full_model_capacities,
            selected=tuple(selected),
            objective=objective,
            catalogue_fingerprint=catalogue_fingerprint,
            stage_times=dict(stage_times),
            exact_atomic_count=exact_atomic_count,
            provider_plan_artifact_sha256=effective_provider_plan_artifact.content_fingerprint,
            stage1_elapsed_s=stage_times["stage1_elapsed_s"],
            total_task_weight=sum(float(t.weight) for t in global_instance.tasks),
            initial_full_model_feasible=not errors,
        )
        if args.export_stage1_only:
            stage1_export["input_fingerprint"] = _run_fingerprint(args, task_path=task_path, ground_path=ground_path)["inputs_sha256"]
            _write_stage1_artifact(args.export_stage1_artifact, **stage1_export)
            print(json.dumps({
                "scenario": args.scenario,
                "run_seed": args.run_seed,
                "catalogue_fingerprint": catalogue_fingerprint,
                "column_count": len(full_model_columns),
                "initial_objective": objective,
                "artifact": str(args.export_stage1_artifact),
            }, indent=2))
            return

    if args.diagnose_frozen_catalogue_rmp:
        report, _strict_selected = _solve_frozen_catalogue_rmp(
            global_instance,
            plans,
            columns,
            capacities,
            selected,
            weights,
            time_limit_s=args.rmp_time_limit_s,
            output_dir=args.output_dir,
            diagnostic_only=True,
        )
        print(json.dumps(report, indent=2))
        return
    stage_times["stage2_available_before_search_s"] = max(0.0, work_deadline - time.monotonic())
    if reused_stage1 is not None:
        stage_times["replay_setup_s"] = time.monotonic() - started
    # 2. Stage-II iterative improvement.  One outer iteration applies one
    # bounded cycle of the catalogue-level neighborhood operators to the
    # current incumbent.
    logs = []
    stage2_rows = []
    exchange_totals = Counter()
    reselection_elapsed_s = 0.0
    reselection_cpu_s = 0.0
    stage2_iterations_completed = 0
    stage2_iterations_attempted = 0
    stage2_deadline_hit = False
    # D-UCB is itself the persistent Stage-II control loop.  It must be
    # initialized exactly once so discounted statistics and warm-up state are
    # preserved across outer iterations.
    stage2_controller_runs = 0
    shared_policy_stats = None
    final_audit = StrictAudit()
    if args.stage2_policy == "segment" and "stage2" not in ablated:
        from drs_model.segment_neighborhood import run_segment_search
        policy_started = time.monotonic()
        policy_cpu_started = time.process_time()
        solution, shared_policy_stats = run_segment_search(global_instance, solution, columns,
            seed=args.run_seed, deadline=work_deadline, scales=_ruin_scales(len(global_instance.tasks)),
            discount=args.ducb_discount, exploration=args.ducb_exploration,
            batch=args.aos_ruin_batch, time_slice_s=args.aos_time_slice_s)
        rebuilt = []
        for task_id in sorted(solution.completed_tasks):
            task_solution = V4Solution(configurations=solution.configurations,
                volume_services=tuple(s for s in solution.volume_services if s.task_id == task_id),
                continuous_services=tuple(s for s in solution.continuous_services if s.task_id == task_id),
                completed_tasks={task_id})
            rebuilt.append(PlanColumn("segment-reconstructed", task_id, task_solution, {}))
        columns, capacities, exact_atomic_count = attach_exact_resource_loads(
            global_instance, plans, rebuilt, exact_only=True)
        full_model_columns, full_model_capacities = columns, capacities
        selected = tuple(range(len(columns)))
        objective = sum(weights[c.task_id] for c in columns)
        errors = final_audit.validate(global_instance, solution)
        best = (selected, objective, solution, errors)
        convergence.extend({**p, "elapsed_s": policy_started-started+p["elapsed_s"]}
            for p in shared_policy_stats["convergence"] if p["event"] == "improvement")
        reselection_elapsed_s = time.monotonic()-policy_started
        reselection_cpu_s = time.process_time()-policy_cpu_started
        use_ducb = use_controller = False
    elif args.stage2_policy in {"ga", "alns", "gu_tfh_ialns", "wang_vns"} and "stage2" not in ablated:
        policy_started = time.monotonic()
        policy_cpu_started = time.process_time()
        _pol_params = (
            json.loads(args.shared_baseline_config.read_text())["method_parameters"][args.stage2_policy]
            if args.stage2_policy in {"ga", "alns"} else None
        )
        selected, objective, shared_policy_stats = _shared_baseline_search(
            args.stage2_policy, global_instance, columns, capacities, selected,
            args.run_seed, work_deadline, selection_feasible=switching_feasible,
            parameters=_pol_params)
        shared_policy_stats["parameter_config_sha256"] = _file_sha256(args.shared_baseline_config)
        convergence.extend({**p, "elapsed_s": policy_started - started + p["elapsed_s"]}
                           for p in shared_policy_stats["convergence"] if p["event"] == "improvement")
        solution = _combine_global(global_instance, plans, columns, selected)
        errors = final_audit.validate(global_instance, solution)
        best = (selected, objective, solution, errors)
        reselection_elapsed_s = time.monotonic() - policy_started
        reselection_cpu_s = time.process_time() - policy_cpu_started
        use_ducb = False
        use_controller = False
    stage2_loop_limit = (0 if "stage2" in ablated or shared_policy_stats is not None
                         else (1 if use_controller else FORMAL_STAGE2_ITERATIONS))
    for stage2_iteration in range(stage2_loop_limit):
        if time.monotonic() >= work_deadline:
            stage2_deadline_hit = True
            break
        stage2_iterations_attempted += 1
        iteration_started = time.monotonic()
        incumbent_before = objective
        count_before = len(selected)
        iteration_snapshot = (selected, objective, solution, best)
        repair_drop_count_before = len(repair_drops)

        served_tasks = {columns[i].task_id for i in selected}
        new_task_order = sorted(
            (t for t in global_instance.tasks if t.task_id not in served_tasks),
            key=lambda t: (-weights[t.task_id], t.task_id),
        )

        reselection_started = time.monotonic()
        reselection_cpu_started = time.process_time()
        if use_controller:
            stage2_controller_runs += 1
            neighborhood_selected, _neighborhood_objective, exchange_stats = (
                _adaptive_reselect(
                    global_instance,
                    columns,
                    capacities,
                    args.run_seed + 1009 * stage2_iteration,
                    neighborhood_size=args.neighborhood_size,
                    deadline=work_deadline,
                    selection_feasible=switching_feasible,
                    ejection_enabled=(
                        FORMAL_EJECTION_ITERATIONS > 0
                        and "ejection" not in ablated
                    ),
                    ruin_enabled=(
                        FORMAL_RUIN_ITERATIONS > 0 and "ruin" not in ablated
                    ),
                    shift_enabled=(
                        FORMAL_SHIFT_ITERATIONS > 0 and "shift" not in ablated
                    ),
                    initial_selected=selected,
                    ejection_batch=args.aos_ejection_batch,
                    ruin_batch=args.aos_ruin_batch,
                    shift_batch=args.aos_shift_batch,
                    ducb_exploration=args.ducb_exploration,
                    ducb_discount=args.ducb_discount,
                    time_slice_s=args.aos_time_slice_s,
                    search_ejection_cap=FORMAL_EJECTION_CAP,
                    pair_conflicts=pair_conflicts,
                    task_gain_reward=args.ducb_task_gain_reward,
                    only_arm=args.aos_only_arm,
                    target_objective=args.target_objective,
                    selection_rule="ducb" if use_ducb else "cycle",
                )
            )
        else:
            neighborhood_selected, _neighborhood_objective, exchange_stats = _reselect(
                global_instance,
                columns,
                capacities,
                args.run_seed + 1009 * stage2_iteration,
                FORMAL_RUIN_ITERATIONS,
                neighborhood_size=args.neighborhood_size,
                deadline=work_deadline,
                shift_iterations=FORMAL_SHIFT_ITERATIONS,
                selection_feasible=switching_feasible,
                ejection_iterations=FORMAL_EJECTION_ITERATIONS,
                search_ejection_cap=FORMAL_EJECTION_CAP,
                initial_selected=(
                    selected if args.adaptive_operator_selection else None
                ),
                ablated=ablated,
                pair_conflicts=pair_conflicts,
            )
        reselection_elapsed = time.monotonic() - reselection_started
        reselection_cpu_s += time.process_time() - reselection_cpu_started
        reselection_elapsed_s += reselection_elapsed
        for key, value in exchange_stats.items():
            if key != "deadline_hit" and isinstance(value, (int, float)):
                exchange_totals[key] += value
        repaired, repaired_objective, dropped, reselect_errors = (
            _strict_repair_selection(
                global_instance, plans, columns, neighborhood_selected, weights,
                strict_validation=args.model_scope == "full",
                audit=final_audit,
            )
        )
        if not reselect_errors and (
            repaired_objective > objective + 1e-9
            or (
                abs(repaired_objective - objective) <= 1e-9
                and len(repaired) > len(selected)
            )
        ):
            selected, objective = repaired, repaired_objective
            solution = _combine_global(
                global_instance, plans, columns, selected
            )
            best = (selected, objective, solution, [])
            repair_drops.extend(dropped)

        iteration_complete = not exchange_stats.get("deadline_hit", False)
        candidate_objective = objective
        candidate_count = len(selected)
        if not iteration_complete:
            # A time-bounded outer iteration is transactional: partial work is
            # telemetry only and must not alter the reported incumbent.
            selected, objective, solution, best = iteration_snapshot
            del repair_drops[repair_drop_count_before:]
        elif not reselect_errors:
            for point in exchange_stats.get("convergence", []):
                if point["objective"] > convergence[-1]["objective"] + 1e-9 and point["objective"] <= objective + 1e-9:
                    convergence.append({**point, "elapsed_s": reselection_started - started + point["elapsed_s"]})
            if objective > convergence[-1]["objective"] + 1e-9:
                convergence.append({"elapsed_s": time.monotonic() - started,
                                    "objective": objective, "event": "improvement"})
        stage2_rows.append({
            "iteration": stage2_iteration + 1,
            "objective_before": incumbent_before,
            "objective_after": objective,
            "candidate_objective_before_rollback": candidate_objective,
            "selected_before": count_before,
            "selected_after": len(selected),
            "candidate_selected_before_rollback": candidate_count,
            "reselection_s": reselection_elapsed,
            "exchange_stats": exchange_stats,
            "complete": iteration_complete,
            "elapsed_s": time.monotonic() - iteration_started,
        })
        if not iteration_complete:
            stage2_deadline_hit = True
            break
        stage2_iterations_completed += 1

    stage_times["reselection_s"] = reselection_elapsed_s
    stage_times["reselection_cpu_s"] = reselection_cpu_s
    stage_times["exchange_stats"] = {
        **dict(sorted(exchange_totals.items())),
        "deadline_hit": stage2_deadline_hit,
    }
    stage_times["stage2_iteration_safety_cap"] = FORMAL_STAGE2_ITERATIONS
    stage_times["stage2_iterations_attempted"] = stage2_iterations_attempted
    stage_times["stage2_iterations_completed"] = stage2_iterations_completed
    stage_times["stage2_iterations"] = stage2_rows
    stage_times["controller_runs_completed"] = stage2_controller_runs

    selected, objective, solution, errors = best
    nominal_full_errors = final_audit.validate(global_instance, solution)
    if args.model_scope == "full":
        validated_selected = tuple(selected)
        validated_objective = float(objective)
        validated_solution = solution
        validated_errors = list(nominal_full_errors)
    else:
        validated_selected, validated_objective = _full_model_repair_subset(
            global_instance,
            plans,
            full_model_columns,
            selected,
            full_model_capacities,
            weights,
        )
        validated_solution = _combine_global(
            global_instance, plans, full_model_columns, validated_selected
        )
        validated_errors = validate_joint_solution(
            global_instance, validated_solution
        )
        # Relaxed resource-scope ablations: the nominal schedule is
        # intentionally allowed to violate the full model, while the runner
        # remains successful and reports the independently repaired schedule.
        errors = []
    completed_volume = sum(
        task_kind.get(task_id) == "volume" for task_id in solution.completed_tasks
    )
    completed_duration = len(solution.completed_tasks) - completed_volume
    total_weight = sum(float(task.weight) for task in global_instance.tasks)
    validated_completed_volume = sum(
        task_kind.get(task_id) == "volume"
        for task_id in validated_solution.completed_tasks
    )
    validated_completed_duration = (
        len(validated_solution.completed_tasks) - validated_completed_volume
    )
    model_scope_validation = {
        "scope": args.model_scope,
        "nominal_objective": float(objective),
        "nominal_weighted_completion_rate": objective / max(total_weight, 1e-9),
        "nominal_task_completion_rate": len(solution.completed_tasks) / max(1, len(global_instance.tasks)),
        "nominal_full_model_error_count": len(nominal_full_errors),
        "nominal_full_model_error_counts": _validation_error_counts(nominal_full_errors),
        "nominal_full_model_errors_sample": list(nominal_full_errors[:20]),
        "validated_objective": float(validated_objective),
        "validated_weighted_completion_rate": validated_objective / max(total_weight, 1e-9),
        "validated_task_completion_rate": len(validated_solution.completed_tasks) / max(1, len(global_instance.tasks)),
        "validated_full_model_error_count": len(validated_errors),
        "validated_full_model_error_counts": _validation_error_counts(validated_errors),
        "validated_full_model_errors_sample": list(validated_errors[:20]),
        "validated_selected_column_count": len(validated_selected),
        "validated_completed_volume_tasks": validated_completed_volume,
        "validated_completed_duration_tasks": validated_completed_duration,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if not args.summary_only:
        # Preserve semantic and provenance metadata in the published artifact.
        # The joint validator is strict independently of these flags, but external
        # consumers still need to know which model produced the schedule.
        solution_payload = {
            "configurations": [asdict(item) for item in solution.configurations],
            "volume_services": [asdict(item) for item in solution.volume_services],
            "continuous_services": [asdict(item) for item in solution.continuous_services],
            "completed_tasks": sorted(solution.completed_tasks),
            "metadata": dict(solution.metadata or {}),
        }
        solution_path = args.output_dir / "solution.json"
        solution_path.write_text(
            json.dumps(solution_payload, indent=2), encoding="utf-8"
        )
        validated_solution_payload = {
            "configurations": [asdict(item) for item in validated_solution.configurations],
            "volume_services": [asdict(item) for item in validated_solution.volume_services],
            "continuous_services": [asdict(item) for item in validated_solution.continuous_services],
            "completed_tasks": sorted(validated_solution.completed_tasks),
            "metadata": {
                **dict(validated_solution.metadata or {}),
                "model_scope_validation": model_scope_validation,
            },
        }
        validated_solution_path = args.output_dir / "full_model_validated_solution.json"
        validated_solution_path.write_text(
            json.dumps(validated_solution_payload, indent=2), encoding="utf-8"
        )
    # Include solution serialization in the reported end-to-end runtime.  The
    # old summary duplicated the multi-megabyte solution and measured elapsed
    # time before either write, understating the external wall by 4--5 s.
    run_fingerprint = _run_fingerprint(args, task_path=task_path, ground_path=ground_path)
    elapsed_s = time.monotonic() - started
    algorithm_elapsed_s = max(0.0, elapsed_s - replay_setup_overhead_s)
    process_cpu_s = time.process_time() - process_cpu_started
    common_stage1_s = float(reused_stage1["stage1_elapsed_s"]) if reused_stage1 is not None else 0.0
    charged_elapsed_s = common_stage1_s + algorithm_elapsed_s
    budget_compliant = runtime_budget_compliant(algorithm_elapsed_s, args.max_runtime_s, common_stage1_s)
    if not columns:
        errors = list(errors) + [
            "no strictly validated completion-pattern columns survived the deadline"
        ]
    deterministic_catalogue_errors = []
    catalogue_warnings = []
    catalogue_outcomes = {}
    if args.deterministic_catalogue:
        for label, stats in (("base", pool_stats), ("rich", rich_pool_stats)):
            failed = int(stats.get("failed", 0) or 0)
            requested = int(stats.get("requested", 0) or 0)
            completed = int(stats.get("completed", 0) or 0)
            expired = bool(stats.get("expired", False))
            if failed:
                catalogue_outcomes[label] = "worker_exception"
                deterministic_catalogue_errors.append(
                    f"{label} catalogue had {failed} failed worker jobs"
                )
            elif completed < requested and expired:
                catalogue_outcomes[label] = "deadline_truncated"
                catalogue_warnings.append(
                    f"{label} catalogue reached its phase deadline after "
                    f"{completed}/{requested} jobs"
                )
            elif completed < requested:
                catalogue_outcomes[label] = "incomplete"
                deterministic_catalogue_errors.append(
                    f"{label} catalogue stopped after {completed}/{requested} jobs "
                    "without a deadline-expiration record"
                )
            else:
                catalogue_outcomes[label] = "complete"
        unhealthy_rich_statuses = {
            status: count
            for status, count in rich_pool_stats.get("statuses", {}).items()
            if status not in {"success", "infeasible"}
        }
        if unhealthy_rich_statuses:
            deterministic_catalogue_errors.append(
                "rich jobs reported unhealthy statuses: "
                + json.dumps(unhealthy_rich_statuses, sort_keys=True)
            )
        errors = list(errors) + deterministic_catalogue_errors
    # Reaching the Stage-II deadline is the normal stopping rule.  Every fully
    # completed iteration commits atomically; an interrupted terminal
    # iteration is rolled back to its strictly validated entry incumbent.
    warnings = list(catalogue_warnings)
    if not budget_compliant:
        warnings.append("end-to-end runtime exceeded the declared budget")
    for label, stats in (
        ("base pool", pool_stats),
        ("base retry pool", retry_stats),
    ):
        if stats.get("failed", 0):
            errors.append(f"{label} had {stats['failed']} failed worker jobs")
    rich_failures = {
        key: value for key, value in rich_pool_stats.get("statuses", {}).items()
        if str(key).startswith("exception:")
    }
    if rich_failures:
        errors.append(f"rich pool had {len(rich_failures)} worker exception statuses")
    run_status = (
        "failed" if errors
        else "feasible_budget_overrun" if not budget_compliant
        else "degraded" if warnings
        else "finished"
    )
    ducb_arms = []
    if use_ducb:
        if FORMAL_RUIN_ITERATIONS > 0 and "ruin" not in ablated:
            ducb_arms.extend(
                f"ruin_{size}" for size in _ruin_scales(len(global_instance.tasks))
            )
        if FORMAL_EJECTION_ITERATIONS > 0 and "ejection" not in ablated:
            ducb_arms.append("single_ejection")
        if FORMAL_SHIFT_ITERATIONS > 0 and "shift" not in ablated:
            ducb_arms.append("alternative_shift")
    operator_batches_completed = int(exchange_totals.get("aos_batches", 0))
    stage_times.pop("run_started_monotonic", None)
    ducb_warmup_complete = bool(
        not use_ducb
        or not ducb_arms
        or (
            stage2_controller_runs == 1
            and operator_batches_completed >= len(ducb_arms)
            and bool(exchange_totals.get("aos_warmup_complete", 0))
        )
    )
    ducb_search_executed = bool(
        use_ducb
        and stage2_controller_runs == 1
        and operator_batches_completed > 0
    )
    payload = {
        "schema": "cp-ans-two-stage-summary-1.0",
        "scenario": args.scenario,
        "input_seed": args.input_seed,
        "run_seed": args.run_seed,
        "method": args.stage2_policy,
        "shared_policy_stats": shared_policy_stats,
        "convergence": convergence + [{"elapsed_s": elapsed_s, "objective": objective, "event": "final"}],
        "ablated_components": sorted(ablated),
        "model_scope": args.model_scope,
        "access_resources": args.access_resources,
        "disabled_initial_ranking": args.disable_initial_ranking,
        "task_count": len(global_instance.tasks),
        "relay_count": len(relay_ids),
        "ground_station_count": len(ground_ids),
        "configuration_plan_scope": "fixed_per_provider_selected_before_pattern_search",
        "search_limits": {
            "max_certificates": DEFAULT_ENRICHMENT_PATTERN_CAP,
            "certificate_node_limit": (
                FORMAL_CERTIFICATE_NODE_LIMIT
                if args.deterministic_catalogue else 30000
            ),
            "neighborhood_size": args.neighborhood_size,
            "split_window_cap": 8,
            "split_pattern_cap": DEFAULT_ENRICHMENT_PATTERN_CAP,
            "catalogue_task_cap": stage_times.get("catalogue_task_cap"),
            "initial_random_starts": args.initial_random_starts,
            "rich_task_cap": args.rich_task_cap,
            "rich_task_cap_source": rich_task_cap_source,
            "stage2_iteration_safety_cap": (
                None if use_controller else FORMAL_STAGE2_ITERATIONS
            ),
            "ruin_iterations": FORMAL_RUIN_ITERATIONS,
            "ruin_iterations_source": "explicit",
            "ejection_iterations": FORMAL_EJECTION_ITERATIONS,
            "shift_iterations": FORMAL_SHIFT_ITERATIONS,
            "adaptive_operator_selection": use_ducb,
            "ducb_exploration": args.ducb_exploration,
            "ducb_discount": args.ducb_discount,
            "aos_ejection_batch": args.aos_ejection_batch,
            "aos_ruin_batch": args.aos_ruin_batch,
            "aos_shift_batch": args.aos_shift_batch,
            "aos_time_slice_s": args.aos_time_slice_s,
            "ducb_task_gain_reward": args.ducb_task_gain_reward,
        },
        "provider_plan_selection": plan_selection,
        "provider_plan_artifact": {
            "path": str(args.provider_plan_artifact)
            if args.provider_plan_artifact is not None else None,
            "content_fingerprint": effective_provider_plan_artifact.content_fingerprint,
        },
        "provider_plan_artifact_fingerprint": effective_provider_plan_artifact.content_fingerprint,
        "provider_plan_artifact_sha256": run_fingerprint["provider_plan_artifact_sha256"],
        "provider_association_scope": (
            "fixed_task_to_provider"
            if fixed_provider_assignments is not None else "joint_provider_choice"
        ),
        "fixed_provider_assignment": {
            "path": str(args.fixed_provider_assignment)
            if args.fixed_provider_assignment is not None else None,
            "sha256": run_fingerprint["fixed_provider_assignment_sha256"],
            "task_count": len(fixed_provider_assignments)
            if fixed_provider_assignments is not None else None,
        },
        "catalogue_protocol": {
            "mode": (
                "shared_stage1_artifact" if reused_stage1 is not None else
                "deterministic_time_budgeted_caps"
                if args.deterministic_catalogue else "wall_clock_bounded"
            ),
            "python_hash_seed": os.environ.get("PYTHONHASHSEED"),
            "base_jobs_available": available_base_jobs,
            "base_job_cap": args.base_job_cap if args.deterministic_catalogue else None,
            "base_pool_budget_s": base_pool_budget_s,
            "catalogue_budget_fraction": DEFAULT_CATALOGUE_BUDGET_FRACTION,
            "catalogue_budget_s": catalogue_budget_s,
            "enrichment_pattern_cap": DEFAULT_ENRICHMENT_PATTERN_CAP,
            "rich_job_cap": FORMAL_RICH_JOB_CAP if args.deterministic_catalogue else None,
            "plan_selection_task_cap": (
                FORMAL_PLAN_SELECTION_TASK_CAP
                if args.deterministic_catalogue else None
            ),
            "complete": all(
                outcome == "complete" for outcome in catalogue_outcomes.values()
            ),
            "deadline_truncated": any(
                outcome == "deadline_truncated"
                for outcome in catalogue_outcomes.values()
            ),
            "outcomes": catalogue_outcomes,
            "healthy": not deterministic_catalogue_errors,
        },
        "stage2_protocol": {
            "mode": (
                f"shared_{args.stage2_policy}" if shared_policy_stats is not None else
                "reward_adaptive_single_controller"
                if use_ducb
                else "fixed_cycle_single_controller" if use_controller else "time_budgeted_outer_loop"
            ),
            "complete": (
                FORMAL_STAGE2_ITERATIONS == 0
                or stage2_iterations_completed > 0
            ),
            "atomic_iteration_commit": True,
            "atomic_batch_commit": True,
            "hard_deadline_s": work_deadline - started,
            "outer_iteration_safety_cap": (
                None if use_controller else FORMAL_STAGE2_ITERATIONS
            ),
            "outer_iterations_attempted": stage2_iterations_attempted,
            "outer_iterations_completed": stage2_iterations_completed,
            "controller_runs_completed": stage2_controller_runs,
            "active_arm_count": len(ducb_arms) if use_ducb else None,
            "operator_batches_completed": operator_batches_completed,
            "search_executed": ducb_search_executed if use_ducb else None,
            "warmup_complete": ducb_warmup_complete if use_ducb else None,
            "evidence_status": (
                "adequate" if ducb_warmup_complete
                else "insufficient_no_batches" if not ducb_search_executed
                else "insufficient_incomplete_warmup"
            ) if use_ducb else None,
            "improving_batches": int(
                exchange_totals.get("aos_improving_batches", 0)
            ),
            "terminal_batch_rolled_back": int(
                exchange_totals.get("aos_terminal_batch_rolled_back", 0)
            ),
            "terminal_iteration_complete": (
                not stage2_rows or bool(stage2_rows[-1]["complete"])
            ),
            "stage1_reused": bool(reused_stage1 is not None),
            "stage1_artifact": (
                str(args.stage1_artifact) if args.stage1_artifact is not None else None
            ),
            "stage2_budget_s": (
                float(args.stage2_budget_s) if args.stage1_artifact is not None else None
            ),
            "termination_reason": (
                (
                    stage2_rows[-1]["exchange_stats"].get(
                        "aos_termination_reason", "deadline_guard"
                    )
                    if use_ducb and stage2_rows
                    else "deadline" if stage2_deadline_hit else "safety_cap"
                )
            ),
            "target_objective": args.target_objective,
            "target_reached": (
                args.target_objective is not None
                and objective >= float(args.target_objective) - 1e-9
            ),
            "operator_cycle_per_iteration": (
                None if use_ducb else {
                    "single_ejection": FORMAL_EJECTION_ITERATIONS,
                    "ruin_recreate_per_size": FORMAL_RUIN_ITERATIONS,
                    "alternative_shift": FORMAL_SHIFT_ITERATIONS,
                }
            ),
            "operator_allocation": (
                {
                    "rule": "discounted_ucb_bounded_time_normalized_reward",
                    "reward_scale": (
                        "maximum_single_task_weight"
                        if args.ducb_task_gain_reward
                        else "maximum_task_weight_times_batch_iteration_cap"
                    ),
                    "arms": ducb_arms,
                    "warmup_pulls_per_active_arm": 1,
                    "exploration_zeta": args.ducb_exploration,
                    "discount_lambda": args.ducb_discount,
                    "micro_batches": {
                        "single_ejection": args.aos_ejection_batch,
                        "ruin_recreate": args.aos_ruin_batch,
                        "alternative_shift": args.aos_shift_batch,
                    },
                    "time_slice_s": args.aos_time_slice_s,
                }
                if use_ducb else None
            ),
        },
        "catalogue_fingerprint": catalogue_fingerprint,
        "initial_objective": float(stage_times.get("initial_objective", objective)),
        "initial_selected_fingerprint": stage_times.get("initial_selected_fingerprint"),
        "stage1_reused": bool(reused_stage1 is not None),
        "stage_times": stage_times,
        "base_pool_stats": pool_stats,
        "base_retry_pool_stats": retry_stats,
        "column_count": len(columns),
        "rich_column_count": len(rich),
        "selected_column_count": len(selected),
        "completed_volume_tasks": completed_volume,
        "completed_duration_tasks": completed_duration,
        "task_completion_rate": len(solution.completed_tasks) / max(1, len(global_instance.tasks)),
        "weighted_completion_rate": objective / max(total_weight, 1e-9),
        "total_task_weight": total_weight,
        "strict_repair_dropped_column_count": len(repair_drops),
        "strict_repair_dropped_columns": repair_drops,
        "exact_search_atomic_resource_count": exact_atomic_count,
        "objective": objective,
        "model_scope_validation": model_scope_validation,
        "final_audit_calls": final_audit.calls,
        "final_audit_reused": final_audit.hits,
        "status": run_status,
        "feasible": bool(not errors and columns and solution.completed_tasks),
        "full_model_feasible": bool(not validated_errors and validated_solution.completed_tasks),
        "errors": errors,
        "warnings": warnings,
        "elapsed_s": elapsed_s,
        "algorithm_elapsed_s": algorithm_elapsed_s,
        "replay_setup_overhead_s": replay_setup_overhead_s,
        "process_cpu_s": process_cpu_s,
        "charged_elapsed_s": charged_elapsed_s,
        "budget_accounting": {"total_budget_s": args.max_runtime_s,
                              "common_stage1_s": common_stage1_s,
                              "replay_setup_overhead_s": replay_setup_overhead_s,
                              "current_run_allowance_s": run_allowance_s,
                              "finalization_reserve_s": safety_margin_s,
                              "current_run_elapsed_s": elapsed_s,
                              "algorithm_elapsed_s": algorithm_elapsed_s,
                              "charged_elapsed_s": charged_elapsed_s,
                              "search_deadline_from_run_start_s": work_deadline - effective_started},
        "budget_s": args.max_runtime_s,
        "budget_compliant": budget_compliant,
        "run_fingerprint": run_fingerprint,
    }
    if not args.summary_only:
        payload.update({
            "solution_path": "solution.json",
            "solution_sha256": _file_sha256(solution_path),
            "validated_solution_path": "full_model_validated_solution.json",
            "validated_solution_sha256": _file_sha256(validated_solution_path),
        })
    if stage1_export is not None:
        export_started = time.monotonic()
        stage1_export["input_fingerprint"] = run_fingerprint["inputs_sha256"]
        _write_stage1_artifact(args.export_stage1_artifact, **stage1_export)
        payload["diagnostic_artifact_export_s"] = time.monotonic() - export_started
        payload["process_elapsed_including_diagnostics_s"] = time.monotonic() - started
    (args.output_dir / "summary.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps({
        "scenario": args.scenario, "objective": objective,
        "status": run_status,
        "feasible": bool(not errors and columns and solution.completed_tasks), "columns": len(columns),
        "rich_columns": len(rich), "selected": len(selected),
        "elapsed_s": round(elapsed_s, 1),
        "diagnostic_artifact_export_s": payload.get("diagnostic_artifact_export_s", 0.0),
    }, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
