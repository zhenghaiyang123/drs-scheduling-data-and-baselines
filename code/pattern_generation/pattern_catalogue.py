"""Portable, hash-checked shared catalogue artifacts for A0/A2 ablations."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from plan_signature import PlanColumn, _column_loads
from drs_model.solution import ConfigAssignment, ContinuousService, V4Solution, VolumeService
from drs_model.validator import validate_solution


SCHEMA = "cp-ans-pattern-catalogue-1.0"


def sha256_file(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _canonical_hash(payload):
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _column_payload(column):
    return {
        "plan_id": column.plan_id,
        "task_id": column.task_id,
        "volume_services": [asdict(item) for item in column.solution.volume_services],
        "continuous_services": [
            asdict(item) for item in column.solution.continuous_services
        ],
        "loads": [
            {"key": list(key), "amount": amount}
            for key, amount in sorted(column.loads.items(), key=lambda item: str(item[0]))
        ],
    }


def write_shared_catalogue(
    path,
    *,
    plan,
    baseline_plan,
    baseline_solution,
    task_path,
    seed,
    resource_id,
    task_count,
    max_fragments,
    catalogue_breadth,
    base_columns,
    certificate_columns,
    certificate_rows,
    generation_s,
):
    column_rows = [_column_payload(column) for column in [*base_columns, *certificate_columns]]
    catalogue_signature = _canonical_hash(column_rows)
    payload = {
        "schema": SCHEMA,
        "seed": seed,
        "resource_id": resource_id,
        "task_count": task_count,
        "max_fragments": max_fragments,
        "catalogue_breadth": catalogue_breadth,
        "task_path": str(task_path),
        "baseline_plan": str(baseline_plan),
        "baseline_solution": str(baseline_solution),
        "task_sha256": sha256_file(task_path),
        "baseline_plan_sha256": sha256_file(baseline_plan),
        "baseline_solution_sha256": sha256_file(baseline_solution),
        "plan_hash": _canonical_hash(plan),
        "configurations": [
            asdict(item)
            for item in next(iter([*base_columns, *certificate_columns])).solution.configurations
        ],
        "base_column_count": len(base_columns),
        "certificate_column_count": len(certificate_columns),
        "certificate_rows": certificate_rows,
        "generation_s": generation_s,
        "catalogue_signature": catalogue_signature,
        "columns": column_rows,
    }
    payload["artifact_hash"] = _canonical_hash(payload)
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def load_shared_catalogue(
    path,
    *,
    instance,
    plan,
    task_path,
    baseline_plan,
    baseline_solution,
    seed,
    resource_id,
    task_count,
    max_fragments,
    catalogue_breadth,
    validate_columns=True,
    trust_serialized_loads=False,
):
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    artifact_hash = payload.pop("artifact_hash", None)
    if artifact_hash != _canonical_hash(payload):
        raise ValueError("shared catalogue artifact hash mismatch")
    payload["artifact_hash"] = artifact_hash
    expected = {
        "schema": SCHEMA,
        "seed": seed,
        "resource_id": resource_id,
        "task_count": task_count,
        "max_fragments": max_fragments,
        "catalogue_breadth": catalogue_breadth,
        "task_sha256": sha256_file(task_path),
        "baseline_plan_sha256": sha256_file(baseline_plan),
        "baseline_solution_sha256": sha256_file(baseline_solution),
        "plan_hash": _canonical_hash(plan),
    }
    if any(payload.get(key) != value for key, value in expected.items()):
        raise ValueError("shared catalogue provenance mismatch")
    configurations = tuple(ConfigAssignment(**row) for row in payload["configurations"])
    columns = []
    for row in payload["columns"]:
        solution = V4Solution(
            configurations=configurations,
            volume_services=tuple(VolumeService(**item) for item in row["volume_services"]),
            continuous_services=tuple(
                ContinuousService(**item) for item in row["continuous_services"]
            ),
            completed_tasks={row["task_id"]},
            metadata={"source": row["plan_id"], "shared_artifact": str(path)},
        )
        if validate_columns:
            errors = validate_solution(instance, solution)
            if errors:
                raise RuntimeError(
                    f"invalid shared column {row['plan_id']}: {' | '.join(errors[:3])}"
                )
        serialized_loads = {
            tuple(item["key"]): item["amount"] for item in row["loads"]
        }
        recomputed_loads = (
            {
                tuple(item["key"]): item["amount"]
                for item in row["loads"]
            }
            if trust_serialized_loads
            else _column_loads(instance, solution)
        )
        load_keys = set(serialized_loads) | set(recomputed_loads)
        if any(
            abs(serialized_loads.get(key, 0.0) - recomputed_loads.get(key, 0.0))
            > 1e-8
            for key in load_keys
        ):
            raise ValueError(f"serialized load mismatch for {row['plan_id']}")
        columns.append(
            PlanColumn(
                row["plan_id"],
                row["task_id"],
                solution,
                recomputed_loads,
            )
        )
    if _canonical_hash([_column_payload(column) for column in columns]) != payload[
        "catalogue_signature"
    ]:
        raise ValueError("shared catalogue signature mismatch after reconstruction")
    split = payload["base_column_count"]
    if split + payload["certificate_column_count"] != len(columns):
        raise ValueError("shared catalogue column counts are inconsistent")
    return columns[:split], columns[split:], payload
