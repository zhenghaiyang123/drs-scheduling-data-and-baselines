"""Helpers for reading scenario-level joint input metadata."""

from __future__ import annotations

import csv
import json
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[2]

DEFAULT_RELAYS = (
    "TIANLIAN_2-01_44076",
    "TIANLIAN_2-02_50005",
    "TIANLIAN_2-03_53100",
)

GROUND_WINDOW_FIELDS = {
    "Satellite", "GroundStation", "StartSec", "StopSec", "RateFactor",
}


def scenario_relay_ids(input_root: Path, scenario: str, seed: int) -> tuple[str, ...]:
    """Return the explicit relay portfolio for one scenario.

    The candidate file is mandatory for the new release.  The manifest
    fallback keeps older smoke inputs readable, but never silently falls back
    to all three relays when a scenario manifest exists without a portfolio.
    """
    seed_dir = input_root / "scenarios" / scenario / f"seed_{seed}"
    candidate_path = seed_dir / "relay_candidates.csv"
    if candidate_path.exists():
        with candidate_path.open(newline="", encoding="utf-8-sig") as handle:
            values = tuple(
                row.get("RelayID", "").strip()
                for row in csv.DictReader(handle)
                if row.get("RelayID", "").strip()
            )
        if values:
            return tuple(dict.fromkeys(values))
        raise ValueError(f"empty relay candidate file: {candidate_path}")
    manifest_path = seed_dir / "manifest.json"
    if manifest_path.exists():
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        values = tuple(str(item).strip() for item in payload.get("relay_ids", []) if str(item).strip())
        if values:
            return tuple(dict.fromkeys(values))
        if payload.get("schema", "").endswith("input-0.1"):
            # v0.1 was explicitly a broken forensic conversion; do not use it
            # for a joint experiment.
            raise ValueError(f"scenario input release lacks explicit relay portfolio: {manifest_path}")
    raise FileNotFoundError(
        f"no relay_candidates.csv or relay_ids manifest for {scenario}/seed_{seed} under {input_root}"
    )


def scenario_ground_station_ids(input_root: Path, scenario: str, seed: int) -> tuple[str, ...]:
    """Return ground stations only when the scenario manifest enables them."""
    manifest_path = input_root / "scenarios" / scenario / f"seed_{seed}" / "manifest.json"
    if not manifest_path.exists():
        return ()
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not payload.get("ground_stations_enabled", False):
        return ()
    return tuple(
        dict.fromkeys(
            str(item).strip()
            for item in payload.get("ground_station_ids", ())
            if str(item).strip()
        )
    )


def scenario_ground_windows_path(input_root: Path, scenario: str, seed: int) -> Path | None:
    """Resolve the manifest-declared ground-window catalogue, if enabled."""
    manifest_path = input_root / "scenarios" / scenario / f"seed_{seed}" / "manifest.json"
    if not manifest_path.exists():
        return None
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not payload.get("ground_stations_enabled", False):
        return None
    value = payload.get("ground_station_window_path")
    if not value:
        return None
    path = Path(value)
    if path.is_absolute():
        return path
    # Manifests in the frozen release use repository-relative paths such as
    # ``code/data/...``.  Resolve those independently of the caller's current
    # working directory so CLI entry points launched from ``code/`` and from
    # the repository root consume the same catalogue.
    candidates = (input_root / path, REPO_ROOT / path, Path.cwd() / path)
    return next((candidate for candidate in candidates if candidate.exists()), candidates[-1])


def validate_ground_station_inputs(
    station_ids: tuple[str, ...],
    window_path: Path | None,
) -> dict[str, int]:
    """Fail closed when an enabled ground-station catalogue is unusable.

    A manifest that names ground stations but supplies no matching access rows
    must not silently degrade a joint-provider experiment to relay-only.
    """
    if not station_ids:
        return {}
    if window_path is None or not window_path.is_file():
        raise FileNotFoundError(
            f"enabled ground stations require a window catalogue: {window_path}"
        )
    counts = {station: 0 for station in station_ids}
    with window_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        missing = GROUND_WINDOW_FIELDS.difference(reader.fieldnames or ())
        if missing:
            raise ValueError(
                f"ground-window catalogue {window_path} lacks fields: "
                f"{sorted(missing)}"
            )
        for row in reader:
            station = row.get("GroundStation", "").strip()
            if station in counts:
                counts[station] += 1
    absent = [station for station, count in counts.items() if count == 0]
    if absent:
        raise ValueError(
            f"enabled ground stations have no access windows in {window_path}: "
            f"{absent}"
        )
    return counts
