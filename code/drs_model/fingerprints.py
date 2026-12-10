"""Deterministic fingerprints for benchmark and schedule provenance."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from typing import Any


def fingerprint(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def configuration_fingerprint(configurations: object) -> str:
    if isinstance(configurations, (list, tuple)):
        value = [asdict(item) if hasattr(item, "__dataclass_fields__") else item for item in configurations]
    else:
        value = configurations
    return fingerprint(value)
