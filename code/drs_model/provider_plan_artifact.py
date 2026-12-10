"""Deterministic, frozen provider-plan artifacts.

The artifact is the fairness boundary between runners.  It contains the
complete event-to-configuration mapping for every physical provider and a
content fingerprint over all fields except the fingerprint itself.  Loading
and validation are deliberately strict: a runner must reject an artifact that
does not describe exactly its requested scenario, seeds, model parameters,
providers, events, or configuration portfolio.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from types import MappingProxyType
from typing import Any, Iterable, Mapping


ARTIFACT_SCHEMA = "tdrs-provider-plan-artifact-1"
_REQUIRED_KEYS = frozenset(
    {
        "schema",
        "scenario",
        "input_seed",
        "run_seed",
        "task_count",
        "max_fragments",
        "payload_profile",
        "providers",
        "source",
        "content_fingerprint",
    }
)


def _canonical_json(value: Any) -> str:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def _content_payload(document: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: value for key, value in document.items() if key != "content_fingerprint"
    }


def _content_fingerprint(document: Mapping[str, Any]) -> str:
    return hashlib.sha256(
        _canonical_json(_content_payload(document)).encode("utf-8")
    ).hexdigest()


def _require_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"artifact field {name!r} must be an integer")
    return int(value)


def _normalize_providers(
    providers: Mapping[str, Mapping[str, str]],
) -> Mapping[str, Mapping[str, str]]:
    if not isinstance(providers, Mapping) or not providers:
        raise ValueError("artifact providers must be a non-empty mapping")
    normalized: dict[str, Mapping[str, str]] = {}
    for raw_provider, raw_events in providers.items():
        provider = str(raw_provider)
        if not provider or provider != raw_provider:
            raise ValueError("artifact provider ids must be non-empty strings")
        if not isinstance(raw_events, Mapping) or not raw_events:
            raise ValueError(f"artifact provider {provider!r} has no event mappings")
        events: dict[str, str] = {}
        for raw_event, raw_config in raw_events.items():
            event = str(raw_event)
            config = str(raw_config)
            if not event or event != raw_event:
                raise ValueError("artifact event ids must be non-empty strings")
            if not config or config != raw_config:
                raise ValueError("artifact configuration ids must be non-empty strings")
            events[event] = config
        normalized[provider] = MappingProxyType(dict(sorted(events.items())))
    return MappingProxyType(
        {
            provider: normalized[provider]
            for provider in sorted(normalized)
        }
    )


@dataclass(frozen=True)
class ProviderPlanArtifact:
    """Immutable parsed provider-plan artifact."""

    scenario: str
    input_seed: int
    run_seed: int
    task_count: int
    max_fragments: int
    payload_profile: str
    providers: Mapping[str, Mapping[str, str]]
    source: Mapping[str, Any]
    content_fingerprint: str

    @property
    def fingerprint(self) -> str:
        """Short alias used by summaries and callers recording provenance."""

        return self.content_fingerprint

    @property
    def provider_ids(self) -> tuple[str, ...]:
        return tuple(self.providers)

    def document(self) -> dict[str, Any]:
        return {
            "schema": ARTIFACT_SCHEMA,
            "scenario": self.scenario,
            "input_seed": self.input_seed,
            "run_seed": self.run_seed,
            "task_count": self.task_count,
            "max_fragments": self.max_fragments,
            "payload_profile": self.payload_profile,
            "providers": {
                provider: dict(events)
                for provider, events in self.providers.items()
            },
            "source": dict(self.source),
            "content_fingerprint": self.content_fingerprint,
        }

    def json(self) -> str:
        """Return the canonical deterministic JSON representation."""

        return _canonical_json(self.document()) + "\n"


def build_provider_plan_artifact(
    *,
    scenario: str,
    input_seed: int,
    run_seed: int,
    task_count: int,
    max_fragments: int,
    payload_profile: str,
    providers: Mapping[str, Mapping[str, str]],
    source: Mapping[str, Any] | None = None,
) -> ProviderPlanArtifact:
    """Build an artifact and calculate its fingerprint deterministically."""

    if not isinstance(scenario, str) or not scenario:
        raise ValueError("scenario must be a non-empty string")
    if not isinstance(payload_profile, str) or not payload_profile:
        raise ValueError("payload_profile must be a non-empty string")
    input_seed = _require_int(input_seed, "input_seed")
    run_seed = _require_int(run_seed, "run_seed")
    task_count = _require_int(task_count, "task_count")
    max_fragments = _require_int(max_fragments, "max_fragments")
    if task_count <= 0:
        raise ValueError("task_count must be positive")
    if max_fragments < 1:
        raise ValueError("max_fragments must be at least one")
    if source is None:
        source = {"mode": "explicit"}
    if not isinstance(source, Mapping):
        raise ValueError("artifact source must be a mapping")
    normalized_providers = _normalize_providers(providers)
    document = {
        "schema": ARTIFACT_SCHEMA,
        "scenario": scenario,
        "input_seed": input_seed,
        "run_seed": run_seed,
        "task_count": task_count,
        "max_fragments": max_fragments,
        "payload_profile": payload_profile,
        "providers": {
            provider: dict(events)
            for provider, events in normalized_providers.items()
        },
        "source": dict(source),
    }
    fingerprint = _content_fingerprint(document)
    return ProviderPlanArtifact(
        scenario=scenario,
        input_seed=input_seed,
        run_seed=run_seed,
        task_count=task_count,
        max_fragments=max_fragments,
        payload_profile=payload_profile,
        providers=normalized_providers,
        source=MappingProxyType(dict(source)),
        content_fingerprint=fingerprint,
    )


def parse_provider_plan_artifact(document: Mapping[str, Any]) -> ProviderPlanArtifact:
    """Parse and verify one artifact document, failing closed on corruption."""

    if not isinstance(document, Mapping):
        raise ValueError("provider-plan artifact must be a JSON object")
    if set(document) != _REQUIRED_KEYS:
        missing = sorted(_REQUIRED_KEYS.difference(document))
        extra = sorted(set(document).difference(_REQUIRED_KEYS))
        raise ValueError(f"artifact schema keys mismatch; missing={missing}, extra={extra}")
    if document["schema"] != ARTIFACT_SCHEMA:
        raise ValueError(
            f"unsupported provider-plan artifact schema {document['schema']!r}"
        )
    scenario = document["scenario"]
    payload_profile = document["payload_profile"]
    if not isinstance(scenario, str) or not scenario:
        raise ValueError("artifact scenario must be a non-empty string")
    if not isinstance(payload_profile, str) or not payload_profile:
        raise ValueError("artifact payload_profile must be a non-empty string")
    input_seed = _require_int(document["input_seed"], "input_seed")
    run_seed = _require_int(document["run_seed"], "run_seed")
    task_count = _require_int(document["task_count"], "task_count")
    max_fragments = _require_int(document["max_fragments"], "max_fragments")
    if task_count <= 0 or max_fragments < 1:
        raise ValueError("artifact task_count/max_fragments are out of range")
    source = document["source"]
    if not isinstance(source, Mapping):
        raise ValueError("artifact source must be a JSON object")
    providers = _normalize_providers(document["providers"])
    supplied_fingerprint = document["content_fingerprint"]
    if not isinstance(supplied_fingerprint, str) or len(supplied_fingerprint) != 64:
        raise ValueError("artifact content_fingerprint must be a SHA-256 hex string")
    try:
        int(supplied_fingerprint, 16)
    except ValueError as exc:
        raise ValueError("artifact content_fingerprint must be hexadecimal") from exc
    normalized_document = {
        "schema": ARTIFACT_SCHEMA,
        "scenario": scenario,
        "input_seed": input_seed,
        "run_seed": run_seed,
        "task_count": task_count,
        "max_fragments": max_fragments,
        "payload_profile": payload_profile,
        "providers": {
            provider: dict(events) for provider, events in providers.items()
        },
        "source": dict(source),
    }
    expected = _content_fingerprint(normalized_document)
    if supplied_fingerprint != expected:
        raise ValueError(
            "provider-plan artifact content fingerprint mismatch; refusing to load"
        )
    return ProviderPlanArtifact(
        scenario=scenario,
        input_seed=input_seed,
        run_seed=run_seed,
        task_count=task_count,
        max_fragments=max_fragments,
        payload_profile=payload_profile,
        providers=providers,
        source=MappingProxyType(dict(source)),
        content_fingerprint=supplied_fingerprint,
    )


def load_provider_plan_artifact(path: str | Path) -> ProviderPlanArtifact:
    """Load one UTF-8 JSON artifact and verify its self-fingerprint."""

    path = Path(path)
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot load provider-plan artifact {path}: {exc}") from exc
    return parse_provider_plan_artifact(document)


def write_provider_plan_artifact(
    artifact: ProviderPlanArtifact,
    path: str | Path,
) -> Path:
    """Write canonical JSON, returning the concrete output path."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(artifact.json(), encoding="utf-8")
    return path


def validate_provider_plan_artifact(
    artifact: ProviderPlanArtifact,
    *,
    scenario: str,
    input_seed: int,
    run_seed: int,
    task_count: int,
    max_fragments: int,
    payload_profile: str,
    provider_ids: Iterable[str],
    event_ids: Iterable[str],
    provider_config_ids: Mapping[str, Iterable[str]] | None = None,
) -> Mapping[str, Mapping[str, str]]:
    """Validate artifact identity and exact provider/event/config coverage."""

    expected_fields = {
        "scenario": scenario,
        "input_seed": int(input_seed),
        "run_seed": int(run_seed),
        "task_count": int(task_count),
        "max_fragments": int(max_fragments),
        "payload_profile": payload_profile,
    }
    for name, expected in expected_fields.items():
        if getattr(artifact, name) != expected:
            raise ValueError(
                f"provider-plan artifact {name} mismatch: "
                f"artifact={getattr(artifact, name)!r}, expected={expected!r}"
            )
    expected_providers = {str(provider) for provider in provider_ids}
    actual_providers = set(artifact.providers)
    if actual_providers != expected_providers:
        raise ValueError(
            "provider-plan artifact provider coverage mismatch; "
            f"missing={sorted(expected_providers - actual_providers)}, "
            f"extra={sorted(actual_providers - expected_providers)}"
        )
    expected_events = {str(event) for event in event_ids}
    for provider in sorted(expected_providers):
        actual_events = set(artifact.providers[provider])
        if actual_events != expected_events:
            raise ValueError(
                f"provider-plan artifact event coverage mismatch for {provider!r}; "
                f"missing={sorted(expected_events - actual_events)}, "
                f"extra={sorted(actual_events - expected_events)}"
            )
    if provider_config_ids is not None:
        for provider in sorted(expected_providers):
            if provider not in provider_config_ids:
                raise ValueError(
                    f"provider configuration coverage is missing {provider!r}"
                )
            allowed = {str(config) for config in provider_config_ids[provider]}
            unknown = sorted(set(artifact.providers[provider].values()) - allowed)
            if unknown:
                raise ValueError(
                    f"provider-plan artifact uses unknown configurations for "
                    f"{provider!r}: {unknown}"
                )
    return MappingProxyType(
        {
            provider: MappingProxyType(dict(artifact.providers[provider]))
            for provider in sorted(expected_providers)
        }
    )


__all__ = [
    "ARTIFACT_SCHEMA",
    "ProviderPlanArtifact",
    "build_provider_plan_artifact",
    "load_provider_plan_artifact",
    "parse_provider_plan_artifact",
    "validate_provider_plan_artifact",
    "write_provider_plan_artifact",
]
