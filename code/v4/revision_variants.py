"""Resource and plan transformations used by the fixed revision experiments."""
from dataclasses import replace
from .provider_plan_artifact import build_provider_plan_artifact


def sa_only_instance(instance):
    libraries = {}
    for provider, library in instance.configurations.items():
        converted = []
        for config in library:
            blocks = tuple(b for b in config.service_blocks if b.access_type == "SA")
            if not blocks:
                raise ValueError(f"SA-only experiment needs a fixed-SA block in {provider}/{config.config_id}")
            converted.append(replace(config, service_blocks=blocks))
        libraries[provider] = tuple(converted)
    return replace(instance, configurations=libraries)


def plan_for_fragment_limit(artifact, max_fragments):
    return build_provider_plan_artifact(scenario=artifact.scenario, input_seed=artifact.input_seed,
        run_seed=artifact.run_seed, task_count=artifact.task_count, max_fragments=max_fragments,
        payload_profile=artifact.payload_profile, providers=artifact.providers,
        source={"mode": "fixed_sequence_new_fragment_limit",
                "parent_content_fingerprint": artifact.content_fingerprint})
