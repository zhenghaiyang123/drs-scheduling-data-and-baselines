#!/usr/bin/env python3
"""Build one frozen provider-plan artifact shared by all compared methods."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from baselines.common import DEFAULT_INPUT_ROOT, load_scenario
from drs_model.provider_plan_artifact import (
    build_provider_plan_artifact,
    write_provider_plan_artifact,
)
from drs_model.solver.configuration_plan import configuration_ids, select_provider_plan

DEFAULT_SELECTION_TIME_S = 30.0
DEFAULT_SELECTION_TASK_CAP = 32


def build_shared_provider_plan(
    scenario: str,
    *,
    input_root: Path = DEFAULT_INPUT_ROOT,
    input_seed: int = 42,
    run_seed: int = 42,
    task_count: int | None = None,
    max_fragments: int,
    payload_profile: str = "two_sa_50_ma15",
    selection_time_s: float = DEFAULT_SELECTION_TIME_S,
    selection_task_cap: int = DEFAULT_SELECTION_TASK_CAP,
):
    """Select each provider once and return one self-fingerprinted artifact.

    ``selection_time_s`` is the total common preprocessing budget.  It is not
    charged to any one compared method because every method consumes the same
    resulting artifact.
    """

    if float(selection_time_s) < 0.0:
        raise ValueError("selection_time_s must be non-negative")
    if int(selection_task_cap) < 1:
        raise ValueError("selection_task_cap must be positive")
    loaded = load_scenario(
        scenario,
        input_root=Path(input_root),
        input_seed=int(input_seed),
        task_count=task_count,
        max_fragments=int(max_fragments),
        payload_profile=payload_profile,
    )
    providers = tuple(sorted(loaded.providers))
    per_provider = float(selection_time_s) / max(1, len(providers))
    plans = {}
    selection = {}
    for index, provider in enumerate(providers):
        plan, label, scores = select_provider_plan(
            loaded.local_instances[provider],
            time_limit_s=per_provider,
            seed=int(run_seed) + index,
            task_cap=int(selection_task_cap),
        )
        expected_labels = {
            "demand_aware",
            *(f"fixed:{config_id}" for config_id in configuration_ids(
                loaded.local_instances[provider]
            )),
        }
        if set(scores) != expected_labels:
            missing = ", ".join(sorted(expected_labels - set(scores)))
            raise ValueError(
                f"provider-plan portfolio incomplete for {provider}: {missing}"
            )
        plans[provider] = plan
        selection[provider] = {
            "label": label,
            "scores": scores,
            "seed": int(run_seed) + index,
            "time_limit_s": per_provider,
        }
    return build_provider_plan_artifact(
        scenario=scenario,
        input_seed=int(input_seed),
        run_seed=int(run_seed),
        task_count=loaded.task_count,
        max_fragments=int(max_fragments),
        payload_profile=payload_profile,
        providers=plans,
        source={
            "mode": "shared_common_preprocessing",
            "selector": "select_provider_plan",
            "selection_time_s_total": float(selection_time_s),
            "selection_task_cap": int(selection_task_cap),
            "selection": selection,
        },
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", required=True)
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT)
    parser.add_argument("--input-seed", type=int, default=42)
    parser.add_argument("--run-seed", type=int, default=42)
    parser.add_argument("--task-count", type=int, default=None)
    parser.add_argument("--max-fragments", type=int, required=True)
    parser.add_argument("--payload-profile", default="two_sa_50_ma15")
    parser.add_argument(
        "--selection-time-s", type=float, default=DEFAULT_SELECTION_TIME_S
    )
    parser.add_argument(
        "--selection-task-cap", type=int, default=DEFAULT_SELECTION_TASK_CAP
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    started = time.perf_counter()
    try:
        artifact = build_shared_provider_plan(
            args.scenario,
            input_root=args.input_root,
            input_seed=args.input_seed,
            run_seed=args.run_seed,
            task_count=args.task_count,
            max_fragments=args.max_fragments,
            payload_profile=args.payload_profile,
            selection_time_s=args.selection_time_s,
            selection_task_cap=args.selection_task_cap,
        )
        write_provider_plan_artifact(artifact, args.out)
    except (OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    print(
        f"[shared-provider-plan] {args.scenario} s{args.run_seed} "
        f"{artifact.content_fingerprint} {time.perf_counter() - started:.3f}s -> {args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
