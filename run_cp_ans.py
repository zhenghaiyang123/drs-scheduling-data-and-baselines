"""Run one published DRS scheduling instance with the CP-ANS paper settings."""
import argparse
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from zipfile import ZipFile


ROOT = Path(__file__).resolve().parent
BENCHMARK = ROOT / "benchmark"


def main():
    cases = {}
    for folder in sorted((BENCHMARK / "scenarios").iterdir()):
        if folder.is_dir():
            manifest = json.loads((folder / "seed_42/manifest.json").read_text())
            cases[folder.name.split("-")[0]] = (folder.name, manifest["task_count"], True)
    cases["B06"] = cases["T05"]
    cases["M20-R2"] = (cases.pop("M20")[0], 20, False)
    for count in range(40, 101, 10):
        cases[f"E{count}"] = (cases["T01"][0], count, False)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=sorted(cases))
    parser.add_argument("--seed", type=int, choices=range(42, 47), default=42)
    parser.add_argument("--budget", type=float, default=400.0, help="Wall-clock budget in seconds (paper: 400)")
    parser.add_argument("--out", type=Path, required=True, help="Directory for the schedule and validation results")
    args = parser.parse_args()
    if not math.isfinite(args.budget) or args.budget <= 0:
        parser.error("--budget must be a positive finite number")
    scenario, task_count, use_shared_plan = cases[args.case]
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable, str(ROOT / "code/run_v4_8_global_unified.py"),
        "--input-root", str(BENCHMARK), "--scenario", scenario,
        "--task-count", str(task_count), "--input-seed", "42", "--run-seed", str(args.seed),
        "--pool-workers", "1", "--max-runtime-s", str(args.budget), "--output-dir", str(output),
    ]
    if use_shared_plan:
        plan = output / "ma_plan.json"
        with ZipFile(BENCHMARK / "ma_plans.zip") as archive:
            plan.write_bytes(archive.read(f"{scenario}/s{args.seed}-K2.json"))
        command.extend(["--provider-plan-artifact", str(plan)])
    for flag, value in json.loads((BENCHMARK / "solver_flags.json").read_text()).items():
        command.append(flag)
        if value is not None:
            command.append(str(value))
    env = dict(os.environ, PYTHONHASHSEED="0", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", TDRS_PAYLOAD_PROFILE="two_sa_50_ma15", TDRS_GS_SA_RATE_MBPS="50.0")
    return subprocess.run(command, cwd=ROOT, env=env).returncode


if __name__ == "__main__":
    sys.exit(main())
