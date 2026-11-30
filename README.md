# CP-ANS for data relay satellite scheduling

Code and benchmark results for *Data Relay Satellite Scheduling with Heterogeneous Access Resources and Task-Dependent Completion Requirements*. Completion-Pattern Adaptive Neighborhood Search (CP-ANS) schedules continuous-service and data-volume requests across relay satellites and ground stations.

## Run a small instance

From the repository root, with Python 3.10 on Linux:

```bash
python3 run_cp_ans.py E40 --budget 35 --out results/E40-smoke
```

This is a short installation check. The paper uses 400 seconds. The reference completed weight for E40 is 231. The CP-ANS entry point uses the Python standard library. Gurobi was used separately to compute the published MILP references.

The output directory contains the schedule in `solution.json` and the solver-independent feasibility result in `summary.json`. To inspect a run:

```bash
python3 -c "import json; d=json.load(open('results/E40-smoke/summary.json')); print(d['objective'], d['full_model_feasible'], d['errors'])"
```

## Run the paper configuration

```bash
python3 run_cp_ans.py G06 --seed 42 --out results/G06-s42
python3 run_cp_ans.py M20-R2 --seed 42 --out results/M20-R2-s42
```

The entry point uses one worker, a 400-second wall-clock budget and the search parameters in [solver_flags.json](benchmark/solver_flags.json). It enables D-UCB over the ruin–recreate scales. The large-instance comparison uses the same frozen MA plan for all methods in each instance–seed pair. The runner extracts the corresponding plan from [ma_plans.zip](benchmark/ma_plans.zip) into the run directory. The small-instance comparisons construct their plans within the run and use the normal stopping rule. Run time and the final incumbent can vary with the machine and load.

Large-instance labels are T01–T06, U01–U06, G01–G06 and B01–B06. B06 and T05 refer to the same instance and share their five runs. Run seeds are 42–46, with the input seed fixed at 42. Small instances are E40 through E100 in increments of ten, plus M20-R2. Use a separate output directory for each run.

To inspect how the shared configurations were selected, the plan builder is also included. For example:

```bash
python3 code/experiments/build_shared_provider_plan.py --input-root benchmark --scenario G06-N800-R3 --task-count 800 --input-seed 42 --run-seed 42 --max-fragments 2 --payload-profile two_sa_50_ma15 --selection-task-cap 200 --selection-time-s 90 --out results/G06-plan.json
```

## Data and results

| Path | Contents |
|---|---|
| [raw_data](raw_data/) | Source requests, relay and direct-ground windows, rates, and resource identifiers |
| [benchmark/scenarios](benchmark/scenarios/) | Frozen scheduling inputs and manifests, including the two-relay M20-R2 case. The E cases take the corresponding number of tasks from T01 using the paper's input loader. |
| [code](code/) | CP-ANS implementation, configuration-plan builder and feasibility checks |
| [main comparison](main_experiment_summary/main_comparison.csv) | Five-run mean WCR for the seven methods at each of the 24 scenario labels |
| [CP-ANS runs](main_experiment_summary/cp_ans_runs.csv) | 115 runs on 23 unique large instances |
| [baseline runs](baseline_results/final_detail.csv) | 690 runs covering six comparison methods, five seeds and 23 unique instances |
| [baseline summaries](baseline_results/final_summary.csv) | Scenario means and sample standard deviations for the six comparison methods, including the T05/B06 alias |
| [small instances](small_scale_instances/) | Single- and dual-relay MILP comparisons and normal-stop CP-ANS results |

WCR is completed task weight divided by total task weight. CSV rate fields use fractions; `margin_pp` is in percentage points. Across the 24 scenario labels, mean WCR is 86.77% for CP-ANS, 77.89% for ALNS, 77.68% for the adapted Gu et al. method, 76.91% for the adapted Wang et al. method, 76.66% for GA, 71.95% for HA-RP and 67.71% for HA-TFD. Counting each of the 23 instances once gives 86.86% for CP-ANS and an average margin of 8.73 percentage points over the best baseline on each instance.

The [initial submission snapshot](https://github.com/zhenghaiyang123/drs-scheduling-data-and-baselines/tree/c66963f4323144186dda045a5d54ca5e6dc53d69) preserves the original four-baseline comparison.
