# Data and baseline results for DRS scheduling experiments

This package contains the source data, small-scale reference instances, and baseline results associated with the
paper *Data Relay Satellite Scheduling with Heterogeneous Access Resources and
Task-Dependent Completion Requirements*. It is intentionally limited to the
data and comparison results listed below. The CP-ANS implementation,
large-scale complete schedule files, sensitivity experiments, and ablation
experiments are not included.

## Contents

### `raw_data/`

- `satellite100_tasks.csv`: source task pool used to construct the benchmark
  instances.
- `satellite_tasks.csv`: additional task records retained with the source data.
- `access_windows_seconds.csv`: user-satellite to relay-satellite access
  windows, expressed in seconds from the beginning of the planning horizon.
- `ground_station_windows_seconds.csv`: user-satellite to ground-station
  access windows and rate factors.
- `satellite_names.csv`: identifiers of user satellites, relay satellites, and
  ground stations.
- `antenna_resources.csv`: antenna type, access mode, nominal rate, and
  switching-time settings.

The paper's 24 benchmark scenarios were constructed from this common source
pool. Task demands were subsequently normalized to the workload settings
described in the paper. Consequently, the source CSV files are not themselves
the final 24 scenario instances.

### `small_scale_instances/`

This directory contains the E40--E100 finite-reference experiment reported in
the paper. The seven instances contain 40, 50, 60, 70, 80, 90, and 100 tasks,
respectively, and use a maximum of two positive service segments for each
data-volume task.

- `provenance/` contains the frozen source task pool, relay candidates,
  ground-station windows, and generation manifest.
- `raw/gurobi/` contains the Gurobi logs, summaries, and validated solutions.
- `raw/algorithm/` contains the corresponding CP-ANS summaries.
- `results.csv` and `results.json` provide the machine-readable comparison.
- The directory's own `README.md` describes the experimental protocol and
  included files.

Gurobi proves optimality for E40--E90. CP-ANS reaches the same objective in
all six cases. For E100, Gurobi terminates at the 3,600-s limit with incumbent
540 and best bound 577, while CP-ANS obtains a full-model-feasible solution of
value 577.

### `baseline_results/`

- `final_detail.csv`: one record for every baseline method, scenario, and
  algorithmic seed.
- `final_summary.csv`: five-run mean results for every baseline method and
  scenario.

The method codes are:

- `ga`: genetic algorithm;
- `alns`: adaptive large-neighborhood search;
- `ha_rp`: priority-greedy heuristic;
- `ha_tfd`: time-freedom-greedy heuristic.

`weighted_completion_rate` (WCR) is the completed task weight divided by the
total task weight. `task_completion_rate` (TCR) is the fraction of completed
tasks. `objective` is the total completed task weight. All recorded baseline
solutions passed the solver-independent feasibility validator used in the
paper.

### `main_experiment_summary/`

`main_comparison.csv` reports the five-run mean WCR of CP-ANS and the four
baseline methods for each of the 24 scenarios. It is included only to document
the main comparison reported in the paper; per-run CP-ANS results are not part
of this package.

Across the 24 scenarios, the mean WCR values are:

| Method | Mean WCR |
|---|---:|
| CP-ANS | 84.10% |
| Genetic algorithm | 75.54% |
| Adaptive large-neighborhood search | 75.77% |
| Priority greedy | 75.26% |
| Time-freedom greedy | 68.68% |

CP-ANS has the highest five-run mean WCR in all 24 scenarios and exceeds the
strongest baseline in each scenario by an average of 7.76 percentage points.
Each method used one CPU worker and the common 400-s protocol described in the
paper.

## Notes on use

The identifiers and timestamps in `raw_data/` are preserved as used in the
study. Users of the package should cite the associated paper when reporting
results derived from these files. Questions about the data or experimental
protocol may be directed to the corresponding author.
