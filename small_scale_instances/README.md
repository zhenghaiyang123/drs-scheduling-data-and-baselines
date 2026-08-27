# E40--E100 finite-reference instances and results

This directory contains the E40--E100 instances and results used for the
finite-reference comparison reported in the paper. It includes the source
inputs, Gurobi outputs, CP-ANS summaries, and machine-readable comparison
tables.

## Scope

- Source scenario template: `T01-N200`
- Input seed: `42`; run seed: `42`
- Task counts: `40, 50, 60, 70, 80, 90, 100`
- Task mix: V50
- Provider template: one relay and three ground stations
- Maximum volume fragments: `2`
- Gurobi: one thread, 3600-second solver limit, 8-GB soft memory limit
- Algorithm: CP-ANS with a 400-second end-to-end budget and one worker per
  case, with termination at the Gurobi-certified
  optimum (E40--E90) or the Gurobi bound (E100)

E100 was run with the explicit target value 577 after the time-limited Gurobi
run reported that bound. Its summary records the target, termination reason,
and full-model validation result.

## Evidence layout

- `raw/gurobi/`: Gurobi logs, solutions, summaries, and matrix summary
- `raw/algorithm/`: CP-ANS summaries and matrix summary
- `provenance/`: frozen manifest, task pool, relay candidates, and ground
  station window input used by the runs
- `results.csv`: one row per task count with objective, status, validation,
  runtime, and observed speed ratio
- `results.json`: the same records plus hashes and run parameters

Gurobi reports `OPTIMAL` with zero gap on E40--E90. On E100 it reaches the
3,600-second limit with incumbent 540 and bound 577; CP-ANS supplies a
full-model-feasible schedule of value 577. Candidate-cap activity is retained
explicitly in `results.csv`; no claim is made about an uncapped candidate
universe. Algorithm results are accepted only when full-model validation
passes without errors.
