# Small-instance references

[results.csv](results.csv) and [results.json](results.json) report the revised finite-segment MILP comparison. [cp_ans_runs.csv](cp_ans_runs.csv) contains the five normal-stop CP-ANS runs per instance (seeds 42–46, one worker, 400-second budget, K = 2). Rates and relative gaps in these tables are fractions.

E40–E100 contain 40 to 100 tasks with one relay and three ground stations. M20-R2 contains 20 tasks with two relays and three ground stations. Use the [root entry point](../README.md) to run any case; the frozen inputs are in [benchmark/scenarios](../benchmark/scenarios/).

Gurobi solved its finite candidate model to optimality on E40–E90 and M20-R2. On E100 its time-limit incumbent was 540 and its best bound was 577. CP-ANS obtained a feasible schedule of weight 577. On M20-R2 both methods obtained weight 119. The independent Gurobi model caps candidate generation at 5,000 per task.

The single-relay Gurobi records reused in the revision are in [raw/gurobi](raw/gurobi/). The [provenance](provenance/) directory contains the original T01 inputs. The files under [raw/algorithm](raw/algorithm/) document the earlier target-stop experiment from the initial submission. Use [cp_ans_runs.csv](cp_ans_runs.csv) for the revised results.
