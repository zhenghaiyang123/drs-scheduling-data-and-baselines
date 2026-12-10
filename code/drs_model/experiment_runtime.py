"""Shared accounting for end-to-end and replayed experiment budgets."""
import math


def remaining_budget_s(total_s, common_s=0.0, elapsed_s=0.0):
    values = tuple(float(v) for v in (total_s, common_s, elapsed_s))
    if any(not math.isfinite(v) or v < 0 for v in values):
        raise ValueError("budget times must be finite and nonnegative")
    return max(0.0, values[0] - values[1] - values[2])


def finalization_reserve_s(total_s):
    total = remaining_budget_s(total_s)
    return min(60.0, max(0.05, 0.15 * total), 0.5 * total)


def budget_compliant(elapsed_s, total_s, common_s=0.0):
    remaining_budget_s(total_s, common_s, elapsed_s)
    return float(common_s) + float(elapsed_s) <= float(total_s) + 1e-6
