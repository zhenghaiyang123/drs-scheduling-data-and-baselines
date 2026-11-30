"""Segment-unit ruin and reconstruction for the representation experiment."""
from collections import Counter, defaultdict
from dataclasses import replace
import hashlib
import math
import random
import time

from exact_resource_index import build_exact_resource_index
from v4_8_plan_signature import PlanColumn
from .joint_validator import validate_joint_solution
from .solution import V4Solution
from .user_switching import service_episodes, user_switch_errors_from_episodes


TOL = 1e-7


def segment_bundles(solution):
    grouped = defaultdict(list)
    for service in (*solution.volume_services, *solution.continuous_services):
        grouped[(service.task_id, service.antenna_id, service.window_id, service.segment_id)].append(service)
    return tuple(tuple(sorted(parts, key=lambda s: s.start_s)) for parts in grouped.values())


def trim_volume_segment(bundle, volume):
    """Keep a prefix of one physical segment, including its event pieces."""
    result = []
    remaining = volume
    for service in bundle:
        if remaining <= 1e-7:
            break
        amount = min(service.volume_mbit, remaining)
        duration = service.duration_s * amount / service.volume_mbit
        result.append(replace(service, volume_mbit=amount, duration_s=duration,
                              end_s=service.start_s + duration))
        remaining -= amount
    return tuple(result)


def compose_segments(configurations, state, completed):
    services = [s for bundles in state.values() for bundle in bundles for s in bundle]
    return V4Solution(configurations=tuple(configurations),
        volume_services=tuple(s for s in services if hasattr(s, "volume_mbit")),
        continuous_services=tuple(s for s in services if not hasattr(s, "volume_mbit")),
        completed_tasks=set(completed))


def _plans_from_configurations(configurations):
    plans = defaultdict(dict)
    for item in configurations:
        plans[item.antenna_id][item.event_id] = item.config_id
    return dict(plans)


def _bundle_column(configurations, task_id, bundle):
    sol = V4Solution(
        configurations=tuple(configurations),
        volume_services=tuple(s for s in bundle if hasattr(s, "volume_mbit")),
        continuous_services=tuple(s for s in bundle if not hasattr(s, "volume_mbit")),
        completed_tasks={task_id},
    )
    return PlanColumn("segment-unit", task_id, sol, {})


def _bundle_end(bundle):
    return max((float(s.end_s) for s in bundle if s.end_s is not None), default=0.0)


def _trim_loads(base_loads, endpoints, trimmed_end):
    out = {}
    for key, val in base_loads.items():
        atom_idx = key[-1]
        if isinstance(atom_idx, int) and atom_idx < len(endpoints) - 1:
            if endpoints[atom_idx] >= trimmed_end - TOL:
                continue
        out[key] = val
    return out


def _trim_episodes(base_episodes, trimmed_end):
    out = []
    for ep in base_episodes:
        if ep.start_s >= trimmed_end - TOL:
            continue
        out.append(replace(ep, end_s=min(ep.end_s, trimmed_end)))
    return tuple(out)


def run_segment_search(instance, initial_solution, columns, *, seed, deadline,
                       scales, discount=.8, exploration=1.0, batch=8, time_slice_s=5):
    started = time.monotonic()
    rng = random.Random(seed)
    tasks = {t.task_id: t for t in instance.tasks}
    configurations = tuple(initial_solution.configurations)
    plans = _plans_from_configurations(configurations)

    # Canonicalize segment bundles from both catalogue columns and initial solution.
    bundle_id_map = {}
    unique_bundles = []
    pools = defaultdict(list)
    seen_per_task = defaultdict(set)

    def register_bundle(task_id, raw_bundle):
        segment_id = "segment-ablation-" + hashlib.sha256(repr(raw_bundle).encode()).hexdigest()[:20]
        bundle = tuple(replace(s, segment_id=segment_id, **(
            {"fragment_id": segment_id} if hasattr(s, "fragment_id") else {})) for s in raw_bundle)
        idx = bundle_id_map.get(bundle)
        if idx is None:
            idx = len(unique_bundles)
            bundle_id_map[bundle] = idx
            unique_bundles.append((task_id, bundle))
        if idx not in seen_per_task[task_id]:
            seen_per_task[task_id].add(idx)
            pools[task_id].append((idx, bundle))
        return idx, bundle

    for column in columns:
        for raw in segment_bundles(column.solution):
            register_bundle(column.task_id, raw)

    current = defaultdict(list)
    for raw in segment_bundles(initial_solution):
        tid = raw[0].task_id
        idx, bundle = register_bundle(tid, raw)
        current[tid].append((idx, bundle))
    current = dict(current)

    # Build the exact same atomic resource index used by CP-ANS, now at segment granularity.
    seg_columns = [_bundle_column(configurations, tid, b) for tid, b in unique_bundles]
    seg_loads_list, capacities, _atom_count, endpoints = build_exact_resource_index(
        instance, plans, seg_columns, return_endpoints=True
    )
    seg_episodes_list = [
        service_episodes(instance, b) for _tid, b in unique_bundles
    ]
    seg_full_end = [_bundle_end(b) for _tid, b in unique_bundles]

    # Cache single-task completion legality (same-window / inter-segment checks).
    def complete_quick(task, item_list):
        if not item_list:
            return False
        services = [s for _idx, b in item_list for s in b]
        amount = sum(s.volume_mbit if task.kind == "volume" else s.duration_s for s in services)
        demand = task.required_volume_mbit if task.kind == "volume" else task.required_duration_s
        if abs(amount - demand) > 1e-6:
            return False
        if task.kind == "volume" and len(item_list) > task.max_fragments:
            return False
        if task.kind != "volume" and len(item_list) != 1:
            return False
        return True

    def item_loads_and_eps(idx, bundle):
        end_s = _bundle_end(bundle)
        if abs(end_s - seg_full_end[idx]) <= TOL:
            return seg_loads_list[idx], seg_episodes_list[idx]
        return _trim_loads(seg_loads_list[idx], endpoints, end_s), _trim_episodes(seg_episodes_list[idx], end_s)

    def build_state_index(state):
        used = defaultdict(float)
        res_eps = defaultdict(list)
        for item_list in state.values():
            for idx, bundle in item_list:
                loads, eps = item_loads_and_eps(idx, bundle)
                for k, v in loads.items():
                    used[k] += v
                for ep in eps:
                    res_eps[(ep.provider, ep.resource)].append(ep)
        return used, res_eps

    def can_add(used, res_eps, loads, eps):
        for k, v in loads.items():
            if used.get(k, 0.0) + v > capacities.get(k, 0.0) + TOL:
                return False
        if eps:
            touched = defaultdict(list)
            for ep in eps:
                touched[(ep.provider, ep.resource)].append(ep)
            for res_key, new_eps in touched.items():
                if user_switch_errors_from_episodes((*res_eps.get(res_key, ()), *new_eps)):
                    return False
        return True

    def add_item(used, res_eps, loads, eps):
        for k, v in loads.items():
            used[k] += v
        for ep in eps:
            res_eps[(ep.provider, ep.resource)].append(ep)

    def remove_item(used, res_eps, loads, eps):
        for k, v in loads.items():
            new_v = used[k] - v
            if new_v <= TOL:
                used.pop(k, None)
            else:
                used[k] = new_v
        for ep in eps:
            bucket = res_eps[(ep.provider, ep.resource)]
            try:
                bucket.remove(ep)
            except ValueError:
                pass

    objective = lambda state: sum(tasks[t].weight for t in state)
    value = objective(current)
    initial_value = value
    trace = [dict(elapsed_s=time.monotonic()-started, objective=value, event="initial")]
    pulls, counts, rewards = Counter(), dict.fromkeys(scales, 0.0), dict.fromkeys(scales, 0.0)
    evaluations = accepted = iterations = proposals_completed = 0
    weight_scale = max((t.weight for t in tasks.values()), default=1) * batch
    pools = {t: tuple(items) for t, items in pools.items()}

    while time.monotonic() < deadline - .25:
        if iterations < len(scales):
            scale = scales[iterations]
        else:
            log_total = math.log(max(sum(counts.values()), 1))
            scale = max(scales, key=lambda k: (rewards[k]/max(counts[k], 1e-12) +
                2*math.sqrt(exploration*log_total/max(counts[k], 1e-12)), -pulls[k], -scales.index(k)))
        call_started = time.monotonic()
        call_deadline = min(deadline-.25, call_started+time_slice_s)
        before = value
        for _ in range(batch):
            if time.monotonic() >= call_deadline:
                break
            proposal = {t: list(bs) for t, bs in current.items()}
            used, res_eps = build_state_index(proposal)
            indexed = [(t, i) for t, bs in proposal.items() for i in range(len(bs))]
            rng.shuffle(indexed)
            indexed.sort(key=lambda ti: tasks[ti[0]].weight / max(
                sum(s.duration_s for s in proposal[ti[0]][ti[1]][1]), 1e-9))
            removed = defaultdict(set)
            for t, i in indexed[:scale]:
                removed[t].add(i)
            for t, indices in removed.items():
                kept = []
                for i, item in enumerate(proposal[t]):
                    if i in indices:
                        loads, eps = item_loads_and_eps(*item)
                        remove_item(used, res_eps, loads, eps)
                    else:
                        kept.append(item)
                if kept:
                    proposal[t] = kept
                else:
                    proposal.pop(t, None)

            order = list(tasks)
            rng.shuffle(order)
            order.sort(key=lambda t: -tasks[t].weight)
            finished = True
            for task_id in order:
                if time.monotonic() >= call_deadline:
                    finished = False
                    break
                task = tasks[task_id]
                retained = proposal.get(task_id, [])
                if retained and complete_quick(task, retained):
                    continue
                demand = task.required_volume_mbit if task.kind == "volume" else task.required_duration_s
                choices = list(pools.get(task_id, ()))
                rng.shuffle(choices)
                bundles = list(retained)
                added_records = []
                for cand_idx, cand_bundle in choices:
                    if time.monotonic() >= call_deadline:
                        finished = False
                        break
                    if len(bundles) >= (task.max_fragments if task.kind == "volume" else 1):
                        break
                    windows = {(b[0].antenna_id, b[0].window_id) for _i, b in bundles}
                    if (cand_bundle[0].antenna_id, cand_bundle[0].window_id) in windows:
                        continue
                    eff_bundle = cand_bundle
                    if task.kind == "volume":
                        left = demand - sum(s.volume_mbit for _i, b in bundles for s in b)
                        eff_bundle = trim_volume_segment(cand_bundle, left)
                    if not eff_bundle:
                        continue
                    loads, eps = item_loads_and_eps(cand_idx, eff_bundle)
                    evaluations += 1
                    if can_add(used, res_eps, loads, eps):
                        add_item(used, res_eps, loads, eps)
                        bundles.append((cand_idx, eff_bundle))
                        added_records.append((loads, eps))
                        if complete_quick(task, bundles):
                            break
                if complete_quick(task, bundles):
                    proposal[task_id] = bundles
                else:
                    # Roll back partial segments added for this incomplete task, and any retained ones.
                    for loads, eps in added_records:
                        remove_item(used, res_eps, loads, eps)
                    for item in retained:
                        loads, eps = item_loads_and_eps(*item)
                        remove_item(used, res_eps, loads, eps)
                    proposal.pop(task_id, None)
                if not finished:
                    break
            if not finished:
                break
            proposals_completed += 1
            proposed_value = objective(proposal)
            if proposed_value > value + 1e-9 or (abs(proposed_value-value) < 1e-9 and len(proposal)>len(current)):
                raw_state = {t: [b for _i, b in bs] for t, bs in proposal.items()}
                full = compose_segments(configurations, raw_state, raw_state)
                errors = validate_joint_solution(instance, full)
                if not errors and time.monotonic() <= call_deadline:
                    current, value = proposal, proposed_value
                    accepted += 1
                    trace.append(dict(elapsed_s=time.monotonic()-started, objective=value, event="improvement"))
        elapsed = max(time.monotonic()-call_started, 1e-9)
        reward = min(1, max(0, value-before)/max(weight_scale, 1e-9)*time_slice_s/elapsed)
        for k in scales:
            counts[k] *= discount
            rewards[k] *= discount
        counts[scale] += 1
        rewards[scale] += reward
        pulls[scale] += 1
        iterations += 1
    trace.append(dict(elapsed_s=time.monotonic()-started, objective=value, event="final"))
    raw_current = {t: [b for _i, b in bs] for t, bs in current.items()}
    return compose_segments(configurations, raw_current, raw_current), dict(
        algorithm="segment-unit-ruin-reconstruct", initial_objective=initial_value,
        objective=value, iterations=iterations, proposals_completed=proposals_completed,
        evaluated_segment_insertions=evaluations,
        accepted_iterations=accepted, arm_pulls=dict(pulls), convergence=trace,
        segment_pool_count=len(unique_bundles), stopped_by="deadline")
