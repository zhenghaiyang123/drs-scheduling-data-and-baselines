"""Read-only complete-pattern adapter for matched search experiments."""
from collections import Counter, defaultdict

from baselines.model_native_ga import StandardGACandidate
from drs_model.user_switching import service_episodes


class SharedCatalogueAdapter:
    def __init__(self, tasks, columns, capacities, selection_feasible, instance=None):
        self.columns = tuple(columns)
        self.capacities = capacities
        self.selection_feasible = selection_feasible
        self.nonnegative_loads = all(amount >= 0 for column in self.columns
                                     for amount in column.loads.values())
        self.weights = {str(t.task_id): float(t.weight) for t in tasks}
        self.index = {id(c.solution): i for i, c in enumerate(self.columns)}
        if len(self.index) != len(self.columns):
            raise ValueError("shared catalogue repeats a column object")
        self.by_task = defaultdict(list)
        self._loads_by_id = {}
        self._episodes_by_id = {}
        self._exact_capacities = capacities
        for i, column in enumerate(self.columns):
            if column.task_id not in self.weights:
                raise ValueError("shared column refers to an unknown task")
            self.by_task[column.task_id].append(StandardGACandidate(
                task_id=column.task_id, pattern=column.solution,
                value=self.weights[column.task_id], candidate_id=str(i)))
            pid = id(column.solution)
            self._loads_by_id[pid] = column.loads
            if instance is not None:
                svcs = (*getattr(column.solution, "volume_services", ()), *getattr(column.solution, "continuous_services", ()))
                self._episodes_by_id[pid] = tuple(service_episodes(instance, svcs))
            else:
                self._episodes_by_id[pid] = ()

    def opportunity_metadata(self, task):
        cands = self.by_task[str(task.task_id)]
        windows = set()
        for c in cands:
            for s in getattr(c.pattern, "services", ()):
                windows.add((getattr(s, "provider_id", None), getattr(s, "antenna_id", None), getattr(s, "window_id", getattr(s, "block_id", None))))
        return {"window_count": len(windows), "assigned_window_count": len(windows)}

    def enumerate_patterns(self, task):
        return tuple(self.by_task[str(task.task_id)])

    def selected_indices(self, patterns):
        try:
            return tuple(self.index[id(pattern)] for pattern in patterns)
        except KeyError as exc:
            raise ValueError("pattern is outside the shared catalogue") from exc

    def validate_selected(self, patterns):
        indices = self.selected_indices(patterns)
        tasks = [self.columns[i].task_id for i in indices]
        if len(set(tasks)) != len(tasks):
            return {"feasible": False}
        loads = Counter()
        for i in indices:
            for key, amount in self.columns[i].loads.items():
                loads[key] += amount
                if self.nonnegative_loads and loads[key] > self.capacities.get(key, 0.0) + 1e-8:
                    return {"feasible": False}
        feasible = (all(v <= self.capacities.get(k, 0.0) + 1e-8 for k, v in loads.items())
                    and self.selection_feasible(indices))
        return {"feasible": bool(feasible), "selected": indices}

    def objective(self, patterns, composition):
        return sum(self.weights[self.columns[i].task_id] for i in composition["selected"])

    def initial_candidate_ids(self, selected):
        ids = {}
        for index in selected:
            if isinstance(index, bool) or int(index) != index or not 0 <= int(index) < len(self.columns):
                raise ValueError("initial column index is outside the shared catalogue")
            task_id = self.columns[int(index)].task_id
            if task_id in ids:
                raise ValueError("initial selection contains two patterns for one task")
            ids[task_id] = str(int(index))
        return ids
