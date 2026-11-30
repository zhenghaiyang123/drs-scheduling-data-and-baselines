"""Read-only complete-pattern adapter for matched search experiments."""
from collections import Counter, defaultdict

from baselines.model_native_ga import StandardGACandidate


class SharedCatalogueAdapter:
    def __init__(self, tasks, columns, capacities, selection_feasible):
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
        for i, column in enumerate(self.columns):
            if column.task_id not in self.weights:
                raise ValueError("shared column refers to an unknown task")
            self.by_task[column.task_id].append(StandardGACandidate(
                task_id=column.task_id, pattern=column.solution,
                value=self.weights[column.task_id], candidate_id=str(i)))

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
