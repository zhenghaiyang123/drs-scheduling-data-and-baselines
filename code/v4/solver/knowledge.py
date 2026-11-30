"""Active bounded knowledge layer for the V4.5 explicit MA grid."""

from __future__ import annotations

from collections import OrderedDict
import time
from threading import RLock

from . import knowledge_indexed as _indexed

KNOWLEDGE_STRATEGIES = _indexed.KNOWLEDGE_STRATEGIES
ServiceGroup = _indexed.ServiceGroup
TaskOpportunityProfile = _indexed.TaskOpportunityProfile
knowledge_task_order = _indexed.knowledge_task_order

_LOCK = RLock()
_RUNTIME_CACHE: "OrderedDict[tuple, dict[str, TaskOpportunityProfile]]" = OrderedDict()
_MAX_RUNTIME_CACHE = 8


def _key(instance, top_k: int) -> tuple:
    return (
        id(instance.tasks),
        id(instance.events),
        id(instance.routes),
        tuple(id(item) for item in instance.configurations.values()),
        int(top_k),
    )


def build_knowledge_profiles(instance, *, top_k: int = 4, deadline_s=None):
    key = _key(instance, top_k)
    with _LOCK:
        cached = _RUNTIME_CACHE.get(key)
        if cached is not None:
            _RUNTIME_CACHE.move_to_end(key)
            return cached

    effective_deadline = deadline_s
    if effective_deadline is None and len(instance.tasks) >= 100:
        # Stage II historically called this function without forwarding its search
        # deadline.  Cap that implicit preprocessing and reuse the resulting full
        # or fallback profile instead of silently consuming the search budget.
        cap_s = min(2.0, max(0.5, 0.0025 * len(instance.tasks)))
        effective_deadline = time.perf_counter() + cap_s
    profiles = _indexed.build_knowledge_profiles(
        instance,
        top_k=top_k,
        deadline_s=effective_deadline,
    )
    with _LOCK:
        _RUNTIME_CACHE[key] = profiles
        _RUNTIME_CACHE.move_to_end(key)
        while len(_RUNTIME_CACHE) > _MAX_RUNTIME_CACHE:
            _RUNTIME_CACHE.popitem(last=False)
    return profiles


def build_opportunity_profile(instance, task, *, top_k: int = 4):
    return build_knowledge_profiles(instance, top_k=top_k)[task.task_id]


def clear_knowledge_profile_caches() -> None:
    with _LOCK:
        _RUNTIME_CACHE.clear()
    _indexed.clear_knowledge_profile_caches()


__all__ = [
    "KNOWLEDGE_STRATEGIES",
    "ServiceGroup",
    "TaskOpportunityProfile",
    "build_knowledge_profiles",
    "build_opportunity_profile",
    "clear_knowledge_profile_caches",
    "knowledge_task_order",
]
