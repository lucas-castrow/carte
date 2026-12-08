from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
from carte.weighting import forward_selection_counts, per_model_error

REFITTABLE_METHODS = ("top_k", "stable", "prune_redundant", "forward")


def top_k_indices(
    y_true: np.ndarray, y_preds: np.ndarray, k: int, metric: str = "rmse"
) -> np.ndarray:
    k = int(np.clip(int(k), 1, y_preds.shape[1]))
    err = per_model_error(y_true, y_preds, metric=metric)
    return np.argsort(err)[:k]


def stable_indices(
    y_true: np.ndarray, y_preds: np.ndarray, k: int, metric: str = "rmse"
) -> np.ndarray:
    n_fit, n_models = (y_preds.shape[0], y_preds.shape[1])
    k = int(np.clip(int(k), 1, n_models))
    if n_fit < 2:
        return top_k_indices(y_true, y_preds, k, metric)
    ranks = np.zeros((n_fit, n_models))
    for i in range(n_fit):
        err = per_model_error(y_true[i : i + 1], y_preds[i : i + 1], metric=metric)
        ranks[i] = np.argsort(np.argsort(err)) + 1
    penalised = ranks.mean(axis=0) + ranks.std(axis=0)
    return np.argsort(penalised)[:k]


def rank_table(
    y_true: np.ndarray, y_preds: np.ndarray, metric: str = "rmse"
) -> np.ndarray:
    n_fit, n_models = (y_preds.shape[0], y_preds.shape[1])
    ranks = np.zeros((n_fit, n_models))
    for i in range(n_fit):
        err = per_model_error(y_true[i : i + 1], y_preds[i : i + 1], metric=metric)
        ranks[i] = np.argsort(np.argsort(err)) + 1
    return ranks


def redundant_groups(
    y_true: np.ndarray,
    y_preds: np.ndarray,
    candidates: Sequence[int],
    threshold: float = 0.95,
) -> List[List[int]]:
    cand = [int(c) for c in candidates]
    if len(cand) < 2:
        return []
    resid = (y_preds[:, cand, :] - y_true[:, None, :]).transpose(1, 0, 2)
    resid = resid.reshape(len(cand), -1)
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.corrcoef(resid)
    corr = np.nan_to_num(corr, nan=0.0)
    seen: set = set()
    groups: List[List[int]] = []
    for a in range(len(cand)):
        if a in seen:
            continue
        members = [a] + [
            b
            for b in range(a + 1, len(cand))
            if b not in seen and corr[a, b] >= float(threshold)
        ]
        if len(members) > 1:
            seen.update(members)
            groups.append([cand[m] for m in members])
    return groups


def prune_redundant_indices(
    y_true: np.ndarray,
    y_preds: np.ndarray,
    base: Sequence[int],
    corr_threshold: float = 0.95,
    metric: str = "rmse",
) -> np.ndarray:
    base = [int(b) for b in base]
    groups = redundant_groups(y_true, y_preds, base, threshold=corr_threshold)
    if not groups:
        return np.asarray(base, dtype=int)
    err = per_model_error(y_true, y_preds, metric=metric)
    dropped: set = set()
    for grp in groups:
        best = min(grp, key=lambda m: err[m])
        dropped.update((m for m in grp if m != best))
    kept = [b for b in base if b not in dropped]
    return np.asarray(kept or base, dtype=int)


def forward_indices(
    y_true: np.ndarray, y_preds: np.ndarray, max_steps: int = 20, metric: str = "rmse"
) -> np.ndarray:
    counts = forward_selection_counts(
        y_true, y_preds, max_steps=max_steps, metric=metric
    )
    order = np.argsort(-counts, kind="stable")
    chosen = [int(j) for j in order if counts[j] > 0]
    if not chosen:
        return np.arange(y_preds.shape[1], dtype=int)
    return np.asarray(chosen, dtype=int)


@dataclass
class PoolRecipe:
    method: str
    params: Dict[str, Any] = field(default_factory=dict)
    base: Optional[Tuple[int, ...]] = None
    resolved: Tuple[int, ...] = ()

    @property
    def refittable(self) -> bool:
        return self.method in REFITTABLE_METHODS

    def spec(self) -> Dict[str, Any]:
        return {
            "method": self.method,
            "params": dict(self.params),
            "n_base": None if self.base is None else len(self.base),
        }


def resolve_pool_recipe(
    recipe: PoolRecipe, y_true: np.ndarray, y_preds: np.ndarray
) -> np.ndarray:
    method = str(recipe.method)
    p = dict(recipe.params)
    if not recipe.refittable or y_true.shape[0] == 0:
        return np.asarray(recipe.resolved, dtype=int)
    if method == "top_k":
        return top_k_indices(
            y_true, y_preds, int(p.get("k", 5)), str(p.get("metric", "rmse"))
        )
    if method == "stable":
        return stable_indices(
            y_true, y_preds, int(p.get("k", 5)), str(p.get("metric", "rmse"))
        )
    if method == "prune_redundant":
        base = (
            recipe.base if recipe.base is not None else tuple(range(y_preds.shape[1]))
        )
        return prune_redundant_indices(
            y_true,
            y_preds,
            base,
            corr_threshold=float(p.get("corr_threshold", 0.95)),
            metric=str(p.get("metric", "rmse")),
        )
    if method == "forward":
        return forward_indices(
            y_true,
            y_preds,
            max_steps=int(p.get("max_steps", 20)),
            metric=str(p.get("metric", "rmse")),
        )
    return np.asarray(recipe.resolved, dtype=int)
