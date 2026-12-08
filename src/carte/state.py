from __future__ import annotations
import json
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
from carte import metrics as M
from carte.combiners import COMBINE_METHODS, apply_combination
from carte.config import FINAL_SCORE_PRESETS, SCORE_PRESETS, ReactConfig
from carte.selection import PoolRecipe, resolve_pool_recipe
from carte.weighting import WeightsRecipe, resolve_recipe, summarize_weights

FULL_POOL = "pool_full"


@dataclass
class Attempt:
    attempt_id: str
    spec: Dict[str, Any]
    origin: str
    aggregate: Dict[str, float]
    per_window: List[Dict[str, float]]
    score: float
    rationale: str = ""
    iteration: Optional[int] = None
    n_models: int = 0
    per_window_scores: List[float] = field(default_factory=list)
    residuals: List[float] = field(default_factory=list)
    agent_converged: bool = False
    agent_rationale: str = ""

    def brief(self, include_rationale: bool = True) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "id": self.attempt_id,
            "strategy": _spec_label(self.spec),
            "n_models": self.n_models,
            "score": round(float(self.score), 4),
            "rmse": _r(self.aggregate.get("RMSE")),
            "smape": _r(self.aggregate.get("SMAPE")),
            "pocid": _r(self.aggregate.get("POCID"), 1),
            "rmse_per_window": [_r(w.get("RMSE")) for w in self.per_window],
            "origin": self.origin,
        }
        if include_rationale and self.rationale:
            out["rationale"] = self.rationale[:220]
        return out


def _r(x: Any, nd: int = 4) -> Optional[float]:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return round(v, nd) if np.isfinite(v) else None


def _spec_label(spec: Dict[str, Any]) -> str:
    method = spec.get("combine", "?")
    bits = [str(method)]
    if spec.get("pool") and spec.get("pool") != FULL_POOL:
        bits.append(f"pool={spec['pool']}")
    if spec.get("weights"):
        bits.append(f"w={spec['weights']}")
    if method == "trimmed_mean":
        bits.append(f"trim={spec.get('trim_pct', 0.2)}")
    if method == "best_single":
        bits.append(str(spec.get("model", "?")))
    return " ".join(bits)


def _canonical(spec: Dict[str, Any]) -> str:
    return json.dumps(spec, sort_keys=True, ensure_ascii=False, default=str)


def _numerically_identical(
    a: Sequence[float], b: Sequence[float], tol: float = 1e-09
) -> bool:
    if not a or not b or len(a) != len(b):
        return False
    return bool(np.allclose(np.asarray(a), np.asarray(b), rtol=tol, atol=tol))


def _window_mean(
    rows: Sequence[Dict[str, float]], key: str, windows: Sequence[int]
) -> float:
    values: List[float] = []
    for i in windows:
        if not 0 <= int(i) < len(rows):
            continue
        try:
            value = float(rows[int(i)].get(key))
        except (TypeError, ValueError):
            continue
        if np.isfinite(value):
            values.append(value)
    return float(np.mean(values)) if values else float("nan")


def _composite_from_windows(
    per_window: Sequence[Dict[str, float]],
    anchor_windows: Sequence[Dict[str, float]],
    windows: Sequence[int],
    weights: Dict[str, float],
) -> float:
    keys = ("MAPE", "SMAPE", "RMSE", "POCID")
    aggregate = {k: _window_mean(per_window, k, windows) for k in keys}
    anchor = {k: _window_mean(anchor_windows, k, windows) for k in keys}
    return float(M.composite_score(aggregate, anchor, weights))


class ReactState:
    def __init__(
        self,
        y_true: np.ndarray,
        y_preds: np.ndarray,
        test_preds: np.ndarray,
        model_names: Sequence[str],
        train_series: Optional[np.ndarray] = None,
        config: Optional[ReactConfig] = None,
        dataset_index: Optional[int] = None,
        freq: str = "",
        seasonal_period: Optional[int] = None,
    ) -> None:
        self.y_true = np.asarray(y_true, dtype=float)
        self.y_preds = np.asarray(y_preds, dtype=float)
        self.test_preds = np.asarray(test_preds, dtype=float)
        self.model_names = [str(m) for m in model_names]
        self.train_series = (
            None if train_series is None else np.asarray(train_series, dtype=float)
        )
        self.config = config or ReactConfig()
        self.dataset_index = dataset_index
        self.freq = freq
        self.seasonal_period = seasonal_period or self.config.seasonal_period
        self._validate_shapes()
        self.pools: Dict[str, List[int]] = {FULL_POOL: list(range(self.n_models))}
        self.pool_meta: Dict[str, Dict[str, Any]] = {
            FULL_POOL: {"origin": "full", "k": self.n_models}
        }
        self.pooled_meta_model: Optional[Any] = None
        self.strategy_prior: Optional[Dict[str, float]] = None
        self.pool_recipes: Dict[str, PoolRecipe] = {}
        self.weights: Dict[str, WeightsRecipe] = {}
        self._weights_by_spec: Dict[str, str] = {}
        self._pool_seq = 0
        self._weight_seq = 0
        self._nested_pool_cache: Dict[Tuple[str, Optional[int]], List[int]] = {}
        self.attempts: List[Attempt] = []
        self._attempt_by_spec: Dict[str, Attempt] = {}
        self._attempt_seq = 0
        self.tools_called: List[Dict[str, Any]] = []
        self.tool_errors: List[Dict[str, Any]] = []
        self._baseline_agg: Optional[Dict[str, float]] = None
        self._baseline_windows: Optional[List[Dict[str, float]]] = None
        self._contiguous: Optional[bool] = None
        self._active_score_weights: Optional[Dict[str, float]] = None

    def _validate_shapes(self) -> None:
        if self.y_true.ndim != 2:
            raise ValueError(
                f"y_true must be (n_windows, horizon), got {self.y_true.shape}"
            )
        if self.y_preds.ndim != 3:
            raise ValueError(
                f"y_preds must be (n_windows, n_models, horizon), got {self.y_preds.shape}"
            )
        if self.test_preds.ndim != 2:
            raise ValueError(
                f"test_preds must be (n_models, horizon), got {self.test_preds.shape}"
            )
        nw, h = self.y_true.shape
        if self.y_preds.shape[0] != nw or self.y_preds.shape[2] != h:
            raise ValueError(
                f"y_preds {self.y_preds.shape} incompatible with y_true {self.y_true.shape}"
            )
        if self.test_preds.shape[0] != self.y_preds.shape[1]:
            raise ValueError(
                f"test_preds has {self.test_preds.shape[0]} models, y_preds has {self.y_preds.shape[1]}"
            )
        if len(self.model_names) != self.y_preds.shape[1]:
            raise ValueError(
                f"{len(self.model_names)} names for {self.y_preds.shape[1]} models"
            )

    @property
    def n_windows(self) -> int:
        return int(self.y_true.shape[0])

    @property
    def horizon(self) -> int:
        return int(self.y_true.shape[1])

    @property
    def n_models(self) -> int:
        return int(self.y_preds.shape[1])

    def windows_are_contiguous(self, rtol: float = 1e-06, atol: float = 1e-06) -> bool:
        if self._contiguous is not None:
            return self._contiguous
        if self.train_series is None or self.n_windows < 2:
            self._contiguous = True
            return self._contiguous
        concat = self.y_true.reshape(-1)
        if self.train_series.size < concat.size:
            self._contiguous = False
            return self._contiguous
        tail = self.train_series[-concat.size :]
        self._contiguous = bool(
            np.allclose(concat, tail, rtol=rtol, atol=atol, equal_nan=True)
        )
        return self._contiguous

    def model_index(self, name: str) -> int:
        try:
            return self.model_names.index(str(name))
        except ValueError:
            raise KeyError(
                f"unknown model: {name!r}. Available: {self.model_names}"
            ) from None

    def register_pool(
        self,
        indices: Sequence[int],
        origin: str,
        recipe: Optional[PoolRecipe] = None,
        **meta: Any,
    ) -> str:
        idx = sorted({int(i) for i in indices})
        if not idx:
            raise ValueError("empty pool")
        bad = [i for i in idx if not 0 <= i < self.n_models]
        if bad:
            raise ValueError(f"model indices out of range: {bad}")
        signature = self._pool_signature(idx, recipe)
        for handle, existing in self.pools.items():
            if (
                existing == idx
                and self._pool_signature(existing, self.pool_recipes.get(handle))
                == signature
            ):
                return handle
        self._pool_seq += 1
        handle = f"pool{self._pool_seq}"
        self.pools[handle] = idx
        self.pool_meta[handle] = {"origin": origin, "k": len(idx), **meta}
        if recipe is not None:
            recipe.resolved = tuple(idx)
            self.pool_recipes[handle] = recipe
        return handle

    def _selection_windows(self, exclude: Optional[int]) -> List[int]:
        if exclude is None:
            return list(range(self.n_windows))
        return [i for i in range(self.n_windows) if i != exclude]

    def _pool_signature(
        self, indices: Sequence[int], recipe: Optional[PoolRecipe]
    ) -> Tuple[Tuple[int, ...], ...]:
        base = tuple((int(i) for i in indices))
        if (
            recipe is None
            or not recipe.refittable
            or (not self.config.nested_selection)
        ):
            return (base,)
        folds = [base]
        for w in range(self.n_windows):
            fit = self._selection_windows(w)
            if not fit:
                folds.append(base)
                continue
            resolved = resolve_pool_recipe(recipe, self.y_true[fit], self.y_preds[fit])
            folds.append(tuple(sorted((int(i) for i in resolved))) or base)
        return (base,) if len(set(folds)) == 1 else tuple(folds)

    def pool_for_window(self, handle: str, exclude_window: Optional[int]) -> List[int]:
        if exclude_window is None or not self.config.nested_selection:
            return self.get_pool(handle)
        recipe = self.pool_recipes.get(handle)
        if recipe is None or not recipe.refittable:
            return self.get_pool(handle)
        key = (handle, exclude_window)
        cached = self._nested_pool_cache.get(key)
        if cached is not None:
            return list(cached)
        fit = self._selection_windows(exclude_window)
        if not fit:
            idx = self.get_pool(handle)
        else:
            idx = sorted(
                (
                    int(i)
                    for i in resolve_pool_recipe(
                        recipe, self.y_true[fit], self.y_preds[fit]
                    )
                )
            )
            idx = idx or self.get_pool(handle)
        self._nested_pool_cache[key] = list(idx)
        return list(idx)

    def get_pool(self, handle: str) -> List[int]:
        if handle not in self.pools:
            raise KeyError(f"unknown pool: {handle!r}. Available: {sorted(self.pools)}")
        return list(self.pools[handle])

    def pool_names(self, handle: str) -> List[str]:
        return [self.model_names[i] for i in self.get_pool(handle)]

    def register_weights(self, recipe: WeightsRecipe) -> str:
        self.get_pool(recipe.pool_handle)
        key = _canonical(recipe.spec())
        existing = self._weights_by_spec.get(key)
        if existing is not None:
            return existing
        idx = self.get_pool(recipe.pool_handle)
        fit = self._fit_windows(recipe.fit_windows, exclude=None)
        resolved, meta = resolve_recipe(
            recipe,
            self.y_true[fit],
            self.y_preds[np.ix_(fit, idx)],
            names=[self.model_names[i] for i in idx],
        )
        recipe.resolved = np.asarray(resolved, dtype=float)
        recipe.meta = {**meta, "fit_windows": [int(i) for i in fit]}
        self._weight_seq += 1
        handle = f"w{self._weight_seq}"
        self.weights[handle] = recipe
        self._weights_by_spec[key] = handle
        return handle

    def get_weights_recipe(self, handle: str) -> WeightsRecipe:
        if handle not in self.weights:
            raise KeyError(
                f"unknown weights handle: {handle!r}. Available: {sorted(self.weights)}"
            )
        return self.weights[handle]

    def weights_summary(self, handle: str) -> Dict[str, Any]:
        recipe = self.get_weights_recipe(handle)
        return summarize_weights(recipe.resolved, self.pool_names(recipe.pool_handle))

    def resolved_weights_map(self, handle: str) -> Dict[str, Any]:
        recipe = self.get_weights_recipe(handle)
        names = self.pool_names(recipe.pool_handle)
        w = np.asarray(recipe.resolved, dtype=float)
        if w.ndim == 1:
            return {
                "per_horizon": False,
                "weights": {n: float(v) for n, v in zip(names, w)},
            }
        return {
            "per_horizon": True,
            "weights": {
                str(h): {n: float(w[j, h]) for j, n in enumerate(names)}
                for h in range(w.shape[1])
            },
        }

    def _fit_windows(
        self, requested: Optional[Sequence[int]], exclude: Optional[int]
    ) -> List[int]:
        pool = (
            list(range(self.n_windows))
            if requested is None
            else [int(i) for i in requested]
        )
        pool = [i for i in pool if 0 <= i < self.n_windows]
        if exclude is None:
            return pool
        if self.config.backtest_mode == "loo":
            return [i for i in pool if i != exclude]
        return [i for i in pool if i < exclude]

    def normalize_spec(self, spec: Dict[str, Any]) -> Dict[str, Any]:
        if not isinstance(spec, dict):
            raise ValueError("spec must be a JSON object")
        method = str(spec.get("combine", "")).strip().lower()
        if method not in COMBINE_METHODS:
            raise ValueError(
                f"combine={method!r} is invalid. Valid: {list(COMBINE_METHODS)}"
            )
        out: Dict[str, Any] = {"combine": method}
        if method == "best_single":
            name = spec.get("model") or spec.get("model_id")
            if not name:
                raise ValueError("combine='best_single' requires the 'model' field")
            self.model_index(str(name))
            out["model"] = str(name)
            out["pool"] = FULL_POOL
            return out
        pool = str(spec.get("pool") or FULL_POOL)
        self.get_pool(pool)
        out["pool"] = pool
        if method == "weighted":
            wh = spec.get("weights")
            if not wh:
                raise ValueError(
                    "combine='weighted' requires the 'weights' field (a handle)"
                )
            recipe = self.get_weights_recipe(str(wh))
            if recipe.pool_handle != pool:
                raise ValueError(
                    f"weights {wh!r} were computed over {recipe.pool_handle!r}, but the strategy uses pool {pool!r}"
                )
            out["weights"] = str(wh)
        elif method == "trimmed_mean":
            trim = float(spec.get("trim_pct", 0.2))
            if not 0.0 <= trim < 0.5:
                raise ValueError(f"trim_pct={trim} outside [0, 0.5)")
            out["trim_pct"] = trim
        elif method == "dba":
            out["dba_max_iter"] = int(spec.get("dba_max_iter", 30))
        return out

    def _combine_window(
        self,
        spec: Dict[str, Any],
        preds: np.ndarray,
        exclude_window: Optional[int],
        pool_idx: Optional[Sequence[int]] = None,
    ) -> np.ndarray:
        method = spec["combine"]
        if method == "best_single":
            return apply_combination(preds, "best_single", model_pos=0)
        weights = None
        if method == "weighted":
            recipe = self.get_weights_recipe(spec["weights"])
            idx = (
                list(pool_idx)
                if pool_idx is not None
                else self.pool_for_window(recipe.pool_handle, exclude_window)
            )
            fit = self._fit_windows(recipe.fit_windows, exclude=exclude_window)
            if not fit:
                weights = np.ones(len(idx), dtype=float) / len(idx)
            else:
                weights, _ = resolve_recipe(
                    recipe,
                    self.y_true[fit],
                    self.y_preds[np.ix_(fit, idx)],
                    names=[self.model_names[i] for i in idx],
                )
        return apply_combination(
            preds,
            method,
            weights=weights,
            trim_pct=float(spec.get("trim_pct", 0.2)),
            dba_max_iter=int(spec.get("dba_max_iter", 30)),
            dba_random_state=int(spec.get("dba_random_state", 7)),
        )

    def backtest(self, spec: Dict[str, Any]) -> Tuple[np.ndarray, Dict[str, Any]]:
        spec = self.normalize_spec(spec)
        single = spec["combine"] == "best_single"
        out = np.full((self.n_windows, self.horizon), np.nan, dtype=float)
        for i in range(self.n_windows):
            idx = (
                [self.model_index(spec["model"])]
                if single
                else self.pool_for_window(spec["pool"], exclude_window=i)
            )
            window_preds = self.y_preds[i][idx, :]
            out[i, :] = self._combine_window(
                spec, window_preds, exclude_window=i, pool_idx=idx
            )
        return (out, spec)

    def apply_to_test(self, spec: Dict[str, Any]) -> Tuple[np.ndarray, Dict[str, Any]]:
        spec = self.normalize_spec(spec)
        debug: Dict[str, Any] = {"method": spec["combine"], "spec": dict(spec)}
        if spec["combine"] == "best_single":
            pos = self.model_index(spec["model"])
            debug["chosen_model"] = spec["model"]
            return (self.test_preds[pos, :].copy(), debug)
        idx = self.get_pool(spec["pool"])
        debug["pool_models"] = [self.model_names[i] for i in idx]
        preds = self.test_preds[idx, :]
        combined = self._combine_window(spec, preds, exclude_window=None)
        if spec["combine"] == "weighted":
            debug["weights_handle"] = spec["weights"]
            debug["weights_resolved"] = self.resolved_weights_map(spec["weights"])
        return (combined, debug)

    def _score_metrics(
        self, combined: np.ndarray
    ) -> Tuple[Dict[str, float], List[Dict[str, float]]]:
        cfg = self.config
        per_window = [
            M.all_metrics(
                self.y_true[i],
                combined[i],
                zero=cfg.mape_zero,
                epsilon=cfg.mape_epsilon,
            )
            for i in range(self.n_windows)
        ]
        agg = M.all_metrics(
            self.y_true.reshape(-1),
            combined.reshape(-1),
            zero=cfg.mape_zero,
            epsilon=cfg.mape_epsilon,
        )
        pocids = [w["POCID"] for w in per_window]
        agg["POCID"] = float(np.nanmean(pocids)) if pocids else float("nan")
        return (agg, per_window)

    def baseline_aggregate(self) -> Dict[str, float]:
        if self._baseline_agg is None:
            self._compute_anchor()
        return self._baseline_agg

    def baseline_per_window(self) -> List[Dict[str, float]]:
        if self._baseline_windows is None:
            self._compute_anchor()
        return self._baseline_windows

    def _compute_anchor(self) -> None:
        combined, _ = self.backtest({"combine": "mean", "pool": FULL_POOL})
        self._baseline_agg, self._baseline_windows = self._score_metrics(combined)

    def auto_score_weights(
        self, candidate_presets: Optional[Sequence[str]] = None
    ) -> Dict[str, Any]:
        presets = [str(p) for p in candidate_presets or SCORE_PRESETS]
        reference = dict(SCORE_PRESETS["balanced"])
        info: Dict[str, Any] = {
            "name": "balanced",
            "weights": reference,
            "held_out": None,
            "candidates": presets,
            "skipped": "",
        }
        usable = [
            a
            for a in self.attempts
            if a.per_window
            and len(a.per_window) == self.n_windows
            and np.isfinite(a.score)
        ]
        if self.n_windows < 2 or len(usable) < 2:
            info["skipped"] = (
                "fewer than 2 validation windows or fewer than 2 scored attempts"
            )
            return info
        anchor_windows = self.baseline_per_window()
        best_name: Optional[str] = None
        best_held = float("inf")
        for name in presets:
            weights = dict(SCORE_PRESETS.get(name, reference))
            held_out: List[float] = []
            for w in range(self.n_windows):
                fit_windows = [i for i in range(self.n_windows) if i != w]
                selected = min(
                    usable,
                    key=lambda a: _composite_from_windows(
                        a.per_window, anchor_windows, fit_windows, weights
                    ),
                )
                held_out.append(
                    _composite_from_windows(
                        selected.per_window, anchor_windows, [w], reference
                    )
                )
            held_out = [h for h in held_out if np.isfinite(h)]
            if not held_out:
                continue
            mean_held = float(np.mean(held_out))
            if mean_held < best_held:
                best_name, best_held = (name, mean_held)
        if best_name is None:
            info["skipped"] = "no candidate preset produced a finite held-out score"
            return info
        info.update(
            {
                "name": best_name,
                "weights": dict(SCORE_PRESETS[best_name]),
                "held_out": best_held,
            }
        )
        return info

    def active_score_weights(self) -> Dict[str, float]:
        if self._active_score_weights:
            return dict(self._active_score_weights)
        return self.config.score_weights()

    @staticmethod
    def _window_score_values(per_window_scores: Sequence[float], mode: str) -> float:
        vals = [float(v) for v in per_window_scores if np.isfinite(v)]
        if not vals:
            return float("inf")
        if mode == "last":
            return vals[-1]
        if mode == "last2":
            return float(np.mean(vals[-2:]))
        if mode == "weighted":
            if len(vals) == 3:
                w = np.array([0.2, 0.3, 0.5], dtype=float)
            else:
                w = np.arange(1, len(vals) + 1, dtype=float)
                w /= w.sum()
            return float(np.dot(w, vals))
        return float(np.mean(vals))

    def _window_score(self, per_window_scores: Sequence[float]) -> float:
        return self._window_score_values(
            per_window_scores, str(getattr(self.config, "score_window_mode", "mean"))
        )

    def preset_score(self, attempt: Attempt, preset: str) -> float:
        if preset not in SCORE_PRESETS:
            raise ValueError(f"unknown score preset {preset!r}")
        weights = dict(SCORE_PRESETS[preset])
        anchor = self.baseline_per_window()
        scores = [
            float(M.composite_score(attempt.per_window[i], anchor[i], weights))
            for i in range(min(len(attempt.per_window), len(anchor)))
        ]
        return self._window_score_values(
            scores, str(getattr(self.config, "score_window_mode", "mean"))
        )

    def preset_scores(
        self, attempt: Attempt, presets: Optional[Sequence[str]] = None
    ) -> Dict[str, float]:
        names = list(presets or FINAL_SCORE_PRESETS)
        return {name: self.preset_score(attempt, name) for name in names}

    def ranked_attempts_for_preset(
        self, preset: str, attempts: Optional[Sequence[Attempt]] = None
    ) -> List[Attempt]:
        pool = list(attempts if attempts is not None else self.attempts)
        return sorted(
            pool,
            key=lambda a: (
                float("inf")
                if not np.isfinite(self.preset_score(a, preset))
                else self.preset_score(a, preset)
            ),
        )

    def best_attempt_for_preset(
        self, preset: str, attempts: Optional[Sequence[Attempt]] = None
    ) -> Optional[Attempt]:
        ranked = self.ranked_attempts_for_preset(preset, attempts)
        return ranked[0] if ranked else None

    def _preset_ref(self, attempt: Attempt, preset: str) -> Dict[str, Any]:
        score = self.preset_score(attempt, preset)
        return {
            "id": attempt.attempt_id,
            "strategy": _spec_label(attempt.spec),
            "origin": attempt.origin,
            "n_models": attempt.n_models,
            "score": round(float(score), 4) if np.isfinite(score) else None,
        }

    def preset_board(
        self, presets: Optional[Sequence[str]] = None, top_n: int = 3
    ) -> Dict[str, Dict[str, Any]]:
        names = list(presets or FINAL_SCORE_PRESETS)
        out: Dict[str, Dict[str, Any]] = {}
        for preset in names:
            ranked = self.ranked_attempts_for_preset(preset)
            seeds = [a for a in ranked if a.origin == "baseline"]
            agents = [a for a in ranked if a.origin != "baseline"]
            out[preset] = {
                "best": self._preset_ref(ranked[0], preset) if ranked else None,
                "best_seed": self._preset_ref(seeds[0], preset) if seeds else None,
                "best_agent": self._preset_ref(agents[0], preset) if agents else None,
                "top": [
                    self._preset_ref(a, preset) for a in ranked[: max(1, int(top_n))]
                ],
            }
        return out

    def apply_final_preset(self, preset: str) -> Optional[Attempt]:
        if preset not in SCORE_PRESETS:
            raise ValueError(f"unknown score preset {preset!r}")
        self.apply_score_weights(SCORE_PRESETS[preset])
        return self.best_attempt()

    def apply_score_weights(self, weights: Dict[str, float]) -> "ReactState":
        self._active_score_weights = dict(weights)
        anchor_windows = self.baseline_per_window()
        for a in self.attempts:
            a.per_window_scores = [
                float(M.composite_score(a.per_window[i], anchor_windows[i], weights))
                for i in range(min(len(a.per_window), len(anchor_windows)))
            ]
            a.score = self._window_score(a.per_window_scores)
        return self

    def evaluate(
        self,
        spec: Dict[str, Any],
        rationale: str = "",
        origin: str = "agent",
        iteration: Optional[int] = None,
    ) -> Tuple[Attempt, bool]:
        combined, norm = self.backtest(spec)
        key = _canonical(norm)
        if key in self._attempt_by_spec:
            existing = self._attempt_by_spec[key]
            if origin == "agent" and existing.origin == "baseline":
                existing.agent_converged = True
                if rationale and (not existing.agent_rationale):
                    existing.agent_rationale = rationale
            return (existing, False)
        agg, per_window = self._score_metrics(combined)
        weights = self.active_score_weights()
        anchor_windows = self.baseline_per_window()
        per_window_scores = [
            float(M.composite_score(per_window[i], anchor_windows[i], weights))
            for i in range(min(len(per_window), len(anchor_windows)))
        ]
        score = self._window_score(per_window_scores)
        residuals = (combined - self.y_true).reshape(-1)
        self._attempt_seq += 1
        n_models = (
            1 if norm["combine"] == "best_single" else len(self.get_pool(norm["pool"]))
        )
        attempt = Attempt(
            attempt_id=f"a{self._attempt_seq}",
            spec=norm,
            origin=origin,
            aggregate=agg,
            per_window=per_window,
            score=score,
            rationale=rationale,
            iteration=iteration,
            n_models=n_models,
            per_window_scores=[float(v) for v in per_window_scores],
            residuals=[float(v) for v in residuals],
        )
        self.attempts.append(attempt)
        self._attempt_by_spec[key] = attempt
        return (attempt, True)

    def numerical_twin(self, attempt: Attempt) -> Optional[Attempt]:
        for other in self.attempts:
            if other is attempt:
                continue
            if _numerically_identical(other.residuals, attempt.residuals):
                return other
        return None

    def blended_score(self, attempt: Attempt) -> float:
        own = float("inf") if not np.isfinite(attempt.score) else float(attempt.score)
        alpha = float(self.config.final_prior_alpha)
        if alpha <= 0.0 or not self.strategy_prior or (not np.isfinite(own)):
            return own
        prior = self.strategy_prior.get(_spec_label(attempt.spec))
        if prior is None or not np.isfinite(prior):
            return own
        return (1.0 - alpha) * own + alpha * float(prior)

    def ranked_attempts(self, blended: bool = False) -> List[Attempt]:
        key = (
            self.blended_score
            if blended
            else lambda a: float("inf") if not np.isfinite(a.score) else a.score
        )
        return sorted(self.attempts, key=key)

    def best_attempt(self) -> Optional[Attempt]:
        ranked = self.ranked_attempts()
        return ranked[0] if ranked else None

    def rank_of(self, attempt: Attempt) -> int:
        return self.ranked_attempts().index(attempt) + 1

    def apply_ensemble(
        self, top_m: int = 3, eta: float = 5.0
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        ranked = [a for a in self.ranked_attempts() if np.isfinite(a.score)]
        if not ranked:
            raise ValueError("no finite-scoring attempt to apply")
        chosen = ranked[: max(1, int(top_m))]
        forecasts, debugs = ([], [])
        for attempt in chosen:
            fc, dbg = self.apply_to_test(attempt.spec)
            forecasts.append(np.asarray(fc, dtype=float))
            debugs.append(dbg)
        stacked = np.vstack(forecasts)
        scores = np.array([a.score for a in chosen], dtype=float)
        scale = float(np.median(scores))
        if not np.isfinite(scale) or scale <= 0:
            scale = 1.0
        z = -float(eta) * (scores / scale)
        z -= z.max()
        w = np.exp(z)
        w = w / w.sum() if w.sum() > 0 else np.ones(len(chosen)) / len(chosen)
        combined = np.tensordot(w, stacked, axes=1)
        debug: Dict[str, Any] = {
            "method": "ensemble",
            "top_m": len(chosen),
            "eta": float(eta),
            "members": [
                {
                    "attempt_id": a.attempt_id,
                    "strategy": _spec_label(a.spec),
                    "origin": a.origin,
                    "score": round(float(a.score), 5),
                    "share_pct": round(100.0 * float(wi), 1),
                }
                for a, wi in zip(chosen, w)
            ],
            "member_debug": debugs,
        }
        return (combined, debug)

    def apply_mcs(
        self,
        alpha: float = 0.1,
        max_members: Optional[int] = None,
        score_margin: float = 0.1,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        ranked = [a for a in self.ranked_attempts() if np.isfinite(a.score)]
        if not ranked:
            raise ValueError("no finite-scoring attempt to apply")
        try:
            from carte.diagnostics import diebold_mariano
        except Exception:
            diebold_mariano = None
        leader = ranked[0]
        leader_fc, _ = self.apply_to_test(leader.spec)
        leader_fc = np.asarray(leader_fc, dtype=float)
        scale = (
            float(np.nanmax(np.abs(leader_fc)))
            if np.any(np.isfinite(leader_fc))
            else 0.0
        )
        scale_limit = 1000.0 * max(scale, 1.0)
        members: List[Attempt] = [leader]
        member_forecasts: List[np.ndarray] = [leader_fc]
        rejected: List[Dict[str, Any]] = []
        cap = int(max_members) if max_members else 0
        for candidate in ranked[1:]:
            if cap and len(members) >= cap:
                break
            if float(candidate.score) - float(leader.score) > float(score_margin):
                rejected.append(
                    {"attempt_id": candidate.attempt_id, "reason": "score_margin"}
                )
                continue
            if candidate.residuals is None or leader.residuals is None:
                continue
            if any(
                (
                    _numerically_identical(candidate.residuals, m.residuals)
                    for m in members
                )
            ):
                continue
            if diebold_mariano is None:
                continue
            try:
                dm = diebold_mariano(
                    np.asarray(leader.residuals),
                    np.asarray(candidate.residuals),
                    loss="squared",
                    h=1,
                )
                p = float(dm.get("p_value"))
            except Exception:
                continue
            if not np.isfinite(p):
                continue
            if p < float(alpha):
                rejected.append(
                    {
                        "attempt_id": candidate.attempt_id,
                        "reason": "dm",
                        "p_value": round(p, 4),
                    }
                )
                continue
            fc, _ = self.apply_to_test(candidate.spec)
            fc = np.asarray(fc, dtype=float)
            if (
                not np.all(np.isfinite(fc))
                or float(np.nanmax(np.abs(fc))) > scale_limit
            ):
                rejected.append(
                    {
                        "attempt_id": candidate.attempt_id,
                        "reason": "degenerate_forecast",
                    }
                )
                continue
            members.append(candidate)
            member_forecasts.append(fc)
        if len(members) > 1:
            combined = np.vstack(member_forecasts).mean(axis=0)
        else:
            combined = member_forecasts[0]
        debug: Dict[str, Any] = {
            "method": "mcs",
            "alpha": float(alpha),
            "score_margin": float(score_margin),
            "n_members": len(members),
            "members": [
                {
                    "attempt_id": a.attempt_id,
                    "strategy": _spec_label(a.spec),
                    "origin": a.origin,
                    "score": round(float(a.score), 5),
                }
                for a in members
            ],
            "rejected": rejected,
        }
        return (combined, debug)

    def selection_confidence(self) -> Dict[str, Any]:
        ranked = self.ranked_attempts()
        out: Dict[str, Any] = {
            "n_windows": self.n_windows,
            "n_attempts": len(ranked),
            "winner": ranked[0].attempt_id if ranked else None,
            "runner_up": None,
            "margin": None,
            "bootstrap_pvalue": None,
            "dm_pvalue": None,
            "verdict": "no_comparison",
        }
        if len(ranked) < 2:
            return out
        best = ranked[0]
        second = None
        skipped = 0
        for candidate in ranked[1:]:
            if _numerically_identical(best.residuals, candidate.residuals):
                skipped += 1
                continue
            second = candidate
            break
        out["twins_skipped"] = skipped
        if second is None:
            out["verdict"] = "no_distinct_alternative"
            return out
        out["runner_up"] = second.attempt_id
        if np.isfinite(best.score) and np.isfinite(second.score):
            scale = abs(best.score) or 1.0
            out["margin"] = round(float((second.score - best.score) / scale), 5)
        try:
            from carte.diagnostics import diebold_mariano, paired_bootstrap_score
        except Exception:
            return out
        if len(best.per_window_scores) >= 3 and len(second.per_window_scores) >= 3:
            boot = paired_bootstrap_score(
                np.asarray(best.per_window_scores), np.asarray(second.per_window_scores)
            )
            p = boot.get("p_value")
            out["bootstrap_pvalue"] = (
                round(float(p), 4) if p is not None and np.isfinite(p) else None
            )
        if best.residuals and second.residuals:
            dm = diebold_mariano(
                np.asarray(best.residuals),
                np.asarray(second.residuals),
                loss="squared",
                h=1,
            )
            p = dm.get("p_value")
            out["dm_pvalue"] = (
                round(float(p), 4) if p is not None and np.isfinite(p) else None
            )
        alpha = 0.1
        min_windows_for_bootstrap = 5
        bootstrap_reliable = self.n_windows >= min_windows_for_bootstrap
        out["alpha"] = alpha
        out["bootstrap_reliable"] = bootstrap_reliable
        votes = [out["dm_pvalue"]]
        if bootstrap_reliable:
            votes.append(out["bootstrap_pvalue"])
        votes = [p for p in votes if p is not None]
        if not votes:
            out["verdict"] = "undetermined"
        elif all((p < alpha for p in votes)):
            out["verdict"] = "separated"
        elif all((p >= alpha for p in votes)):
            out["verdict"] = "indistinguishable"
        else:
            out["verdict"] = "weak"
        return out

    def verify_provenance(self) -> Dict[str, Any]:
        successful = [c for c in self.tools_called if c.get("ok")]
        evaluate_calls = sum(
            (1 for c in successful if c.get("tool") == "evaluate_strategy")
        )
        agent_attempts = [a for a in self.attempts if a.origin == "agent"]
        expected = self.n_windows * self.horizon
        all_backtested = all(
            (
                len(a.residuals) == expected
                and len(a.per_window_scores) == self.n_windows
                for a in self.attempts
            )
        )
        evaluated_via_tool = evaluate_calls >= len(agent_attempts)
        checks = {
            "n_tool_calls": len(self.tools_called),
            "n_successful": len(successful),
            "n_failed": len(self.tools_called) - len(successful),
            "n_evaluate_calls": evaluate_calls,
            "n_agent_attempts": len(agent_attempts),
            "n_baseline_attempts": len(self.attempts) - len(agent_attempts),
            "agent_called_tools": bool(successful),
            "evaluated_via_tool": evaluated_via_tool,
            "all_backtested": all_backtested,
        }
        checks["provenance_ok"] = bool(
            checks["all_backtested"]
            and checks["evaluated_via_tool"]
            and (checks["agent_called_tools"] or not agent_attempts)
        )
        return checks

    def log_tool(
        self, name: str, args: Dict[str, Any], ok: bool, error: str = "", kind: str = ""
    ) -> None:
        entry: Dict[str, Any] = {"tool": name, "args": args, "ok": bool(ok)}
        if error:
            entry["error"] = error
            entry["kind"] = kind
        self.tools_called.append(entry)
        if not ok:
            self.tool_errors.append(
                {"tool": name, "args": args, "error": error, "kind": kind}
            )
