from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Sequence, Tuple
import numpy as np

EPS = 1e-12
WEIGHT_METHODS = (
    "inverse_error",
    "softmax_neg_error",
    "error_trend",
    "ols",
    "feature_based",
    "pooled_meta_model",
    "best_per_horizon",
    "topk_mean_per_horizon",
    "forward_selection",
)
ERROR_METRICS = ("rmse", "mae", "smape")


def project_simplex(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=float).ravel()
    n = v.size
    if n == 0:
        return v
    if not np.all(np.isfinite(v)) or np.all(v <= 0):
        return np.ones(n) / n
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u)
    rho_idx = np.nonzero(u * np.arange(1, n + 1) > cssv - 1.0)[0]
    if rho_idx.size == 0:
        return np.ones(n) / n
    rho = rho_idx[-1]
    theta = (cssv[rho] - 1.0) / (rho + 1.0)
    w = np.maximum(v - theta, 0.0)
    s = w.sum()
    return w / s if s > 0 else np.ones(n) / n


def _uniform(n: int) -> np.ndarray:
    return np.ones(int(n), dtype=float) / max(1, int(n))


def _softmax_neg(errors: np.ndarray, eta: float = 1.0) -> np.ndarray:
    e = np.asarray(errors, dtype=float).ravel()
    finite = e[np.isfinite(e)]
    if finite.size == 0:
        return _uniform(e.size)
    scale = float(np.median(finite)) or 1.0
    z = -float(eta) * (e / scale)
    z = np.where(np.isfinite(z), z, -np.inf)
    z = z - np.max(z[np.isfinite(z)], initial=0.0)
    out = np.exp(z)
    total = out.sum()
    return out / total if total > 0 else _uniform(e.size)


def per_model_error(
    y_true: np.ndarray,
    y_pool: np.ndarray,
    metric: str = "rmse",
    per_horizon: bool = False,
) -> np.ndarray:
    y_true = np.asarray(y_true, dtype=float)
    y_pool = np.asarray(y_pool, dtype=float)
    if y_pool.ndim != 3:
        raise ValueError(f"y_pool must be (n_fit, n_pool, horizon), got {y_pool.shape}")
    diff = y_pool - y_true[:, None, :]
    metric = str(metric).lower()
    if metric == "smape":
        denom = np.abs(y_pool) + np.abs(y_true[:, None, :])
        denom = np.where(denom == 0, np.nan, denom)
        pointwise = 2.0 * np.abs(diff) / denom
    elif metric == "mae":
        pointwise = np.abs(diff)
    elif metric == "rmse":
        pointwise = diff**2
    else:
        raise ValueError(f"unknown error metric: {metric!r} (valid: {ERROR_METRICS})")
    axis: Tuple[int, ...] = (0,) if per_horizon else (0, 2)
    with np.errstate(invalid="ignore"):
        agg = np.nanmean(pointwise, axis=axis)
    if metric == "rmse":
        agg = np.sqrt(agg)
    return np.nan_to_num(np.asarray(agg, dtype=float), nan=np.inf, posinf=np.inf)


def weights_inverse_error(
    y_true: np.ndarray,
    y_pool: np.ndarray,
    metric: str = "rmse",
    power: float = 1.0,
    shrinkage: float = 0.0,
    per_horizon: bool = False,
    eps: float = 1e-08,
) -> np.ndarray:
    err = per_model_error(y_true, y_pool, metric=metric, per_horizon=per_horizon)
    inv = 1.0 / np.power(err + eps, float(power))
    inv = np.where(np.isfinite(inv), inv, 0.0)

    def _norm(col: np.ndarray) -> np.ndarray:
        s = col.sum()
        w = col / s if s > 0 else _uniform(col.size)
        if shrinkage > 0:
            w = (1.0 - shrinkage) * w + shrinkage * _uniform(col.size)
        return project_simplex(w)

    if inv.ndim == 1:
        return _norm(inv)
    return np.stack([_norm(inv[:, h]) for h in range(inv.shape[1])], axis=1)


def weights_softmax_neg_error(
    y_true: np.ndarray,
    y_pool: np.ndarray,
    metric: str = "rmse",
    eta: float = 1.0,
    per_horizon: bool = False,
    normalize_scale: bool = True,
) -> np.ndarray:
    err = per_model_error(y_true, y_pool, metric=metric, per_horizon=per_horizon)

    def _soft(col: np.ndarray) -> np.ndarray:
        finite = col[np.isfinite(col)]
        if finite.size == 0:
            return _uniform(col.size)
        scale = float(np.median(finite)) if normalize_scale else 1.0
        if not np.isfinite(scale) or scale <= 0:
            scale = 1.0
        z = -float(eta) * (col / scale)
        z = np.where(np.isfinite(z), z, -np.inf)
        z = z - np.max(z[np.isfinite(z)], initial=0.0)
        e = np.exp(z)
        s = e.sum()
        return e / s if s > 0 else _uniform(col.size)

    if err.ndim == 1:
        return _soft(err)
    return np.stack([_soft(err[:, h]) for h in range(err.shape[1])], axis=1)


def weights_error_trend(
    y_true: np.ndarray,
    y_pool: np.ndarray,
    metric: str = "mae",
    eta: float = 1.0,
    damping: Optional[float] = None,
    eps: float = 1e-08,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    y_true = np.asarray(y_true, dtype=float)
    y_pool = np.asarray(y_pool, dtype=float)
    n_fit, n_pool, horizon = y_pool.shape
    if n_fit < 3:
        w = weights_softmax_neg_error(y_true, y_pool, metric=metric, eta=eta)
        return (
            w,
            {
                "mode": "softmax_neg_error_fallback",
                "reason": f"needs at least 3 windows to fit a trend, got {n_fit}",
            },
        )
    grid = _pointwise_error_grid(y_true, y_pool, metric)
    w_index = np.arange(n_fit, dtype=float)
    centred = w_index - w_index.mean()
    denom = float(np.sum(centred**2)) or 1.0
    with np.errstate(invalid="ignore"):
        slopes = np.einsum("w,wmh->mh", centred, np.nan_to_num(grid, nan=0.0)) / denom
    model_slope = np.nanmedian(slopes, axis=1)
    with np.errstate(invalid="ignore"):
        level = np.nanmean(grid[-1], axis=1)
    if damping is None:
        sign = np.sign(slopes)
        with np.errstate(invalid="ignore"):
            agree = np.nanmean(sign == np.sign(model_slope)[:, None], axis=1)
        damp = np.clip(2.0 * (agree - 0.5), 0.0, 1.0)
        damp_mode = "adaptive"
    else:
        damp = np.full(n_pool, float(np.clip(damping, 0.0, 1.0)))
        damp_mode = "fixed"
    predicted = level + damp * model_slope
    floor = 0.05 * np.nanmax(np.abs(level)) if np.any(np.isfinite(level)) else eps
    predicted = np.maximum(predicted, max(float(floor), eps))
    predicted = np.where(np.isfinite(predicted), predicted, np.inf)
    if not np.any(np.isfinite(predicted)):
        return (_uniform(n_pool), {"mode": "uniform_no_finite_error"})
    scale = float(np.nanmedian(predicted[np.isfinite(predicted)])) or 1.0
    z = -float(eta) * (predicted / scale)
    z = np.where(np.isfinite(z), z, -np.inf)
    z = z - np.max(z[np.isfinite(z)], initial=0.0)
    e = np.exp(z)
    s = e.sum()
    w = e / s if s > 0 else _uniform(n_pool)
    finite_slope = model_slope[np.isfinite(model_slope)]
    return (
        project_simplex(w),
        {
            "mode": "error_trend",
            "damping": damp_mode,
            "mean_damping": round(float(np.nanmean(damp)), 3),
            "n_worsening": int(np.sum(finite_slope > 0)),
            "n_improving": int(np.sum(finite_slope < 0)),
            "n_points_per_model": int(n_fit * horizon),
        },
    )


def _pointwise_error_grid(
    y_true: np.ndarray, y_pool: np.ndarray, metric: str
) -> np.ndarray:
    diff = y_pool - y_true[:, None, :]
    metric = str(metric).lower()
    if metric == "smape":
        denom = np.abs(y_pool) + np.abs(y_true[:, None, :])
        denom = np.where(denom == 0, np.nan, denom)
        return 2.0 * np.abs(diff) / denom
    if metric in ("mae", "rmse"):
        return np.abs(diff)
    raise ValueError(f"unknown error metric: {metric!r} (valid: {ERROR_METRICS})")


def _point_error(truth: np.ndarray, pred: np.ndarray, metric: str) -> float:
    if metric == "mae":
        return float(np.nanmean(np.abs(pred - truth)))
    if metric == "smape":
        denom = np.abs(pred) + np.abs(truth)
        denom = np.where(denom == 0, np.nan, denom)
        return float(np.nanmean(2.0 * np.abs(pred - truth) / denom))
    return float(np.sqrt(np.nanmean((pred - truth) ** 2)))


def forward_selection_counts(
    y_true: np.ndarray, y_pool: np.ndarray, max_steps: int = 20, metric: str = "rmse"
) -> np.ndarray:
    truth = np.asarray(y_true, dtype=float).reshape(-1)
    pool = np.asarray(y_pool, dtype=float)
    preds = pool.transpose(1, 0, 2).reshape(pool.shape[1], -1)
    n_pool = preds.shape[0]
    counts = np.zeros(n_pool, dtype=float)
    running = np.zeros(preds.shape[1], dtype=float)
    total = 0
    best = float("inf")
    for _ in range(max(1, int(max_steps))):
        errors = [
            _point_error(truth, (running + preds[j]) / (total + 1), metric)
            for j in range(n_pool)
        ]
        j = int(np.argmin(errors))
        if not np.isfinite(errors[j]) or (total > 0 and errors[j] >= best - 1e-12):
            break
        running = running + preds[j]
        total += 1
        counts[j] += 1.0
        best = errors[j]
    if counts.sum() <= 0:
        return np.ones(n_pool, dtype=float)
    return counts


def weights_forward_selection(
    y_true: np.ndarray, y_pool: np.ndarray, max_steps: int = 20, metric: str = "rmse"
) -> np.ndarray:
    counts = forward_selection_counts(
        y_true, y_pool, max_steps=max_steps, metric=metric
    )
    total = counts.sum()
    return counts / total if total > 0 else _uniform(counts.size)


def weights_best_per_horizon(
    y_true: np.ndarray, y_pool: np.ndarray, metric: str = "rmse"
) -> np.ndarray:
    err = per_model_error(y_true, y_pool, metric=metric, per_horizon=True)
    n_pool, horizon = err.shape
    weights = np.zeros((n_pool, horizon), dtype=float)
    for h in range(horizon):
        column = np.where(np.isfinite(err[:, h]), err[:, h], np.inf)
        if not np.any(np.isfinite(column)):
            weights[:, h] = _uniform(n_pool)
            continue
        weights[int(np.argmin(column)), h] = 1.0
    return weights


def weights_topk_mean_per_horizon(
    y_true: np.ndarray, y_pool: np.ndarray, k: int = 3, metric: str = "rmse"
) -> np.ndarray:
    err = per_model_error(y_true, y_pool, metric=metric, per_horizon=True)
    n_pool, horizon = err.shape
    k = int(np.clip(int(k), 1, n_pool))
    weights = np.zeros((n_pool, horizon), dtype=float)
    for h in range(horizon):
        column = np.where(np.isfinite(err[:, h]), err[:, h], np.inf)
        if not np.any(np.isfinite(column)):
            weights[:, h] = _uniform(n_pool)
            continue
        keep = np.argsort(column)[:k]
        weights[keep, h] = 1.0 / keep.size
    return weights


def weights_ols(
    y_true: np.ndarray,
    y_pool: np.ndarray,
    l2: float = 0.0,
    nonneg: bool = True,
    per_horizon: bool = False,
) -> np.ndarray:
    y_true = np.asarray(y_true, dtype=float)
    y_pool = np.asarray(y_pool, dtype=float)
    n_pool = y_pool.shape[1]

    def _solve(X: np.ndarray, y: np.ndarray) -> np.ndarray:
        mask = np.isfinite(y) & np.all(np.isfinite(X), axis=1)
        X, y = (X[mask], y[mask])
        if X.shape[0] < 2:
            return _uniform(n_pool)
        A = X.T @ X + float(l2) * np.eye(n_pool)
        b = X.T @ y
        try:
            w = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            w = np.linalg.pinv(A) @ b
        if not np.all(np.isfinite(w)):
            return _uniform(n_pool)
        if nonneg:
            return project_simplex(w)
        s = w.sum()
        return w / s if abs(s) > EPS else _uniform(n_pool)

    if not per_horizon:
        X = np.transpose(y_pool, (0, 2, 1)).reshape(-1, n_pool)
        return _solve(X, y_true.reshape(-1))
    return np.stack(
        [_solve(y_pool[:, :, h], y_true[:, h]) for h in range(y_true.shape[1])], axis=1
    )


def weights_feature_based(
    y_true: np.ndarray,
    y_pool: np.ndarray,
    metric: str = "smape",
    eta: float = 1.0,
    n_estimators: int = 40,
    max_depth: int = 2,
    random_state: int = 0,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    y_true = np.asarray(y_true, dtype=float)
    y_pool = np.asarray(y_pool, dtype=float)
    n_fit, n_pool, _ = y_pool.shape
    err_per_window = np.stack(
        [
            per_model_error(y_true[i : i + 1], y_pool[i : i + 1], metric=metric)
            for i in range(n_fit)
        ]
    )

    def _softmax_fallback(reason: str) -> Tuple[np.ndarray, Dict[str, Any]]:
        w = weights_softmax_neg_error(y_true, y_pool, metric=metric, eta=eta)
        return (
            w,
            {"mode": "softmax_fallback", "reason": reason, "n_windows": int(n_fit)},
        )

    if n_fit < 3:
        return _softmax_fallback(f"only {n_fit} fitting windows")
    try:
        from xgboost import XGBRegressor
    except Exception:
        return _softmax_fallback("xgboost unavailable")
    feats = np.stack([_window_features(y_true[i]) for i in range(n_fit)])
    if n_fit < 2 * feats.shape[1]:
        return _softmax_fallback(
            f"sample too small ({n_fit} windows x {feats.shape[1]} features)"
        )
    predicted = np.zeros(n_pool, dtype=float)
    try:
        for j in range(n_pool):
            target = err_per_window[:, j]
            if not np.all(np.isfinite(target)):
                return _softmax_fallback("non-finite target for the meta-model")
            model = XGBRegressor(
                n_estimators=int(n_estimators),
                max_depth=int(max_depth),
                learning_rate=0.1,
                random_state=int(random_state),
                verbosity=0,
            )
            model.fit(feats, target)
            predicted[j] = float(np.mean(model.predict(feats)))
    except Exception as exc:
        return _softmax_fallback(f"meta-model training failed: {type(exc).__name__}")
    scale = float(np.median(predicted[np.isfinite(predicted)])) or 1.0
    z = -float(eta) * (predicted / scale)
    z -= np.max(z)
    e = np.exp(z)
    w = e / e.sum() if e.sum() > 0 else _uniform(n_pool)
    return (
        w,
        {"mode": "xgboost", "n_features": int(feats.shape[1]), "n_samples": int(n_fit)},
    )


def _window_features(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y, dtype=float)
    y = y[np.isfinite(y)]
    if y.size < 2:
        return np.zeros(5, dtype=float)
    level = float(np.mean(y))
    disp = float(np.std(y))
    slope = float(np.polyfit(np.arange(y.size), y, 1)[0]) if y.size >= 2 else 0.0
    scale = abs(level) + EPS
    if y.size >= 3 and np.std(y) > EPS:
        c = np.corrcoef(y[:-1], y[1:])[0, 1]
        acf1 = float(c) if np.isfinite(c) else 0.0
    else:
        acf1 = 0.0
    return np.array(
        [level / scale, disp / scale, slope / scale, acf1, float(y.size)], dtype=float
    )


@dataclass
class WeightsRecipe:
    method: str
    pool_handle: str
    fit_windows: Optional[Tuple[int, ...]] = None
    per_horizon: bool = False
    params: Dict[str, Any] = field(default_factory=dict)
    resolved: Optional[np.ndarray] = None
    meta: Dict[str, Any] = field(default_factory=dict)

    def spec(self) -> Dict[str, Any]:
        return {
            "method": self.method,
            "pool": self.pool_handle,
            "fit_windows": list(self.fit_windows)
            if self.fit_windows is not None
            else "all",
            "per_horizon": bool(self.per_horizon),
            "params": dict(self.params),
        }


def resolve_recipe(
    recipe: WeightsRecipe,
    y_true: np.ndarray,
    y_pool: np.ndarray,
    names: Optional[Sequence[str]] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    method = str(recipe.method).lower()
    p = dict(recipe.params)
    n_pool = int(y_pool.shape[1])
    if y_pool.shape[0] == 0:
        return (_uniform(n_pool), {"mode": "uniform_no_fit_data"})
    if method == "pooled_meta_model":
        scores = p.get("model_scores") or p.get("predicted_errors") or {}
        kind = str(p.get("score_kind") or "error")
        if not isinstance(scores, dict) or not names:
            return (_uniform(n_pool), {"mode": "pooled_meta_model_no_predictions"})
        fold_names = [str(nm) for nm in names]
        if len(fold_names) != n_pool:
            return (_uniform(n_pool), {"mode": "pooled_meta_model_name_count_mismatch"})
        missing = [nm for nm in fold_names if scores.get(nm) is None]
        if kind == "margin":
            m = np.array(
                [
                    scores[nm] if scores.get(nm) is not None else -np.inf
                    for nm in fold_names
                ],
                dtype=float,
            )
            finite = m[np.isfinite(m)]
            if finite.size == 0:
                w = _uniform(n_pool)
            else:
                z = np.where(np.isfinite(m), m, -np.inf) - finite.max()
                e = np.exp(z)
                w = e / e.sum() if e.sum() > 0 else _uniform(n_pool)
        else:
            w = _softmax_neg(
                np.array(
                    [
                        scores.get(nm, np.inf) if scores.get(nm) is not None else np.inf
                        for nm in fold_names
                    ],
                    dtype=float,
                ),
                eta=float(p.get("eta", 1.0)),
            )
        return (
            w,
            {
                "mode": "pooled_meta_model",
                "score_kind": kind,
                "n_fold_models": n_pool,
                "n_without_a_prediction": len(missing),
            },
        )
    if method == "inverse_error":
        w = weights_inverse_error(
            y_true,
            y_pool,
            metric=p.get("metric", "rmse"),
            power=float(p.get("power", 1.0)),
            shrinkage=float(p.get("shrinkage", 0.0)),
            per_horizon=recipe.per_horizon,
        )
        return (w, {"mode": "inverse_error"})
    if method == "softmax_neg_error":
        w = weights_softmax_neg_error(
            y_true,
            y_pool,
            metric=p.get("metric", "rmse"),
            eta=float(p.get("eta", 1.0)),
            per_horizon=recipe.per_horizon,
        )
        return (w, {"mode": "softmax_neg_error"})
    if method == "error_trend":
        return weights_error_trend(
            y_true,
            y_pool,
            metric=p.get("metric", "mae"),
            eta=float(p.get("eta", 1.0)),
            damping=p.get("damping", None),
        )
    if method == "best_per_horizon":
        return (
            weights_best_per_horizon(y_true, y_pool, metric=p.get("metric", "rmse")),
            {"mode": "best_per_horizon"},
        )
    if method == "topk_mean_per_horizon":
        return (
            weights_topk_mean_per_horizon(
                y_true, y_pool, k=int(p.get("k", 3)), metric=p.get("metric", "rmse")
            ),
            {"mode": "topk_mean_per_horizon"},
        )
    if method == "forward_selection":
        return (
            weights_forward_selection(
                y_true,
                y_pool,
                max_steps=int(p.get("max_steps", 20)),
                metric=p.get("metric", "rmse"),
            ),
            {"mode": "forward_selection"},
        )
    if method == "ols":
        w = weights_ols(
            y_true,
            y_pool,
            l2=float(p.get("l2", 0.0)),
            nonneg=bool(p.get("nonneg", True)),
            per_horizon=recipe.per_horizon,
        )
        return (w, {"mode": "ols"})
    if method == "feature_based":
        return weights_feature_based(
            y_true,
            y_pool,
            metric=p.get("metric", "smape"),
            eta=float(p.get("eta", 1.0)),
        )
    raise ValueError(f"unknown weight method: {method!r} (valid: {WEIGHT_METHODS})")


def summarize_weights(w: np.ndarray, model_names: Sequence[str]) -> Dict[str, Any]:
    w = np.asarray(w, dtype=float)
    flat = w.mean(axis=1) if w.ndim == 2 else w
    order = np.argsort(flat)[::-1]
    total = float(flat.sum()) or 1.0
    top = [
        {
            "model": str(model_names[i]),
            "share_pct": round(100.0 * float(flat[i]) / total, 1),
        }
        for i in order[:3]
    ]
    active = int(np.sum(flat > 0.01))
    n = flat.size
    hhi = float(np.sum((flat / total) ** 2))
    concentration = (hhi - 1.0 / n) / (1.0 - 1.0 / n) if n > 1 else 1.0
    return {
        "n_models": int(n),
        "n_active": active,
        "concentration": round(float(np.clip(concentration, 0.0, 1.0)), 3),
        "top3": top,
        "per_horizon": bool(w.ndim == 2),
    }
