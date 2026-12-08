from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np

MIN_SERIES_FOR_POOLED_META_MODEL = 20
MIN_FINITE_TARGETS_PER_MODEL = 5
BASE_FEATURE_NAMES: Tuple[str, ...] = (
    "trend_strength",
    "seasonal_strength",
    "spectral_entropy",
    "acf1",
)
CATCH22_FEATURE_NAMES: Tuple[str, ...] = (
    "DN_HistogramMode_5",
    "DN_HistogramMode_10",
    "CO_f1ecac",
    "CO_FirstMin_ac",
    "CO_HistogramAMI_even_2_5",
    "CO_trev_1_num",
    "MD_hrv_classic_pnn40",
    "SB_BinaryStats_mean_longstretch1",
    "SB_TransitionMatrix_3ac_sumdiagcov",
    "PD_PeriodicityWang_th0_01",
    "CO_Embed2_Dist_tau_d_expfit_meandiff",
    "IN_AutoMutualInfoStats_40_gaussian_fmmi",
    "FC_LocalSimple_mean1_tauresrat",
    "DN_OutlierInclude_p_001_mdrmd",
    "DN_OutlierInclude_n_001_mdrmd",
    "SP_Summaries_welch_rect_area_5_1",
    "SB_BinaryStats_diff_longstretch0",
    "SB_MotifThree_quantile_hh",
    "SC_FluctAnal_2_rsrangefit_50_1_logi_prop_r1",
    "SC_FluctAnal_2_dfa_50_1_2_logi_prop_r1",
    "SP_Summaries_welch_rect_centroid",
    "FC_LocalSimple_mean3_stderr",
)
FEATURE_NAMES: Tuple[str, ...] = BASE_FEATURE_NAMES + CATCH22_FEATURE_NAMES


def _finite(x: Any, default: float = 0.0) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return default
    return v if np.isfinite(v) else default


def extract_meta_features(profile: Dict[str, Any]) -> np.ndarray:
    feats = (profile or {}).get("features", {}) or {}
    if not isinstance(feats, dict):
        feats = {}
    base = [
        _finite(profile.get("trend_strength")),
        _finite(profile.get("seasonal_strength")),
        _finite(feats.get("spectral_entropy")),
        _finite(feats.get("acf1")),
    ]
    c22 = (profile or {}).get("catch22")
    if not isinstance(c22, dict):
        c22 = {}
    return np.array(
        base + [_finite(c22.get(name)) for name in CATCH22_FEATURE_NAMES], dtype=float
    )


@dataclass
class MetaRow:
    dataset_index: int
    features: np.ndarray
    errors: Dict[str, float]


def build_meta_row(
    dataset_index: int,
    profile: Dict[str, Any],
    y_true: np.ndarray,
    y_preds: np.ndarray,
    model_names: Sequence[str],
    metric: str = "smape",
) -> MetaRow:
    from carte.weighting import per_model_error

    err = per_model_error(
        np.asarray(y_true, dtype=float), np.asarray(y_preds, dtype=float), metric=metric
    )
    errors = {str(name): float(e) for name, e in zip(model_names, err)}
    return MetaRow(
        dataset_index=int(dataset_index),
        features=extract_meta_features(profile),
        errors=errors,
    )


OBJECTIVES = ("per_model", "fforma")
FFORMA_BOOST_ROUNDS = 100


@dataclass
class PooledMetaModel:
    feature_names: Tuple[str, ...]
    model_names: List[str]
    regressors: Dict[str, Any] = field(default_factory=dict)
    booster: Any = None
    objective: str = "per_model"
    metric: str = "rmse"
    n_train_series: int = 0
    degenerate: bool = False

    def _check_features(self, x: np.ndarray) -> None:
        if x.shape[1] != len(self.feature_names):
            raise ValueError(
                f"this meta-model was fit on {len(self.feature_names)} features but {x.shape[1]} were passed. The feature set changed since it was trained; refit it (rerun the Phase-2 pre-pass) rather than mixing the two."
            )

    def predict_errors(
        self, features: np.ndarray, names: Sequence[str]
    ) -> Dict[str, Optional[float]]:
        if self.objective != "per_model":
            raise ValueError(
                f"predict_errors is a 'per_model' API; this model was fit with objective={self.objective!r}. Use predict_scores."
            )
        out: Dict[str, Optional[float]] = {}
        x = np.asarray(features, dtype=float).reshape(1, -1)
        self._check_features(x)
        for name in names:
            reg = self.regressors.get(str(name))
            out[str(name)] = float(reg.predict(x)[0]) if reg is not None else None
        return out

    def predict_scores(
        self, features: np.ndarray
    ) -> Tuple[Dict[str, Optional[float]], str]:
        x = np.asarray(features, dtype=float).reshape(1, -1)
        self._check_features(x)
        if self.objective == "fforma":
            import xgboost as xgb

            raw = self.booster.predict(xgb.DMatrix(x), output_margin=True)
            margins = np.asarray(raw, dtype=float).reshape(-1)
            return (
                {str(n): float(m) for n, m in zip(self.model_names, margins)},
                "margin",
            )
        errors = self.predict_errors(x.ravel(), self.model_names)
        return (errors, "error")


def errors_to_weights(
    predicted: Dict[str, Optional[float]], names: Sequence[str], eta: float = 1.0
) -> np.ndarray:
    n = len(names)
    vals = np.array(
        [
            predicted.get(str(nm)) if predicted.get(str(nm)) is not None else np.inf
            for nm in names
        ],
        dtype=float,
    )
    finite = vals[np.isfinite(vals)]
    if finite.size == 0:
        return np.ones(n, dtype=float) / max(1, n)
    scale = float(np.median(finite)) or 1.0
    z = -float(eta) * (vals / scale)
    z = np.where(np.isfinite(z), z, -np.inf)
    top = np.max(z[np.isfinite(z)], initial=0.0)
    e = np.exp(z - top)
    s = e.sum()
    return e / s if s > 0 else np.ones(n, dtype=float) / max(1, n)


def _fforma_objective(predt: np.ndarray, dtrain: Any, contribution: np.ndarray):
    from scipy.special import softmax as _softmax

    y = dtrain.get_label().astype(int)
    p = _softmax(predt, axis=1)
    weighted = (p * contribution[y]).sum(axis=1, keepdims=True)
    grad = p * (contribution[y] - weighted)
    hess = contribution[y] * p * (1 - p) - grad * p
    return (grad, hess)


def _fit_one_fforma(
    x: np.ndarray,
    err: np.ndarray,
    model_names: Sequence[str],
    random_state: int,
    metric: str,
    feature_names: Tuple[str, ...],
) -> PooledMetaModel:
    import xgboost as xgb

    contribution = err.copy()
    for i in range(contribution.shape[0]):
        row = contribution[i]
        bad = ~np.isfinite(row)
        if bad.all():
            row[:] = 1.0
        elif bad.any():
            row[bad] = 2.0 * float(np.max(row[~bad]))
    keep = np.ones(len(contribution), dtype=bool)
    dtrain = xgb.DMatrix(x[keep], label=np.arange(int(keep.sum())))
    booster = xgb.train(
        params={
            "num_class": len(model_names),
            "seed": int(random_state),
            "verbosity": 0,
            "nthread": -1,
        },
        dtrain=dtrain,
        num_boost_round=FFORMA_BOOST_ROUNDS,
        obj=lambda predt, dt: _fforma_objective(predt, dt, contribution[keep]),
        verbose_eval=False,
    )
    degenerate = False
    try:
        margins = np.asarray(
            booster.predict(xgb.DMatrix(x[keep]), output_margin=True), dtype=float
        ).reshape(int(keep.sum()), -1)
        degenerate = bool(np.allclose(margins, margins[:, :1], atol=1e-09))
    except Exception:
        pass
    return PooledMetaModel(
        feature_names=feature_names,
        model_names=[str(m) for m in model_names],
        booster=booster,
        objective="fforma",
        metric=metric,
        n_train_series=int(keep.sum()),
        degenerate=degenerate,
    )


def _fit_one(
    rows: Sequence[MetaRow],
    model_names: Sequence[str],
    exclude_dataset_index: int,
    n_estimators: int,
    max_depth: int,
    random_state: int,
    metric: str,
    objective: str = "per_model",
) -> PooledMetaModel:
    from xgboost import XGBRegressor

    train_rows = [r for r in rows if r.dataset_index != exclude_dataset_index]
    x = np.stack([r.features for r in train_rows])
    if objective == "fforma":
        err = np.array(
            [[r.errors.get(str(n), np.nan) for n in model_names] for r in train_rows],
            dtype=float,
        )
        return _fit_one_fforma(
            x,
            err,
            model_names,
            random_state,
            metric,
            feature_names=tuple(FEATURE_NAMES[: x.shape[1]]),
        )
    regressors: Dict[str, Any] = {}
    for name in model_names:
        y = np.array([r.errors.get(str(name), np.nan) for r in train_rows], dtype=float)
        mask = np.isfinite(y)
        if int(mask.sum()) < MIN_FINITE_TARGETS_PER_MODEL:
            regressors[str(name)] = None
            continue
        model = XGBRegressor(
            n_estimators=int(n_estimators),
            max_depth=int(max_depth),
            learning_rate=0.1,
            random_state=int(random_state),
            verbosity=0,
        )
        model.fit(x[mask], y[mask])
        regressors[str(name)] = model
    return PooledMetaModel(
        feature_names=tuple(FEATURE_NAMES[: x.shape[1]]),
        model_names=[str(m) for m in model_names],
        regressors=regressors,
        metric=metric,
        n_train_series=len(train_rows),
    )


def build_pooled_meta_models(
    rows: Sequence[MetaRow],
    model_names: Sequence[str],
    metric: str = "smape",
    min_series: int = MIN_SERIES_FOR_POOLED_META_MODEL,
    n_estimators: int = 40,
    max_depth: int = 2,
    random_state: int = 0,
    objective: str = "per_model",
) -> Dict[int, PooledMetaModel]:
    if len(rows) < int(min_series):
        return {}
    try:
        import xgboost  # noqa: F401
    except Exception:
        return {}
    if objective not in OBJECTIVES:
        raise ValueError(f"unknown objective: {objective!r} (valid: {OBJECTIVES})")
    fitted = {
        row.dataset_index: _fit_one(
            rows,
            model_names,
            row.dataset_index,
            n_estimators,
            max_depth,
            random_state,
            metric,
            objective=objective,
        )
        for row in rows
    }
    if (
        objective == "fforma"
        and fitted
        and all((m.degenerate for m in fitted.values()))
    ):
        return {
            row.dataset_index: _fit_one(
                rows,
                model_names,
                row.dataset_index,
                n_estimators,
                max_depth,
                random_state,
                metric,
                objective="per_model",
            )
            for row in rows
        }
    return fitted
