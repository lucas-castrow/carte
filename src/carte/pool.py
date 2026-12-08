from __future__ import annotations
from typing import Any, Dict, List, Optional, Sequence
import numpy as np
from carte import tools as T
from carte.config import ReactConfig
from carte.state import FULL_POOL, Attempt, ReactState

SEED_BASELINES = ("mean", "median", "dba")
REDUCED_SEED_BASELINES = ("dba",)
SEED_STABLE_POOLS = (
    (5, "mean"),
    (5, "trimmed_mean"),
    (7, "mean"),
    (7, "trimmed_mean"),
    (9, "mean"),
    (9, "trimmed_mean"),
)


def build_pool(
    state: ReactState, config: Optional[ReactConfig] = None
) -> Dict[str, Any]:
    config = config or state.config
    mode = str(config.pool_mode)
    k = int(config.pool_k)
    if mode == "full":
        return {
            "pool": FULL_POOL,
            "mode": "full",
            "k": state.n_models,
            "models": list(state.model_names),
        }
    if mode == "top_k_error":
        r = T.select_top_k(state, k=k)
        return {"pool": r["pool"], "mode": mode, "k": r["k"], "models": r["models"]}
    if mode == "top_k_stable":
        r = T.select_stable(state, k=k)
        return {
            "pool": r["pool"],
            "mode": mode,
            "k": r["k"],
            "models": [m["model"] for m in r["models"]],
        }
    raise ValueError(
        f"unknown pool_mode: {mode!r} (valid: full, top_k_error, top_k_stable)"
    )


def seed_baselines(
    state: ReactState,
    pool: str = FULL_POOL,
    methods: Sequence[str] = SEED_BASELINES,
    stable_pools: Optional[Sequence[Any]] = None,
    seed_pooled_meta_model: bool = False,
) -> List[Attempt]:
    seeded: List[Attempt] = []
    for method in methods:
        spec: Dict[str, Any] = {"combine": str(method), "pool": pool}
        rationale = {
            "mean": "deterministic baseline: plain mean of the full pool",
            "median": "deterministic baseline: median, robust to outlying models",
            "dba": "deterministic baseline: DTW barycenter of the full pool",
        }.get(str(method), f"deterministic baseline: {method}")
        attempt, _ = state.evaluate(
            spec, rationale=rationale, origin="baseline", iteration=0
        )
        seeded.append(attempt)
    if stable_pools is None:
        stable_pools = SEED_STABLE_POOLS
    for k, method in stable_pools:
        k = int(k)
        if k >= state.n_models:
            continue
        handle = T.select_stable(state, k=k)["pool"]
        attempt, _ = state.evaluate(
            {"combine": str(method), "pool": handle},
            rationale=f"deterministic baseline: {method} over the {k} models with the most consistent ranking across windows",
            origin="baseline",
            iteration=0,
        )
        seeded.append(attempt)
    if seed_pooled_meta_model and getattr(state, "pooled_meta_model", None) is not None:
        try:
            handle = T.weights_pooled_meta_model(state, pool=pool)["weights"]
            attempt, _ = state.evaluate(
                {"combine": "weighted", "pool": pool, "weights": handle},
                rationale="deterministic baseline: weights from a gradient-boosted model trained across every other series in this run (leave-one-series-out)",
                origin="baseline",
                iteration=0,
            )
            seeded.append(attempt)
        except Exception:
            pass
    return seeded


def pool_report(
    state: ReactState, top_n: int = 8, corr_threshold: float = 0.9
) -> Dict[str, Any]:
    report: Dict[str, Any] = {
        "n_models": state.n_models,
        "n_windows": state.n_windows,
        "horizon": state.horizon,
        "error_table": T.error_summary(state, top_n=top_n),
        "ranking_stability": T.ranking_stability(state),
    }
    try:
        report["error_correlation"] = T.error_correlation(
            state, threshold=corr_threshold
        )
    except ValueError as exc:
        report["error_correlation"] = {"unavailable": str(exc)}
    per_window = []
    for w in range(state.n_windows):
        top = T.error_summary(state, window=w, top_n=1)["top"]
        per_window.append({"window": w, "best_model": top[0]["model"] if top else None})
    report["best_model_per_window"] = per_window
    return report


def calibration_gate(
    state: ReactState, config: Optional[ReactConfig] = None
) -> Dict[str, Any]:
    config = config or state.config
    stability = T.ranking_stability(state)
    tau = stability.get("mean_kendall_tau")
    triggered = bool(
        config.calibration_gate
        and tau is not None
        and (float(tau) >= float(config.calibration_gate_kendall))
    )
    return {
        "enabled": bool(config.calibration_gate),
        "triggered": triggered,
        "mean_kendall_tau": tau,
        "threshold": float(config.calibration_gate_kendall),
    }


def run_phase2(
    state: ReactState, config: Optional[ReactConfig] = None, top_n: int = 8
) -> Dict[str, Any]:
    config = config or state.config
    pool = build_pool(state, config)
    if getattr(config, "no_seed_attempts", False):
        seeded = []
        if config.seed_stable_pools:
            for k, _ in SEED_STABLE_POOLS:
                if int(k) < state.n_models:
                    T.select_stable(state, k=int(k))
        if (
            config.seed_pooled_meta_model
            and getattr(state, "pooled_meta_model", None) is not None
        ):
            try:
                T.weights_pooled_meta_model(state, pool=pool["pool"])
            except Exception:
                pass
    else:
        seeded = seed_baselines(
            state,
            pool=pool["pool"],
            methods=REDUCED_SEED_BASELINES
            if config.reduced_seeding
            else SEED_BASELINES,
            stable_pools=SEED_STABLE_POOLS if config.seed_stable_pools else (),
            seed_pooled_meta_model=config.seed_pooled_meta_model,
        )
    report = pool_report(state, top_n=top_n)
    gate = calibration_gate(state, config)
    ranked = state.ranked_attempts()
    best = ranked[0] if ranked else None
    return {
        "pool": pool,
        "pool_composition_mode": pool["mode"],
        "report": report,
        "baselines": [a.brief() for a in seeded],
        "best_baseline": best.attempt_id if best else None,
        "calibration_gate": gate,
        "attempts_seeded": len(seeded),
    }


def baseline_scores(state: ReactState) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for a in state.attempts:
        if a.origin != "baseline":
            continue
        out[str(a.spec.get("combine"))] = {
            "attempt_id": a.attempt_id,
            "score": round(float(a.score), 4) if np.isfinite(a.score) else None,
            "rmse": _r(a.aggregate.get("RMSE")),
            "smape": _r(a.aggregate.get("SMAPE")),
            "mape": _r(a.aggregate.get("MAPE")),
            "pocid": _r(a.aggregate.get("POCID"), 1),
        }
    return out


def _r(x: Any, nd: int = 4) -> Optional[float]:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return round(v, nd) if np.isfinite(v) else None
