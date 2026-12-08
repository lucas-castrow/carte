from __future__ import annotations
import json
import traceback
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence
import numpy as np
from carte import final_choice as final_choice_mod
from carte import ingest as ingest_mod
from carte import meta_model as meta_model_mod
from carte import phases as phases_mod
from carte import pool as pool_mod
from carte import tools as T
from carte.config import ReactConfig
from carte.data_source import (
    DEFAULT_SOURCE_DIR,
    SeriesAlignmentError,
    SeriesSource,
    load_series_source,
)
from carte.llm import LLMClient, build_client
from carte.react_loop import ReactResult, run_react_loop
from carte.state import FULL_POOL, ReactState

DiagnosisHook = Callable[..., Dict[str, Any]]
ReportHook = Callable[[ReactState, "SeriesOutcome", Optional[LLMClient]], str]


def effective_weights(state: ReactState, spec: Dict[str, Any]) -> Dict[str, Any]:
    method = spec["combine"]
    horizon = state.horizon
    names = state.model_names

    def _empty() -> Dict[str, Dict[str, float]]:
        return {str(h): {n: 0.0 for n in names} for h in range(horizon)}

    if method == "best_single":
        chosen = str(spec["model"])
        w = _empty()
        for h in range(horizon):
            w[str(h)][chosen] = 1.0
        return {"weights": w, "nominal": False}
    idx = state.get_pool(spec["pool"])
    pool_names = [names[i] for i in idx]
    preds = state.test_preds[idx, :]
    w = _empty()
    if method == "mean":
        share = 1.0 / len(idx)
        for h in range(horizon):
            for n in pool_names:
                w[str(h)][n] = share
        return {"weights": w, "nominal": False}
    if method == "dba":
        share = 1.0 / len(idx)
        for h in range(horizon):
            for n in pool_names:
                w[str(h)][n] = share
        return {"weights": w, "nominal": True, "note": "DBA is not a weighted average"}
    if method == "median":
        for h in range(horizon):
            col = preds[:, h]
            finite = np.where(np.isfinite(col))[0]
            if finite.size == 0:
                continue
            order = finite[np.argsort(col[finite])]
            mid = order.size // 2
            picked = [order[mid]] if order.size % 2 else [order[mid - 1], order[mid]]
            for p in picked:
                w[str(h)][pool_names[int(p)]] = 1.0 / len(picked)
        return {"weights": w, "nominal": False}
    if method == "trimmed_mean":
        trim = float(spec.get("trim_pct", 0.2))
        m = len(idx)
        k = int(np.floor(m * trim))
        for h in range(horizon):
            col = preds[:, h]
            finite = np.where(np.isfinite(col))[0]
            if finite.size == 0:
                continue
            order = finite[np.argsort(col[finite])]
            kept = order if k <= 0 or 2 * k >= order.size else order[k : order.size - k]
            share = 1.0 / len(kept)
            for p in kept:
                w[str(h)][pool_names[int(p)]] = share
        return {"weights": w, "nominal": False}
    if method == "weighted":
        recipe = state.get_weights_recipe(spec["weights"])
        resolved = np.asarray(recipe.resolved, dtype=float)
        for h in range(horizon):
            col = resolved[:, h] if resolved.ndim == 2 else resolved
            for j, n in enumerate(pool_names):
                w[str(h)][n] = float(col[j])
        return {"weights": w, "nominal": False}
    return {"weights": w, "nominal": True, "note": f"unmapped method {method}"}


@dataclass
class SeriesOutcome:
    dataset: str
    dataset_index: int
    horizon: int
    success: bool = True
    error: str = ""
    forecast: List[float] = field(default_factory=list)
    test_values: List[float] = field(default_factory=list)
    start_test: Any = None
    final_test: Any = None
    state: Optional[ReactState] = None
    react: Optional[ReactResult] = None
    series_card: Dict[str, Any] = field(default_factory=dict)
    pool_card: Dict[str, Any] = field(default_factory=dict)
    phase2: Dict[str, Any] = field(default_factory=dict)
    predict_debug: Dict[str, Any] = field(default_factory=dict)
    sanity: Dict[str, Any] = field(default_factory=dict)
    external_baselines: Dict[str, Any] = field(default_factory=dict)
    diagnosis: Dict[str, Any] = field(default_factory=dict)
    final_choice: Dict[str, Any] = field(default_factory=dict)
    report_text: str = ""
    config: Optional[ReactConfig] = None
    warnings: List[str] = field(default_factory=list)

    def decision(self) -> Dict[str, Any]:
        if not self.react or not self.react.final_attempt:
            return {"error": self.error or "no decision"}
        attempt = self.react.final_attempt
        spec = attempt.spec
        state = self.state
        assert state is not None
        weights_block: Optional[Dict[str, Any]] = None
        if spec["combine"] == "weighted":
            recipe = state.get_weights_recipe(spec["weights"])
            weights_block = {
                "handle": spec["weights"],
                "computed_by": recipe.method,
                "effective_mode": recipe.meta.get("mode"),
                "fit_windows": recipe.meta.get("fit_windows"),
                "params": recipe.params,
            }
        return {
            "strategy": spec,
            "attempt_id": attempt.attempt_id,
            "origin": attempt.origin,
            "models": self.selected_models(),
            "reducibility": self.reducibility(),
            "weights": weights_block,
            "validation": {
                "score": _round(attempt.score),
                "aggregate": {k: _round(v) for k, v in attempt.aggregate.items()},
                "per_window_rmse": [_round(w["RMSE"]) for w in attempt.per_window],
                "backtest_mode": state.config.backtest_mode,
                "n_windows": state.n_windows,
            },
            "loop": self.react.summary(),
            "provenance": state.verify_provenance(),
            "selection_confidence": state.selection_confidence(),
            "diagnosis": self.diagnosis or None,
            "config": {
                "ablation": state.config.fingerprint(),
                "pool_mode": self.phase2.get("pool_composition_mode"),
                "score_preset": state.config.score_preset,
            },
        }

    def reducibility(self, tolerance: float = 0.01) -> Dict[str, Any]:
        blank = {
            "equivalent_to_pool_mean": None,
            "pool_mean_relative_diff": None,
            "weights_concentration": None,
        }
        if self.state is None or not self.react or (not self.react.final_attempt):
            return blank
        spec = self.react.final_attempt.spec
        if spec["combine"] == "best_single":
            return {**blank, "equivalent_to_pool_mean": False}
        concentration = None
        if spec["combine"] == "weighted":
            concentration = self.state.weights_summary(spec["weights"]).get(
                "concentration"
            )
        try:
            chosen = (
                np.asarray(self.forecast, dtype=float)
                if self.forecast
                else self.state.apply_to_test(spec)[0]
            )
            plain, _ = self.state.apply_to_test(
                {"combine": "mean", "pool": spec["pool"]}
            )
        except Exception:
            return {**blank, "weights_concentration": concentration}
        if chosen.shape != plain.shape:
            return {**blank, "weights_concentration": concentration}
        scale = float(np.nanmax(np.abs(plain))) or 1.0
        diff = float(np.nanmax(np.abs(chosen - plain))) / scale
        return {
            "equivalent_to_pool_mean": bool(diff <= tolerance),
            "pool_mean_relative_diff": round(diff, 6),
            "weights_concentration": concentration,
        }

    def selected_models(self) -> List[str]:
        if not self.react or not self.react.final_attempt or self.state is None:
            return []
        spec = self.react.final_attempt.spec
        if spec["combine"] == "best_single":
            return [str(spec["model"])]
        return self.state.pool_names(spec["pool"])

    def decision_report(self) -> str:
        if not self.success or not self.react or (not self.react.final_attempt):
            return f"failed: {self.error}"
        r = self.react
        a = r.final_attempt
        return f"strategy={a.spec['combine']} | pool={len(self.selected_models())} | score={_round(a.score)} | origin={a.origin} | iterations={r.iterations_used} | stop={r.stop_reason} | llm={r.llm_model} | ablation={(self.config.fingerprint() if self.config else '')}"

    def csv_fields(self) -> Dict[str, Any]:
        cfg = self.config or ReactConfig()
        react = self.react
        attempt = react.final_attempt if react else None
        stability = self.pool_card.get("ranking_stability", {})
        corr = self.pool_card.get("error_correlation", {})
        tools = react.tools if react else {}
        weights_map: Dict[str, Any] = {}
        resolved: Dict[str, Any] = {}
        if attempt and self.state is not None:
            weights_map = effective_weights(self.state, attempt.spec)
            if attempt.spec["combine"] == "weighted":
                resolved = self.state.resolved_weights_map(attempt.spec["weights"])
        baselines = {
            "seeded": pool_mod.baseline_scores(self.state) if self.state else {},
            "external": self.external_baselines,
        }
        return {
            "description": _dumps(self.decision()),
            "decision_report": self.decision_report(),
            "score_preset": (getattr(react, "final_score_preset", "") if react else "")
            or cfg.score_preset,
            "tool_missing": bool(tools.get("tool_missing", False)),
            "tools_called": _dumps(tools.get("tools_called", [])),
            **_provenance_columns(self.state),
            "final_candidate_names": _dumps(
                [
                    {
                        "id": a.attempt_id,
                        "strategy": _strategy_name(a),
                        "origin": a.origin,
                    }
                    for a in (self.state.ranked_attempts() if self.state else [])
                ]
            ),
            "final_candidate_count": len(self.state.attempts) if self.state else 0,
            "best_strategy_name": _strategy_name(attempt),
            "best_strategy_method": attempt.spec["combine"] if attempt else "",
            "best_strategy_params": _dumps(attempt.spec if attempt else {}),
            "predict_debug": _dumps(self.predict_debug),
            "selected_base_models": _dumps(self.selected_models()),
            "n_pool_models": len(self.selected_models()),
            **self.reducibility(),
            "weights_by_horizon": _dumps(weights_map.get("weights", {})),
            "series_profile_json": _dumps(self.series_card),
            "ranking_stability_score": stability.get("mean_kendall_tau"),
            "error_correlation_groups": _dumps(corr.get("redundant_groups", [])),
            "pool_composition_mode": self.phase2.get("pool_composition_mode", ""),
            "react_iterations_used": react.iterations_used if react else 0,
            "react_early_stopped": bool(react.early_stopped) if react else False,
            "react_trajectory_json": _dumps(react.trajectory if react else []),
            "baseline_results_json": _dumps(baselines),
            "weights_handle_resolved": _dumps(resolved),
            "agent_model_combinator": cfg.combinator.label(),
            "agent_model_diagnostico": cfg.diagnostician.label(),
            "agent_model_relato": cfg.reporter.label(),
            "accept_confidence": react.accept_confidence if react else None,
            **_selection_columns(self.state),
            "calibration_gate_triggered": bool(
                self.phase2.get("calibration_gate", {}).get("triggered", False)
            ),
            "ablation_config": cfg.fingerprint(),
            "justificativa_final": self.report_text
            or (react.justification if react else ""),
        }


def run_series(
    models: Sequence[str],
    dataset: str,
    dataset_index: int,
    config: Optional[ReactConfig] = None,
    source: Optional[SeriesSource] = None,
    source_file: Optional[str] = None,
    source_dir: str = DEFAULT_SOURCE_DIR,
    results_dir: str = ingest_mod.DEFAULT_RESULTS_DIR,
    frames: Optional[Dict[str, Any]] = None,
    client: Optional[LLMClient] = None,
    selector_client: Optional[LLMClient] = None,
    diagnosis_hook: DiagnosisHook = phases_mod.run_diagnosis,
    report_hook: ReportHook = phases_mod.run_report,
    read_external_baselines: bool = True,
    on_step: Optional[Callable[[Optional[int], Dict[str, Any]], None]] = None,
    pooled_meta_model: Optional[meta_model_mod.PooledMetaModel] = None,
    strategy_prior: Optional[Dict[str, float]] = None,
    drop_models: Sequence[str] = (),
) -> SeriesOutcome:
    config = config or ReactConfig()
    ingested = ingest_mod.load_series(
        models=models,
        dataset=dataset,
        dataset_index=dataset_index,
        source=source,
        config=config,
        results_dir=results_dir,
        source_file=source_file,
        source_dir=source_dir,
        frames=frames,
        drop_models=drop_models,
    )
    state = ingested.state
    state.pooled_meta_model = pooled_meta_model
    state.strategy_prior = strategy_prior
    outcome = SeriesOutcome(
        dataset=dataset,
        dataset_index=int(dataset_index),
        horizon=ingested.horizon,
        state=state,
        config=config,
        start_test=ingested.start_test,
        final_test=ingested.final_test,
        warnings=list(ingested.warnings),
        test_values=list(ingested.test_values),
    )
    outcome.series_card = T.series_profile(state)
    outcome.phase2 = pool_mod.run_phase2(state, config)
    outcome.pool_card = outcome.phase2["report"]
    diag_client = build_client(config.diagnostician)
    try:
        outcome.diagnosis = diagnosis_hook(
            state, outcome.series_card, diag_client, outcome.pool_card
        )
    except Exception as exc:
        outcome.warnings.append(f"diagnosis failed: {type(exc).__name__}: {exc}")
        outcome.diagnosis = {}
    if client is None:
        client = build_client(config.combinator)
    gate = outcome.phase2.get("calibration_gate", {})
    skip = "calibration_gate" if gate.get("triggered") else ""
    outcome.react = run_react_loop(
        state=state,
        client=client,
        series_card=outcome.series_card,
        pool_card=outcome.pool_card,
        config=config,
        skip_reason=skip,
        diagnosis=outcome.diagnosis,
        on_step=on_step,
    )
    if config.final_strategy == "agent_family":
        choice_client = selector_client
        if choice_client is None and config.final_selector.enabled:
            choice_client = build_client(config.final_selector)
        if choice_client is None:
            choice_client = client
        chosen, choice_debug = final_choice_mod.choose_final(
            state=state,
            series_card=outcome.series_card,
            diagnosis=outcome.diagnosis,
            client=choice_client,
            config=config,
            dataset=dataset,
            dataset_index=dataset_index,
        )
    elif config.final_strategy == "seasonal_guard":
        chosen, choice_debug = final_choice_mod.choose_seasonal_guard(
            state=state,
            series_card=outcome.series_card,
            config=config,
            dataset=dataset,
            dataset_index=dataset_index,
        )
    elif config.final_strategy == "seasonal_veto":
        choice_client = selector_client
        if choice_client is None and config.final_selector.enabled:
            choice_client = build_client(config.final_selector)
        if choice_client is None:
            choice_client = client
        chosen, choice_debug = final_choice_mod.choose_seasonal_veto(
            state=state,
            series_card=outcome.series_card,
            diagnosis=outcome.diagnosis,
            client=choice_client,
            config=config,
            dataset=dataset,
            dataset_index=dataset_index,
        )
    else:
        chosen, choice_debug = (None, {})
    if choice_debug:
        outcome.final_choice = choice_debug
        decision = str(choice_debug.get("decision") or "")
        previous = outcome.react.final_attempt
        if chosen is not None and getattr(previous, "attempt_id", None) != getattr(
            chosen, "attempt_id", None
        ):
            outcome.warnings.append(
                f"final_choice applied {chosen.attempt_id} instead of leader {getattr(previous, 'attempt_id', None)} (decision={decision}, fallback={choice_debug.get('fallback')})"
            )
            outcome.react.final_attempt = chosen
        elif decision == "fallback":
            outcome.warnings.append(
                f"final_choice fallback ({choice_debug.get('fallback')}): kept leader {choice_debug.get('leader_id')}"
            )
        justification = choice_debug.get("justification")
        if not justification:
            justification = (choice_debug.get("parsed") or {}).get("reason") or ""
            if justification:
                justification = f"final_choice: {justification}"
        if justification:
            outcome.react.justification = justification
    attempt = outcome.react.final_attempt
    if attempt is None:
        outcome.success = False
        outcome.error = "no strategy was selected"
        return outcome
    if config.final_strategy == "seed_gate":
        gated, note = _seed_gated_attempt(state, attempt, config.seed_gate_margin)
        if gated is not attempt:
            outcome.warnings.append(note)
            outcome.react.final_attempt = gated
            attempt = gated
        forecast, debug = state.apply_to_test(attempt.spec)
        debug["method"] = f"{debug.get('method')} (seed_gate)"
    elif config.final_strategy == "prior_blend":
        ranked = state.ranked_attempts(blended=True)
        if ranked and ranked[0] is not attempt:
            outcome.warnings.append(
                f"prior_blend chose {ranked[0].attempt_id} over the raw-score winner {attempt.attempt_id} (alpha={config.final_prior_alpha})"
            )
            attempt = ranked[0]
            outcome.react.final_attempt = attempt
        forecast, debug = state.apply_to_test(attempt.spec)
        debug["method"] = f"{debug.get('method')} (prior_blend)"
    elif config.final_strategy == "ensemble":
        forecast, debug = state.apply_ensemble(
            top_m=config.final_top_m, eta=config.final_eta
        )
    elif config.final_strategy == "mcs":
        forecast, debug = state.apply_mcs(
            alpha=config.mcs_alpha,
            max_members=config.mcs_max_members,
            score_margin=config.mcs_score_margin,
        )
    elif config.final_strategy in {"agent_family", "seasonal_guard", "seasonal_veto"}:
        forecast, debug = state.apply_to_test(attempt.spec)
        debug["method"] = f"{debug.get('method')} ({config.final_strategy})"
    else:
        forecast, debug = state.apply_to_test(attempt.spec)
    if forecast.size != state.horizon or not np.all(np.isfinite(forecast)):
        outcome.warnings.append(
            f"final forecast has {int(np.sum(~np.isfinite(forecast)))} non-finite points"
        )
    outcome.forecast = [float(v) for v in forecast]
    outcome.predict_debug = _slim_debug(debug)
    outcome.sanity = T.sanity_check(state, attempt.spec)
    if not outcome.sanity.get("ok"):
        outcome.warnings.extend(outcome.sanity.get("warnings", []))
    if read_external_baselines:
        outcome.external_baselines = ingest_mod.read_external_baselines(
            dataset, dataset_index, results_dir=results_dir
        )
    report_client = build_client(config.reporter)
    if report_client is not None:
        try:
            outcome.report_text = report_hook(state, outcome, report_client)
        except Exception as exc:
            outcome.warnings.append(f"report failed: {type(exc).__name__}: {exc}")
    return outcome


def run_dataset(
    models: Sequence[str],
    dataset: str,
    source_file: Optional[str] = None,
    config: Optional[ReactConfig] = None,
    source_dir: str = DEFAULT_SOURCE_DIR,
    results_dir: str = ingest_mod.DEFAULT_RESULTS_DIR,
    indices: Optional[Sequence[int]] = None,
    client: Optional[LLMClient] = None,
    **kwargs: Any,
) -> Iterator[SeriesOutcome]:
    config = config or ReactConfig()
    frames = ingest_mod.load_dataset_frames(models, dataset, results_dir)
    n_series = ingest_mod.count_series(dataset, models[0], results_dir)
    source: Optional[SeriesSource] = None
    if source_file:
        source = load_series_source(
            source_file, n_expected_series=n_series, source_dir=source_dir
        )
    todo = list(indices) if indices is not None else list(range(n_series))
    drop: List[str] = []
    if config.drop_misaligned_models and todo:
        try:
            bad = ingest_mod.find_misaligned_models(
                models,
                dataset,
                todo[0],
                results_dir=results_dir,
                frames=frames,
                n_windows=config.n_validation_windows,
            )
        except Exception:
            bad = {}
        drop = sorted(bad)
        if drop:
            print(
                f"WARNING: {len(drop)} model(s) do not share the pool's windows on {dataset} and are being DROPPED for every series: {drop}\n         reason (first): {bad[drop[0]]}\n         the remaining {len(models) - len(drop)} models are combined; set drop_misaligned_models=False to fail instead.",
                flush=True,
            )
    meta_models: Dict[int, meta_model_mod.PooledMetaModel] = {}
    prepass_warning = ""
    if config.pooled_meta_model:
        meta_models = _build_pooled_meta_models(
            models,
            dataset,
            todo,
            config=config,
            source=source,
            results_dir=results_dir,
            frames=frames,
            drop_models=drop,
        )
        if not meta_models:
            n_avail = n_series
            if len(todo) < int(config.pooled_meta_model_min_series) <= n_avail:
                prepass_warning = f"pooled meta-model NOT trained: this call covers {len(todo)} series (minimum {config.pooled_meta_model_min_series}), though the dataset has {n_avail}. Resuming in chunks smaller than the minimum silently disables it — run the whole dataset in one call, or lower pooled_meta_model_min_series, to keep the same architecture across every series."
            else:
                prepass_warning = f"pooled meta-model NOT trained: {len(todo)} series is below the minimum of {config.pooled_meta_model_min_series}, or xgboost is unavailable."
    priors: Dict[int, Dict[str, float]] = {}
    if config.dataset_card or config.final_strategy == "prior_blend":
        priors = _build_strategy_priors(
            models,
            dataset,
            todo,
            config=config,
            source=source,
            results_dir=results_dir,
            frames=frames,
            meta_models=meta_models,
            drop_models=drop,
        )
    for idx in todo:
        try:
            outcome = run_series(
                models=models,
                dataset=dataset,
                dataset_index=idx,
                config=config,
                source=source,
                results_dir=results_dir,
                frames=frames,
                client=client,
                pooled_meta_model=meta_models.get(idx),
                strategy_prior=priors.get(idx),
                drop_models=drop,
                **kwargs,
            )
            if prepass_warning:
                outcome.warnings.append(prepass_warning)
            yield outcome
        except SeriesAlignmentError:
            raise
        except Exception as exc:
            yield SeriesOutcome(
                dataset=dataset,
                dataset_index=int(idx),
                horizon=0,
                success=False,
                error=f"{type(exc).__name__}: {exc}",
                config=config,
                warnings=[traceback.format_exc(limit=3)],
            )


def _build_pooled_meta_models(
    models: Sequence[str],
    dataset: str,
    todo: Sequence[int],
    config: ReactConfig,
    source: Optional[SeriesSource],
    results_dir: str,
    frames: Dict[str, Any],
    drop_models: Sequence[str] = (),
) -> Dict[int, meta_model_mod.PooledMetaModel]:
    rows: List[meta_model_mod.MetaRow] = []
    for idx in todo:
        try:
            ingested = ingest_mod.load_series(
                models=models,
                dataset=dataset,
                dataset_index=idx,
                source=source,
                config=config,
                results_dir=results_dir,
                frames=frames,
                drop_models=drop_models,
            )
        except SeriesAlignmentError:
            raise
        except Exception:
            continue
        profile = T.series_profile(ingested.state)
        rows.append(
            meta_model_mod.build_meta_row(
                idx,
                profile,
                ingested.state.y_true,
                ingested.state.y_preds,
                ingested.state.model_names,
            )
        )
    return meta_model_mod.build_pooled_meta_models(
        rows,
        models,
        min_series=config.pooled_meta_model_min_series,
        objective=config.pooled_meta_model_objective,
    )


def _build_strategy_priors(
    models: Sequence[str],
    dataset: str,
    todo: Sequence[int],
    config: ReactConfig,
    source: Optional[SeriesSource],
    results_dir: str,
    frames: Dict[str, Any],
    meta_models: Dict[int, Any],
    drop_models: Sequence[str] = (),
) -> Dict[int, Dict[str, float]]:
    from carte.state import _spec_label

    per_series: Dict[int, Dict[str, float]] = {}
    for idx in todo:
        try:
            ingested = ingest_mod.load_series(
                models=models,
                dataset=dataset,
                dataset_index=idx,
                source=source,
                config=config,
                results_dir=results_dir,
                frames=frames,
                drop_models=drop_models,
            )
        except SeriesAlignmentError:
            raise
        except Exception:
            continue
        state = ingested.state
        state.pooled_meta_model = meta_models.get(idx)
        try:
            pool_mod.run_phase2(state, config)
        except Exception:
            continue
        per_series[int(idx)] = {
            _spec_label(a.spec): float(a.score)
            for a in state.attempts
            if np.isfinite(a.score)
        }
    if len(per_series) < 2:
        return {}
    out: Dict[int, Dict[str, float]] = {}
    for idx in per_series:
        others = [v for j, v in per_series.items() if j != idx]
        labels = {lbl for v in others for lbl in v}
        prior: Dict[str, float] = {}
        for lbl in labels:
            vals = [v[lbl] for v in others if lbl in v]
            if vals:
                prior[lbl] = float(np.mean(vals))
        out[idx] = prior
    return out


def _provenance_columns(state: Optional[ReactState]) -> Dict[str, Any]:
    if state is None:
        return {"n_tool_calls": 0, "n_evaluate_calls": 0, "provenance_ok": False}
    checks = state.verify_provenance()
    return {
        "n_tool_calls": checks["n_tool_calls"],
        "n_evaluate_calls": checks["n_evaluate_calls"],
        "provenance_ok": checks["provenance_ok"],
    }


def _selection_columns(state: Optional[ReactState]) -> Dict[str, Any]:
    if state is None:
        return {
            "selection_margin": None,
            "selection_bootstrap_pvalue": None,
            "selection_dm_pvalue": None,
            "selection_verdict": "no_comparison",
        }
    conf = state.selection_confidence()
    return {
        "selection_margin": conf.get("margin"),
        "selection_bootstrap_pvalue": conf.get("bootstrap_pvalue"),
        "selection_dm_pvalue": conf.get("dm_pvalue"),
        "selection_verdict": conf.get("verdict"),
    }


def _round(x: Any, nd: int = 6) -> Optional[float]:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return round(v, nd) if np.isfinite(v) else None


def _dumps(payload: Any) -> str:
    try:
        return json.dumps(payload, ensure_ascii=False, default=str)
    except Exception:
        return json.dumps({"error": "not serialisable"})


def _seed_gated_attempt(
    state: ReactState, best: Optional[Any], margin: float
) -> tuple[Optional[Any], str]:
    seeds = [
        a for a in state.attempts if a.origin == "baseline" and np.isfinite(a.score)
    ]
    if not seeds or best is None:
        return (best, "")
    best_seed = min(seeds, key=lambda a: a.score)
    if best.origin == "baseline" or not np.isfinite(best.score):
        return (best, "")
    threshold = float(best_seed.score) * (1.0 - float(margin))
    if best.score <= threshold:
        return (best, "")
    note = f"seed_gate kept {best_seed.attempt_id} ({_strategy_name(best_seed)}) over {best.attempt_id} ({_strategy_name(best)}): the agent best score={best.score:.4f} did not beat the best seed score={best_seed.score:.4f} by the required margin ({float(margin):.2%})."
    return (best_seed, note)


def _strategy_name(attempt: Any) -> str:
    if attempt is None:
        return ""
    spec = attempt.spec
    parts = [str(spec.get("combine"))]
    if spec.get("pool") and spec["pool"] != FULL_POOL:
        parts.append(spec["pool"])
    if spec.get("weights"):
        parts.append(spec["weights"])
    if spec.get("model"):
        parts.append(str(spec["model"]))
    return "_".join(parts)


def _slim_debug(debug: Dict[str, Any]) -> Dict[str, Any]:
    slim = {
        k: v for k, v in debug.items() if k not in ("weights_resolved", "member_debug")
    }
    return slim
