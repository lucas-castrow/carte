from __future__ import annotations
import inspect
import json
from typing import Any, Callable, Dict, List, Optional, Tuple
from carte import tools as T
from carte.state import ReactState

TOOLS: Dict[str, Callable[..., Dict[str, Any]]] = {
    "series_profile": T.series_profile,
    "stl_summary": T.stl_summary,
    "error_summary": T.error_summary,
    "ranking_stability": T.ranking_stability,
    "error_correlation": T.error_correlation,
    "dm_test": T.dm_test,
    "select_top_k": T.select_top_k,
    "select_stable": T.select_stable,
    "prune_redundant": T.prune_redundant,
    "select_forward": T.select_forward,
    "weights_inverse_error": T.weights_inverse_error,
    "weights_softmax_neg_error": T.weights_softmax_neg_error,
    "weights_error_trend": T.weights_error_trend,
    "weights_ols": T.weights_ols,
    "weights_feature_based": T.weights_feature_based,
    "weights_pooled_meta_model": T.weights_pooled_meta_model,
    "weights_meta_model": T.weights_meta_model,
    "weights_best_per_horizon": T.weights_best_per_horizon,
    "weights_topk_per_horizon": T.weights_topk_per_horizon,
    "weights_forward": T.weights_forward,
    "combine_mean": T.combine_mean,
    "combine_median": T.combine_median,
    "combine_trimmed_mean": T.combine_trimmed_mean,
    "combine_weighted": T.combine_weighted,
    "combine_dba": T.combine_dba,
    "combine_best_single": T.combine_best_single,
    "evaluate_strategy": T.evaluate_strategy,
    "sanity_check": T.sanity_check,
    "list_attempts": T.list_attempts,
}
REDUNDANT_COMBINE_TOOLS = (
    "combine_mean",
    "combine_median",
    "combine_weighted",
    "combine_best_single",
)
_SOFTMAX, _INVERSE = ("weights_softmax_neg_error", "weights_inverse_error")
CATALOG_V2_WITHHELD: tuple = (
    "series_profile",
    "stl_summary",
    "error_summary",
    "ranking_stability",
    "error_correlation",
    "dm_test",
    "weights_softmax_neg_error",
    "weights_feature_based",
    "weights_pooled_meta_model",
    "combine_mean",
    "combine_median",
    "combine_trimmed_mean",
    "combine_weighted",
    "combine_dba",
    "combine_best_single",
    "sanity_check",
    "list_attempts",
)
EXTRA_ACTIONS: tuple = (
    "weights_best_per_horizon",
    "weights_topk_per_horizon",
    "weights_forward",
)
TERMINAL_ACTION = "accept"
PERMISSIVE_TOOLS = {"evaluate_strategy"}
SPEC_ERROR_KINDS = {
    "unknown_tool",
    "unknown_argument",
    "missing_required_argument",
    "invalid_action_input",
}
WINDOW_GATED_TOOLS: Dict[str, str] = {"weights_ols": "min_windows_for_ols"}


def withheld_tools(
    config: Any, n_windows: int, state: Optional[Any] = None
) -> Dict[str, str]:
    out: Dict[str, str] = {}
    if getattr(config, "catalog_v2", False):
        for name in CATALOG_V2_WITHHELD:
            if name in TOOLS:
                out[name] = (
                    "catalog v2: already in the turn context, or replaced by a merged tool"
                )
        if not getattr(config, "extra_actions", False):
            for name in EXTRA_ACTIONS:
                out[name] = (
                    "experimental recipe: enable config.extra_actions to expose it"
                )
    if getattr(config, "drop_redundant_combine_actions", False):
        for name in REDUNDANT_COMBINE_TOOLS:
            out[name] = (
                "redundant: evaluate_strategy builds and scores the same strategy"
            )
    for name, field_name in WINDOW_GATED_TOOLS.items():
        minimum = int(getattr(config, field_name, 0) or 0)
        if int(n_windows) < minimum:
            out[name] = (
                f"needs at least {minimum} validation windows, this run has {int(n_windows)}"
            )
    if state is not None and getattr(state, "pooled_meta_model", None) is None:
        out["weights_pooled_meta_model"] = (
            "no pooled meta-model was trained for this run (too few series in the dataset, or xgboost unavailable)"
        )
    if getattr(config, "scoring_budget", False):
        if getattr(config, "direct_preparation", False):
            for name in TOOLS:
                if name == "evaluate_strategy":
                    continue
                if name.startswith("select_") or name.startswith("weights_"):
                    continue
                out[name] = (
                    "scoring_budget: only evaluate_strategy, select_* and weights_* are available in direct preparation mode"
                )
        else:
            for name in TOOLS:
                if name != "evaluate_strategy":
                    out[name] = (
                        "scoring_budget: one evaluate_strategy per turn; pass the model subset as 'models' and the combination in the same call"
                    )
    return out


def tool_names(withheld: Optional[Dict[str, str]] = None) -> List[str]:
    return [n for n in TOOLS if not withheld or n not in withheld]


def _catalog_order(reorder_weight_tools: bool = False) -> List[str]:
    names = list(TOOLS)
    if reorder_weight_tools:
        i, j = (names.index(_INVERSE), names.index(_SOFTMAX))
        names[i], names[j] = (names[j], names[i])
    return names


def describe_tools(
    withheld: Optional[Dict[str, str]] = None, reorder_weight_tools: bool = False
) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for name in _catalog_order(reorder_weight_tools):
        fn = TOOLS[name]
        if withheld and name in withheld:
            continue
        sig = inspect.signature(fn)
        params = []
        for pname, p in sig.parameters.items():
            if pname == "state":
                continue
            if p.default is inspect.Parameter.empty:
                params.append(pname)
            else:
                params.append(f"{pname}={p.default!r}")
        doc = (fn.__doc__ or "").strip().split("\n")[0]
        out.append({"name": name, "args": params, "description": doc})
    return out


def call_tool(
    state: ReactState,
    name: str,
    args: Any = None,
    withheld: Optional[Dict[str, str]] = None,
) -> Tuple[bool, Dict[str, Any]]:
    if isinstance(args, str):
        try:
            args = json.loads(args) if args.strip() else {}
        except json.JSONDecodeError as exc:
            obs = {
                "error": "invalid_action_input",
                "detail": f"not valid JSON: {exc}",
                "received": args[:200],
            }
            state.log_tool(
                str(name),
                {"raw": str(args)[:200]},
                ok=False,
                error=obs["detail"],
                kind=obs["error"],
            )
            return (False, obs)
    if args is None:
        args = {}
    if not isinstance(args, dict):
        obs = {"error": "invalid_action_input", "detail": "expected a JSON object"}
        state.log_tool(
            str(name),
            {"raw": str(args)[:200]},
            ok=False,
            error=obs["detail"],
            kind=obs["error"],
        )
        return (False, obs)
    fn = TOOLS.get(str(name))
    if fn is None or (withheld and str(name) in withheld):
        detail = (
            f"{name!r} is unavailable for this run: {withheld[str(name)]}"
            if withheld and str(name) in withheld
            else f"{name!r} is not in the catalog"
        )
        obs = {
            "error": "unknown_tool",
            "detail": detail,
            "available": tool_names(withheld),
        }
        state.log_tool(
            str(name), args, ok=False, error=obs["detail"], kind=obs["error"]
        )
        return (False, obs)
    sig = inspect.signature(fn)
    accepted = {p for p in sig.parameters if p != "state"}
    unknown = [k for k in args if k not in accepted]
    ignored: List[str] = []
    if unknown:
        if str(name) in PERMISSIVE_TOOLS:
            ignored = sorted(unknown)
            args = {k: v for k, v in args.items() if k in accepted}
        else:
            obs = {
                "error": "unknown_argument",
                "detail": f"{name} does not accept {unknown}",
                "accepted": sorted(accepted),
            }
            state.log_tool(
                str(name), args, ok=False, error=obs["detail"], kind=obs["error"]
            )
            return (False, obs)
    missing = [
        p
        for p, spec in sig.parameters.items()
        if p != "state" and spec.default is inspect.Parameter.empty and (p not in args)
    ]
    if missing:
        obs = {
            "error": "missing_required_argument",
            "detail": f"{name} requires {missing}",
            "accepted": sorted(accepted),
        }
        state.log_tool(
            str(name), args, ok=False, error=obs["detail"], kind=obs["error"]
        )
        return (False, obs)
    try:
        result = fn(state, **args)
    except (ValueError, KeyError) as exc:
        obs = {"error": "invalid_argument", "detail": str(exc)}
        state.log_tool(str(name), args, ok=False, error=str(exc), kind=obs["error"])
        return (False, obs)
    except Exception as exc:
        obs = {"error": "internal_failure", "detail": f"{type(exc).__name__}: {exc}"}
        state.log_tool(str(name), args, ok=False, error=str(exc), kind=obs["error"])
        return (False, obs)
    state.log_tool(str(name), args, ok=True)
    if ignored and isinstance(result, dict):
        result = {**result, "ignored_args": ignored}
    return (True, result)


def tools_called_summary(state: ReactState) -> Dict[str, Any]:
    return {
        "tools_called": [
            {"tool": c["tool"], "ok": c["ok"], "args": c["args"]}
            for c in state.tools_called
        ],
        "n_calls": len(state.tools_called),
        "n_failures": len(state.tool_errors),
        "tool_missing": any(
            (e.get("kind") in SPEC_ERROR_KINDS for e in state.tool_errors)
        ),
        "errors": state.tool_errors[:10],
    }
