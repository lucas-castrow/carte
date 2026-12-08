from __future__ import annotations
import json
from typing import Any, Dict, List, Optional, Sequence
from carte.llm import LLMClient, LLMError, extract_json, split_think
from carte.state import ReactState

REGIMES = ("trend_dominated", "seasonal_dominated", "noisy", "mixed")
PREDICTABILITY = ("high", "medium", "low")
HINTS = ("robust", "weighted", "selective", "full_pool")
DIAGNOSIS_SYSTEM = 'You are a TIME SERIES DIAGNOSTICIAN.\n\nYou receive a precomputed profile of one time series and a summary of how a pool of\nforecasting models performed on it. Every number was computed by deterministic code.\nYour job is to INTERPRET, not to compute: never invent or recompute a figure, and\nnever name a model that is not in the list you are given.\n\nAnswer with ONE JSON object and nothing else:\n{\n  "regime": one of ["trend_dominated", "seasonal_dominated", "noisy", "mixed"],\n  "predictability": one of ["high", "medium", "low"],\n  "combination_hint": one of ["robust", "weighted", "selective", "full_pool"],\n  "risks": [short strings, at most 3],\n  "narrative": "2-3 sentences explaining the series and what it implies for combining"\n}\n\nHow to choose combination_hint:\n  robust      - noisy or unstable ranking; median / trimmed mean resist it\n  weighted    - models differ clearly and consistently; error-based weights pay off\n  selective   - a few models dominate; a small pool is better than the full one\n  full_pool   - models are similar and none dominates; averaging everything is fine\n'
REPORT_SYSTEM = 'You are writing the DECISION RECORD for one forecast combination.\n\nYou receive the series profile, the pool summary, and the strategy that was selected\nby backtesting on validation windows. Write 3 to 5 sentences in English explaining\nWHY this strategy suits THIS series, in terms of the observable characteristics you\nwere given: trend strength, seasonal strength, ranking stability across windows,\nredundancy between models, error spread.\n\nRules:\n- Only cite numbers that appear in the material you were given.\n- Do not say "it had the lowest error" and stop there; explain what about the series\n  makes this kind of combination appropriate.\n- No preamble, no bullet points, no markdown. Plain prose only.\n'


def build_diagnosis_prompt(
    series_card: Dict[str, Any], pool_card: Dict[str, Any]
) -> str:
    from carte.prompts import _slim_pool_card, _slim_series_card

    return "\n".join(
        [
            "SERIES PROFILE:",
            json.dumps(_slim_series_card(series_card), ensure_ascii=False, default=str),
            "",
            "MODEL POOL:",
            json.dumps(_slim_pool_card(pool_card), ensure_ascii=False, default=str),
            "",
            "Answer with the JSON object only.",
        ]
    )


def deterministic_diagnosis(
    series_card: Dict[str, Any], pool_card: Dict[str, Any]
) -> Dict[str, Any]:
    trend = _num(series_card.get("trend_strength"))
    seasonal = _num(series_card.get("seasonal_strength"))
    entropy = _num((series_card.get("features") or {}).get("spectral_entropy"))
    stability = pool_card.get("ranking_stability", {}) or {}
    tau = _num(stability.get("mean_kendall_tau"))
    spread = _num((pool_card.get("error_table") or {}).get("relative_spread"))
    corr = pool_card.get("error_correlation", {}) or {}
    redundant = bool(corr.get("redundant_groups"))
    if trend is not None and seasonal is not None:
        if trend >= 0.6 and seasonal >= 0.6:
            regime = "mixed"
        elif seasonal >= 0.6:
            regime = "seasonal_dominated"
        elif trend >= 0.6:
            regime = "trend_dominated"
        else:
            regime = "noisy"
    else:
        regime = "mixed"
    if entropy is None:
        predictability = "medium"
    elif entropy >= 0.85:
        predictability = "low"
    elif entropy <= 0.5:
        predictability = "high"
    else:
        predictability = "medium"
    if tau is not None and tau < 0.3:
        hint = "robust"
    elif spread is not None and spread >= 0.5 and (tau is not None) and (tau >= 0.5):
        hint = "selective"
    elif spread is not None and spread >= 0.3:
        hint = "weighted"
    else:
        hint = "full_pool"
    risks: List[str] = []
    if tau is not None and tau < 0.3:
        risks.append("model ranking does not hold across windows")
    if redundant:
        risks.append("several models carry correlated error")
    if predictability == "low":
        risks.append("series is close to noise; fitted weights would overfit")
    if series_card.get("n_validation_windows", 0) <= 3:
        risks.append("only 3 validation windows: weight estimation is high variance")
    narrative = _narrate_series(
        series_card=series_card,
        trend=trend,
        seasonal=seasonal,
        entropy=entropy,
        predictability=predictability,
        hint=hint,
        tau=tau,
        stability_verdict=stability.get("verdict", "unknown"),
    )
    return {
        "regime": regime,
        "predictability": predictability,
        "combination_hint": hint,
        "risks": risks[:3],
        "narrative": narrative,
        "source": "deterministic",
    }


def _narrate_series(
    series_card: Dict[str, Any],
    trend: Optional[float],
    seasonal: Optional[float],
    entropy: Optional[float],
    predictability: str,
    hint: str,
    tau: Optional[float],
    stability_verdict: str,
) -> str:
    trend_dir = series_card.get("trend_direction")
    rel_change = series_card.get("trend_relative_change")
    seasonal_period = series_card.get("seasonal_period")
    stationarity_verdict = (series_card.get("stationarity") or {}).get("verdict")
    outliers = series_card.get("outliers") or {}
    n_outliers = outliers.get("n_outliers")
    outlier_pct = outliers.get("pct")
    crosses_zero = bool((series_card.get("features") or {}).get("crosses_zero"))
    sentences: List[str] = []
    if trend is not None:
        strength = "strong" if trend >= 0.6 else "moderate" if trend >= 0.3 else "weak"
        if strength == "weak":
            sentences.append("The series shows no clear long-run trend.")
        elif trend_dir == "growing":
            change = (
                f" (a net rise of ~{rel_change:.0%} of its level)"
                if rel_change is not None
                else ""
            )
            sentences.append(
                f"The series is dominated by a {strength} upward trend{change}."
            )
        elif trend_dir == "declining":
            change = (
                f" (a net fall of ~{-rel_change:.0%} of its level)"
                if rel_change is not None
                else ""
            )
            sentences.append(
                f"The series is dominated by a {strength} downward trend{change}."
            )
        else:
            sentences.append(f"The series carries a {strength} long-run trend.")
    if seasonal is not None:
        if seasonal >= 0.6:
            per = f" (period {seasonal_period})" if seasonal_period else ""
            sentences.append(
                f"Seasonality is strong{per}: a repeating cycle explains much of the movement."
            )
        elif seasonal >= 0.3:
            sentences.append("A moderate seasonal pattern is present.")
        else:
            sentences.append("There is little seasonal structure.")
    if entropy is not None:
        if predictability == "low":
            sentences.append(
                "The spectrum is close to white noise, so most of the variation is irregular and hard to predict."
            )
        elif predictability == "high":
            sentences.append(
                "The series is quite predictable: its energy concentrates in a few structured frequencies."
            )
        else:
            sentences.append(
                "Predictability is middling — structured signal and irregular noise are balanced."
            )
    if stationarity_verdict in ("stationary", "non_stationary", "ambiguous"):
        word = stationarity_verdict.replace("non_stationary", "non-stationary")
        sentences.append(f"The series reads as {word} by the ADF/KPSS tests.")
    if n_outliers:
        pct = (
            f", ~{outlier_pct:.0f}% of the sample"
            if isinstance(outlier_pct, (int, float))
            else ""
        )
        sentences.append(f"A few outliers stand out ({n_outliers} points{pct}).")
    if crosses_zero:
        sentences.append(
            "The series crosses zero, so percentage errors are unstable and mean-based combinations are safer than ratio-based ones."
        )
    sentences.append(
        f"Across validation windows the model ranking is {stability_verdict}"
        + (f" (Kendall tau {tau})" if tau is not None else "")
        + f", which favours a {hint.replace('_', ' ')} combination."
    )
    return " ".join(sentences)


def run_diagnosis(
    state: ReactState,
    series_card: Dict[str, Any],
    client: Optional[LLMClient],
    pool_card: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    pool_card = pool_card or {}
    fallback = deterministic_diagnosis(series_card, pool_card)
    if client is None:
        return fallback
    try:
        raw = client.complete(
            DIAGNOSIS_SYSTEM, build_diagnosis_prompt(series_card, pool_card)
        )
    except LLMError as exc:
        fallback["fallback_reason"] = f"llm_error: {exc}"
        return fallback
    _, body = split_think(raw)
    parsed = extract_json(body)
    if not isinstance(parsed, dict):
        fallback["fallback_reason"] = "unparseable response"
        return fallback
    clean = _validate_diagnosis(parsed, state.model_names, fallback)
    clean["source"] = "llm"
    clean["model"] = getattr(client, "name", "unknown")
    return clean


def _validate_diagnosis(
    parsed: Dict[str, Any], model_names: Sequence[str], fallback: Dict[str, Any]
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    rejected: List[str] = []
    for key, vocabulary in (
        ("regime", REGIMES),
        ("predictability", PREDICTABILITY),
        ("combination_hint", HINTS),
    ):
        value = str(parsed.get(key, "")).strip().lower().replace(" ", "_")
        if value in vocabulary:
            out[key] = value
        else:
            out[key] = fallback[key]
            if value:
                rejected.append(f"{key}={value!r}")
    risks = parsed.get("risks", [])
    if isinstance(risks, str):
        risks = [risks]
    out["risks"] = (
        [str(r)[:160] for r in risks if str(r).strip()][:3]
        if isinstance(risks, list)
        else []
    )
    narrative = str(parsed.get("narrative", "")).strip()
    known = set(model_names)
    invented = [
        token for token in _candidate_model_tokens(narrative) if token not in known
    ]
    if invented:
        rejected.append(f"unknown models mentioned: {invented[:5]}")
    out["narrative"] = narrative[:800] or fallback["narrative"]
    if rejected:
        out["validation_notes"] = rejected
    return out


def _candidate_model_tokens(text: str) -> List[str]:
    tokens = []
    for raw in text.replace(",", " ").replace(".", " ").split():
        token = raw.strip("()[]'\"`:;")
        if not token or len(token) < 3:
            continue
        if token.isupper() or ("_" in token and token.lower() != token.upper()):
            tokens.append(token)
    return tokens


def build_report_prompt(outcome: Any) -> str:
    from carte.prompts import _slim_pool_card, _slim_series_card

    decision = outcome.decision()
    attempt = outcome.react.final_attempt if outcome.react else None
    ranked = outcome.state.ranked_attempts()[:4] if outcome.state else []
    return "\n".join(
        [
            "SERIES PROFILE:",
            json.dumps(
                _slim_series_card(outcome.series_card), ensure_ascii=False, default=str
            ),
            "",
            "MODEL POOL:",
            json.dumps(
                _slim_pool_card(outcome.pool_card), ensure_ascii=False, default=str
            ),
            "",
            "SELECTED STRATEGY:",
            json.dumps(
                {
                    "strategy": decision.get("strategy"),
                    "models": decision.get("models"),
                    "weights": decision.get("weights"),
                    "validation": decision.get("validation"),
                    "chosen_by": "the agent"
                    if attempt and attempt.origin == "agent"
                    else "a seeded baseline",
                },
                ensure_ascii=False,
                default=str,
            ),
            "",
            "ALTERNATIVES THAT SCORED WORSE:",
            json.dumps(
                [a.brief(include_rationale=False) for a in ranked[1:]],
                ensure_ascii=False,
            ),
            "",
            "Write the explanation now, plain prose, 3 to 5 sentences.",
        ]
    )


def run_report(state: ReactState, outcome: Any, client: Optional[LLMClient]) -> str:
    if client is None:
        return ""
    try:
        raw = client.complete(REPORT_SYSTEM, build_report_prompt(outcome))
    except LLMError:
        return ""
    _, body = split_think(raw)
    text = " ".join(str(body).split())
    if text.startswith("{") or text.startswith("["):
        parsed = extract_json(text)
        if isinstance(parsed, dict):
            for key in ("narrative", "text", "explanation", "justification"):
                if isinstance(parsed.get(key), str) and parsed[key].strip():
                    text = parsed[key].strip()
                    break
    return text[:2000]


def _num(x: Any) -> Optional[float]:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if v == v else None
