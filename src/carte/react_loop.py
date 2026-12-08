from __future__ import annotations
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Dict, List, Optional, Sequence
import numpy as np
from carte import prompts as P
from carte.config import FINAL_SCORE_PRESETS, SCORE_PRESETS, ReactConfig
from carte.llm import (
    AgentStep,
    LLMClient,
    LLMError,
    extract_json,
    parse_agent_step,
    split_think,
)
from carte.registry import (
    TERMINAL_ACTION,
    call_tool,
    tools_called_summary,
    withheld_tools,
)
from carte.state import Attempt, ReactState

EMPTY_RESPONSE_RETRIES = 8
LLM_ERROR_RETRIES = 4


@dataclass
class ReactResult:
    final_attempt: Optional[Attempt]
    trajectory: List[Dict[str, Any]] = field(default_factory=list)
    iterations_used: int = 0
    early_stopped: bool = False
    stop_reason: str = ""
    agent_accepted_id: Optional[str] = None
    accept_confidence: Optional[float] = None
    justification: str = ""
    overridden: bool = False
    llm_model: str = "none"
    elapsed_s: float = 0.0
    tools: Dict[str, Any] = field(default_factory=dict)
    errors: List[str] = field(default_factory=list)
    empty_responses: int = 0
    llm_error_retries: int = 0
    retry_events: List[Dict[str, Any]] = field(default_factory=list)
    withheld_tools: Dict[str, str] = field(default_factory=dict)
    score_weights: Dict[str, float] = field(default_factory=dict)
    score_weights_name: str = ""
    score_weights_held_out: Optional[float] = None
    score_weights_skipped: str = ""
    final_score_preset: str = ""
    preset_board: Dict[str, Any] = field(default_factory=dict)
    final_preset_raw: str = ""
    step_details: List[Dict[str, Any]] = field(default_factory=list)
    llm_failed_turn_s: float = 0.0
    parse_failures: List[Dict[str, Any]] = field(default_factory=list)
    started_at: str = ""
    finished_at: str = ""
    derived: Dict[str, Any] = field(default_factory=dict)

    def summary(self) -> Dict[str, Any]:
        return {
            "final_attempt": self.final_attempt.attempt_id
            if self.final_attempt
            else None,
            "strategy": self.final_attempt.spec if self.final_attempt else None,
            "iterations_used": self.iterations_used,
            "early_stopped": self.early_stopped,
            "stop_reason": self.stop_reason,
            "agent_accepted_id": self.agent_accepted_id,
            "accept_confidence": self.accept_confidence,
            "overridden": self.overridden,
            "llm_model": self.llm_model,
            "n_trajectory_steps": len(self.trajectory),
            "empty_responses": self.empty_responses,
            "llm_error_retries": self.llm_error_retries,
            "retry_events": list(self.retry_events),
            "withheld_tools": dict(self.withheld_tools),
            "score_weights": dict(self.score_weights),
            "score_weights_name": self.score_weights_name,
            "score_weights_held_out": self.score_weights_held_out,
            "score_weights_skipped": self.score_weights_skipped,
            "final_score_preset": self.final_score_preset,
            "preset_board": dict(self.preset_board),
            "started_at": self.started_at,
            "finished_at": self.finished_at,
            "derived": dict(self.derived),
            "elapsed_s": round(self.elapsed_s, 2),
            "llm_call_s_total": round(
                sum((e.get("llm_call_s", 0.0) for e in self.trajectory))
                + self.llm_failed_turn_s,
                4,
            ),
            "tool_exec_s_total": round(
                sum((e.get("tool_exec_s", 0.0) for e in self.trajectory)), 4
            ),
        }


def run_react_loop(
    state: ReactState,
    client: Optional[LLMClient],
    series_card: Dict[str, Any],
    pool_card: Dict[str, Any],
    config: Optional[ReactConfig] = None,
    skip_reason: str = "",
    diagnosis: Optional[Dict[str, Any]] = None,
    on_step: Optional[Callable[[Optional[int], Dict[str, Any]], None]] = None,
) -> ReactResult:
    config = config or state.config
    started = time.perf_counter()
    result = ReactResult(final_attempt=state.best_attempt())
    result.started_at = _utcnow()
    result.llm_model = getattr(client, "name", "none") if client else "none"
    if not state.attempts and (not getattr(config, "no_seed_attempts", False)):
        raise RuntimeError(
            "the attempt history is empty: run pool.seed_baselines() before the loop, otherwise there is no floor to guarantee the result against"
        )
    multi_preset = bool(getattr(config, "multi_preset_final", False))
    if multi_preset:
        config.score_window_mode = "weighted"
        state.apply_score_weights(SCORE_PRESETS["smape_pocid_50_50"])
    else:
        _apply_auto_score_weights(state, config, result)
    result.final_attempt = state.best_attempt()
    if client is None or skip_reason:
        result.stop_reason = skip_reason or "no_llm_client"
        if multi_preset:
            result.final_score_preset = "smape_pocid_50_50"
            result.score_weights = dict(SCORE_PRESETS[result.final_score_preset])
            result.score_weights_name = result.final_score_preset
            result.preset_board = state.preset_board(FINAL_SCORE_PRESETS)
        result.justification = _fallback_justification(state, series_card, pool_card)
        result.elapsed_s = time.perf_counter() - started
        _finalize_trace(state, result, started)
        result.tools = tools_called_summary(state)
        return result
    withheld = withheld_tools(config, state.n_windows, state=state)
    result.withheld_tools = dict(withheld)
    scoring_budget = bool(getattr(config, "scoring_budget", False))
    no_accept = bool(
        getattr(config, "no_early_stop", False) or scoring_budget or multi_preset
    )
    if getattr(config, "prompt_v2", False):
        system = P.build_system_prompt_v2(
            include_history_rules=config.show_attempt_history,
            withheld_tools=withheld,
            prompt_format=config.prompt_format,
            reorder_weight_tools=config.reorder_weight_tools,
            no_early_stop=no_accept,
            direct_models=scoring_budget,
            score_window_mode=getattr(config, "score_window_mode", "mean"),
            multi_preset_final=multi_preset,
            no_seed_attempts=getattr(config, "no_seed_attempts", False),
            allow_agent_score_preset=getattr(config, "allow_agent_score_preset", True),
            score_preset=str(getattr(config, "score_preset", "balanced")),
            allow_best_single=getattr(config, "allow_best_single", True),
        )
    else:
        system = P.build_system_prompt(
            include_history_rules=config.show_attempt_history,
            withheld_tools=withheld,
            prompt_format=config.prompt_format,
            reorder_weight_tools=config.reorder_weight_tools,
            no_early_stop=no_accept,
            direct_models=scoring_budget,
            score_window_mode=getattr(config, "score_window_mode", "mean"),
            multi_preset_final=multi_preset,
            no_seed_attempts=getattr(config, "no_seed_attempts", False),
            allow_agent_score_preset=getattr(config, "allow_agent_score_preset", True),
            score_preset=str(getattr(config, "score_preset", "balanced")),
            allow_best_single=getattr(config, "allow_best_single", True),
        )
    scratchpad: List[Dict[str, Any]] = []
    last_observation: Optional[Dict[str, Any]] = None
    best_score = _score(state.best_attempt())
    stale = 0
    max_iterations = max(1, int(config.max_iterations))
    seeded_attempts = len(state.attempts)
    target_scores = max_iterations
    last_duplicate = False
    total_turns = max_iterations
    if scoring_budget:
        total_turns = max(
            1, int(getattr(config, "max_total_turns", 0) or 2 * max_iterations)
        )
    for iteration in range(1, total_turns + 1):
        result.iterations_used = iteration
        user = P.build_turn_prompt(
            state=state,
            series_card=series_card,
            pool_card=pool_card,
            scratchpad=scratchpad,
            iteration=iteration,
            max_iterations=total_turns,
            last_observation=last_observation,
            show_history=config.show_attempt_history,
            show_rationales=config.show_attempt_rationales,
            diagnosis=diagnosis,
            prompt_format=config.prompt_format,
            leader=_leader_diagnostics(state, no_accept=no_accept)
            if getattr(config, "prompt_v2", False)
            else None,
            untried=P.untried_candidates(state, pool_card),
            tool_chain=P.per_horizon_tool_chain(state, series_card, withheld),
            repeat_notice=last_duplicate,
            no_accept=no_accept,
            score_presets=FINAL_SCORE_PRESETS if multi_preset else None,
            score_window_mode=str(getattr(config, "score_window_mode", "weighted")),
            score_target=target_scores if scoring_budget else 0,
            scores_used=max(0, len(state.attempts) - seeded_attempts)
            if scoring_budget
            else None,
        )
        turn_started_at = _utcnow()
        raw = ""
        step = None
        llm_error: Optional[LLMError] = None
        empty_left = EMPTY_RESPONSE_RETRIES
        error_left = LLM_ERROR_RETRIES
        if hasattr(client, "seed_offset"):
            client.seed_offset = 0
        llm_call_s = 0.0
        llm_calls = 0
        llm_meta: Dict[str, Any] = {}
        empty_metas: List[Dict[str, Any]] = []
        while True:
            t_call = time.perf_counter()
            llm_calls += 1
            try:
                raw = client.complete(system, user)
                llm_call_s += time.perf_counter() - t_call
                llm_meta = dict(getattr(client, "last_meta", None) or {})
                llm_error = None
            except LLMError as exc:
                llm_call_s += time.perf_counter() - t_call
                llm_error = exc
                if error_left <= 0:
                    result.errors.append(str(exc))
                    result.stop_reason = "llm_error"
                    step = None
                    break
                error_left -= 1
                result.llm_error_retries += 1
                failed = _sampling_snapshot(client)
                if hasattr(client, "seed_offset"):
                    client.seed_offset = (
                        LLM_ERROR_RETRIES
                        - error_left
                        + (EMPTY_RESPONSE_RETRIES - empty_left)
                    )
                retry = _sampling_snapshot(client)
                result.retry_events.append(
                    {
                        "iteration": iteration,
                        "kind": "llm_error",
                        "retry": int(LLM_ERROR_RETRIES - error_left),
                        "error": str(exc),
                        "failed": failed,
                        "next": retry,
                    }
                )
                result.errors.append(
                    f"iteration {iteration}: transient LLM error, retrying ({LLM_ERROR_RETRIES - error_left}/{LLM_ERROR_RETRIES}): {exc}"
                )
                continue
            step = parse_agent_step(raw)
            if step.ok or step.parse_error != "empty response":
                break
            if empty_left <= 0:
                break
            empty_left -= 1
            result.empty_responses += 1
            failed = _sampling_snapshot(client)
            if hasattr(client, "seed_offset"):
                client.seed_offset = (
                    LLM_ERROR_RETRIES
                    - error_left
                    + (EMPTY_RESPONSE_RETRIES - empty_left)
                )
            retry = _sampling_snapshot(client)
            result.retry_events.append(
                {
                    "iteration": iteration,
                    "kind": "empty_response",
                    "retry": int(EMPTY_RESPONSE_RETRIES - empty_left),
                    "failed": failed,
                    "failed_meta": dict(llm_meta),
                    "next": retry,
                }
            )
            empty_metas.append(dict(llm_meta))
            why = ", ".join(
                (
                    f"{k}={llm_meta[k]}"
                    for k in ("done_reason", "eval_count", "thinking_chars", "num_ctx")
                    if k in llm_meta
                )
            )
            result.errors.append(
                f"iteration {iteration}: empty response, retrying ({EMPTY_RESPONSE_RETRIES - empty_left}/{EMPTY_RESPONSE_RETRIES})"
                + (f" [{why}]" if why else "")
            )
        if llm_error is not None:
            result.llm_failed_turn_s += llm_call_s
            result.step_details.append(
                {
                    "iteration": iteration,
                    "action": "",
                    "llm_error": str(llm_error),
                    "llm_call_s": round(llm_call_s, 4),
                    "turn_finished_at": _utcnow(),
                }
            )
            break
        if step is None:
            break
        entry: Dict[str, Any] = {
            "iteration": iteration,
            "thought": _clip(step.thought, 600),
            "action": step.action or "",
            "action_args": step.action_input,
            "observation_summary": "",
            "llm_call_s": round(llm_call_s, 4),
            "tool_exec_s": 0.0,
        }
        think_text = split_think(raw)[0]
        detail: Dict[str, Any] = {
            "iteration": iteration,
            "turn_started_at": turn_started_at,
            "action": step.action or "",
            "llm_call_s": round(llm_call_s, 4),
            "llm_calls_in_turn": llm_calls,
            "thought_full": step.thought,
            "raw_response": raw,
            "has_think_block": bool(think_text),
            "think_chars": len(think_text),
        }
        detail.update({f"ollama_{k}": v for k, v in llm_meta.items()})
        if empty_metas:
            detail["empty_retries_meta"] = empty_metas
        result.step_details.append(detail)
        if not step.ok:
            entry["action"] = step.action or "unparsed"
            entry["observation_summary"] = f"ERROR parse: {step.parse_error}"
            observation = {
                "error": "unparsed_response",
                "detail": step.parse_error,
                "reminder": "answer with three lines: Thought:, Action:, Action Input: {json}",
            }
            state.log_tool(
                step.action or "unparsed",
                {},
                ok=False,
                error=step.parse_error,
                kind="invalid_action_input",
            )
            result.errors.append(f"iteration {iteration}: {step.parse_error}")
            result.parse_failures.append(
                {
                    "iteration": iteration,
                    "reason": step.parse_error,
                    "raw": str(step.raw)[:4000],
                }
            )
            detail.update(
                {
                    "ok": False,
                    "parse_error": step.parse_error,
                    "observation": observation,
                    "turn_finished_at": _utcnow(),
                }
            )
            result.trajectory.append(entry)
            scratchpad.append(entry)
            last_observation = observation
            _emit(on_step, state, entry)
            continue
        if step.action.strip().lower() == TERMINAL_ACTION and no_accept:
            reason = (
                "no_early_stop"
                if getattr(config, "no_early_stop", False)
                else "scoring_budget"
            )
            result.errors.append(
                f"iteration {iteration}: accept disabled by {reason}; use the remaining turns and let the final history decide"
            )
            entry["observation_summary"] = f"ERROR accept: disabled by {reason}"
            last_observation = {"error": "accept_disabled", "detail": reason}
            state.log_tool(
                TERMINAL_ACTION,
                step.action_input,
                ok=False,
                error=f"disabled by {reason}",
                kind="terminal_disabled",
            )
            detail.update(
                {
                    "ok": False,
                    "accept_error": f"disabled by {reason}",
                    "observation": last_observation,
                    "turn_finished_at": _utcnow(),
                }
            )
            result.trajectory.append(entry)
            scratchpad.append(entry)
            _emit(on_step, state, entry)
            continue
        if step.action.strip().lower() == TERMINAL_ACTION:
            accepted, confidence, justification, problem = _read_accept(state, step)
            if problem:
                entry["observation_summary"] = f"ERROR accept: {problem}"
                last_observation = {"error": "invalid_accept", "detail": problem}
                state.log_tool(
                    TERMINAL_ACTION,
                    step.action_input,
                    ok=False,
                    error=problem,
                    kind="invalid_argument",
                )
                detail.update(
                    {
                        "ok": False,
                        "accept_error": problem,
                        "observation": last_observation,
                        "turn_finished_at": _utcnow(),
                    }
                )
                result.trajectory.append(entry)
                scratchpad.append(entry)
                _emit(on_step, state, entry)
                continue
            result.agent_accepted_id = accepted.attempt_id
            result.accept_confidence = confidence
            result.justification = justification
            entry["observation_summary"] = (
                f"accepted {accepted.attempt_id} (confidence={confidence})"
            )
            detail.update(
                {
                    "ok": True,
                    "accepted_attempt_id": accepted.attempt_id,
                    "confidence": confidence,
                    "justification": justification,
                    "observation": {
                        "accepted": accepted.attempt_id,
                        "confidence": confidence,
                    },
                    "best_before": _attempt_ref(state.best_attempt()),
                    "turn_finished_at": _utcnow(),
                }
            )
            result.trajectory.append(entry)
            _emit(on_step, state, entry)
            result.stop_reason = "agent_accepted"
            break
        args = dict(step.action_input)
        if step.action == "evaluate_strategy":
            args.setdefault("rationale", step.thought or "")
            args["iteration"] = iteration
        best_before = state.best_attempt()
        t_tool = time.perf_counter()
        ok, observation = call_tool(state, step.action, args, withheld=withheld)
        tool_exec_s = round(time.perf_counter() - t_tool, 4)
        best_after = state.best_attempt()
        entry["tool_exec_s"] = tool_exec_s
        entry["observation_summary"] = P.summarize_observation(
            step.action, ok, observation
        )
        detail.update(
            {
                "ok": bool(ok),
                "observation": observation,
                "tool_exec_s": tool_exec_s,
                "attempt_id": observation.get("id")
                if ok and step.action == "evaluate_strategy"
                else None,
                "attempt_rank": observation.get("rank")
                if ok and step.action == "evaluate_strategy"
                else None,
                "best_before": _attempt_ref(best_before),
                "best_after": _attempt_ref(best_after),
                "turn_finished_at": _utcnow(),
            }
        )
        result.trajectory.append(entry)
        scratchpad.append(entry)
        last_observation = observation
        _emit(on_step, state, entry)
        if not ok:
            result.errors.append(
                f"iteration {iteration}: {observation.get('detail', '')}"
            )
            continue
        if step.action == "evaluate_strategy":
            last_duplicate = bool(observation.get("already_tested"))
        if step.action == "evaluate_strategy":
            current = _score(state.best_attempt())
            improved = _improved(current, best_score, config.min_improvement)
            if improved:
                best_score = current
                stale = 0
            else:
                stale += 1
            if not no_accept and stale >= max(1, int(config.early_stop_patience)):
                result.early_stopped = True
                result.stop_reason = f"no improvement in {stale} consecutive proposals"
                break
            if scoring_budget:
                scores_used = max(0, len(state.attempts) - seeded_attempts)
                if scores_used >= target_scores:
                    result.stop_reason = "scoring_budget_exhausted"
                    break
    else:
        result.stop_reason = "iteration_budget_exhausted"
    if multi_preset and client is not None and (not skip_reason):
        _choose_final_preset(state, client, system, result)
    best = state.best_attempt()
    result.final_attempt = best
    if multi_preset:
        result.preset_board = state.preset_board(FINAL_SCORE_PRESETS)
    if (
        result.agent_accepted_id
        and best
        and (result.agent_accepted_id != best.attempt_id)
    ):
        result.overridden = True
        result.errors.append(
            f"agent accepted {result.agent_accepted_id} but {best.attempt_id} scores better; applied the better one"
        )
    if not result.justification:
        result.justification = _fallback_justification(state, series_card, pool_card)
    result.elapsed_s = time.perf_counter() - started
    _finalize_trace(state, result, started)
    result.tools = tools_called_summary(state)
    return result


def _emit(
    on_step: Optional[Callable[[Optional[int], Dict[str, Any]], None]],
    state: ReactState,
    entry: Dict[str, Any],
) -> None:
    if on_step is None:
        return
    try:
        on_step(state.dataset_index, entry)
    except Exception:
        pass


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _sampling_snapshot(client: Any) -> Dict[str, Any]:
    role = getattr(client, "role", None)
    offset = int(getattr(client, "seed_offset", 0) or 0)
    seed = getattr(role, "seed", None) if role is not None else None
    temperature = getattr(role, "temperature", None) if role is not None else None
    return {
        "seed": None if seed is None else int(seed) + offset,
        "temperature": None
        if temperature is None
        else round(min(0.9, float(temperature) + 0.15 * offset), 3),
        "seed_offset": offset,
    }


def _leader_diagnostics(state: ReactState, no_accept: bool = False) -> Dict[str, Any]:
    best = state.best_attempt()
    if best is None:
        return {}
    confidence = state.selection_confidence()
    ranked = [a for a in state.ranked_attempts() if np.isfinite(a.score)]
    top3 = ranked[:3]
    top3_validation = []
    for i, attempt in enumerate(top3):
        gap = None
        if i + 1 < len(top3):
            gap = round(float(top3[i + 1].score) - float(attempt.score), 6)
        top3_validation.append(
            {
                "id": attempt.attempt_id,
                "strategy": _label(attempt),
                "score": round(float(attempt.score), 4),
                "gap_to_next": gap,
            }
        )
    top3_spread = (
        round(float(top3[-1].score) - float(top3[0].score), 6)
        if len(top3) > 1
        else None
    )
    return {
        "leader_id": best.attempt_id,
        "leader_strategy": _label(best),
        "leader_origin": best.origin,
        "leader_score": round(float(best.score), 4)
        if np.isfinite(best.score)
        else None,
        "runner_up_margin": confidence.get("margin"),
        "top3_validation": top3_validation,
        "top3_spread": top3_spread,
        "verdict": confidence.get("verdict"),
        "note": "accept is disabled in this run; the final history will take the best validation score. Use the remaining turns only if a new combination tests a real hypothesis."
        if no_accept
        else "a small margin or 'indistinguishable' means the runner-up is not statistically worse; accepting the leader is usually right",
    }


def _attempt_ref(attempt: Optional[Attempt]) -> Optional[Dict[str, Any]]:
    if attempt is None:
        return None
    return {
        "id": attempt.attempt_id,
        "score": round(float(attempt.score), 6)
        if attempt.score == attempt.score
        else None,
        "origin": attempt.origin,
        "strategy": _label(attempt),
    }


def _finalize_trace(state: ReactState, result: "ReactResult", started: float) -> None:
    result.finished_at = _utcnow()
    details = result.step_details
    llm_s = sum((float(d.get("llm_call_s") or 0.0) for d in details))
    tool_s = sum((float(d.get("tool_exec_s") or 0.0) for d in details))
    scoring = sum(
        (1 for d in details if d.get("action") == "evaluate_strategy" and d.get("ok"))
    )
    calls = sum((1 for d in details if d.get("action")))
    leader_changes: List[Dict[str, Any]] = []
    current_id = result.final_attempt.attempt_id if result.final_attempt else None
    elapsed = 0.0
    for d in details:
        elapsed += float(d.get("llm_call_s") or 0.0) + float(
            d.get("tool_exec_s") or 0.0
        )
        after = d.get("best_after") or {}
        attempt_id = after.get("id")
        if attempt_id and attempt_id != current_id:
            current_id = attempt_id
            leader_changes.append(
                {
                    "iteration": d.get("iteration"),
                    "attempt_id": attempt_id,
                    "score": after.get("score"),
                    "at_s": round(elapsed, 3),
                }
            )
    total = llm_s + tool_s
    result.derived = {
        "wall_clock_s": round(time.perf_counter() - started, 3),
        "llm_s": round(llm_s, 3),
        "tool_s": round(tool_s, 3),
        "llm_time_share": round(llm_s / total, 4) if total > 0 else None,
        "turns": len(details),
        "tool_calls": calls,
        "scoring_calls": scoring,
        "non_scoring_calls": max(0, calls - scoring),
        "parse_failures": len(result.parse_failures),
        "empty_responses": result.empty_responses,
        "llm_error_retries": result.llm_error_retries,
        "retry_events": len(result.retry_events),
        "best_changes": len(leader_changes),
        "time_to_first_best_s": leader_changes[0]["at_s"] if leader_changes else None,
        "time_after_last_improvement_s": round(elapsed - leader_changes[-1]["at_s"], 3)
        if leader_changes
        else None,
        "leader_changes": leader_changes,
        "selection": state.selection_confidence(),
    }


def _score(attempt: Optional[Attempt]) -> float:
    if attempt is None or not np.isfinite(attempt.score):
        return float("inf")
    return float(attempt.score)


def _parse_final_preset(raw: str, presets: Sequence[str]) -> Optional[str]:
    _, body = split_think(str(raw or ""))
    obj = extract_json(body)
    if isinstance(obj, dict):
        for key in ("score_preset", "preset", "criterion", "score"):
            value = obj.get(key)
            if isinstance(value, str) and value.strip() in presets:
                return value.strip()
    for name in presets:
        if name in (body or str(raw or "")):
            return name
    return None


def _choose_final_preset(
    state: ReactState, client: LLMClient, system: str, result: "ReactResult"
) -> str:
    presets = list(FINAL_SCORE_PRESETS)
    prompt = P.build_final_preset_prompt(
        state, presets, str(getattr(state.config, "score_window_mode", "weighted"))
    )
    started = time.perf_counter()
    raw = ""
    error = ""
    if hasattr(client, "seed_offset"):
        client.seed_offset = 0
    try:
        raw = client.complete(system, prompt)
    except Exception as exc:
        error = str(exc)
        result.errors.append(f"final preset decision failed: {error}")
    llm_s = round(time.perf_counter() - started, 4)
    preset = _parse_final_preset(raw, presets)
    valid = preset is not None
    if preset is None:
        preset = "smape_pocid_50_50"
        result.errors.append(
            f"final preset decision was invalid or empty; falling back to {preset}"
        )
    state.apply_final_preset(preset)
    result.final_score_preset = preset
    result.score_weights = dict(SCORE_PRESETS[preset])
    result.score_weights_name = preset
    result.final_preset_raw = str(raw)[:4000]
    best = state.best_attempt()
    entry = {
        "iteration": result.iterations_used,
        "thought": "",
        "action": "choose_score_preset",
        "action_args": {"score_preset": preset},
        "observation_summary": f"chose {preset}; leader {(best.attempt_id if best else None)}",
        "llm_call_s": llm_s,
        "tool_exec_s": 0.0,
    }
    result.trajectory.append(entry)
    result.step_details.append(
        {
            **entry,
            "turn_started_at": _utcnow(),
            "ok": valid,
            "raw_response": raw,
            "final_preset": preset,
            "final_preset_valid": valid,
            "error": error,
            "observation": {
                "score_preset": preset,
                "leader": best.attempt_id if best else None,
            },
            "turn_finished_at": _utcnow(),
        }
    )
    return preset


def _apply_auto_score_weights(
    state: ReactState, config: ReactConfig, result: "ReactResult"
) -> None:
    if str(getattr(config, "score_preset", "")) != "auto_loo":
        return
    choice = state.auto_score_weights(getattr(config, "score_auto_candidates", None))
    state.apply_score_weights(choice["weights"])
    result.score_weights = dict(choice["weights"])
    result.score_weights_name = str(choice.get("name", ""))
    held_out = choice.get("held_out")
    result.score_weights_held_out = (
        float(held_out) if isinstance(held_out, (int, float)) else None
    )
    result.score_weights_skipped = str(choice.get("skipped", ""))


def _improved(current: float, previous: float, min_gain: float) -> bool:
    if not np.isfinite(previous):
        return np.isfinite(current)
    if not np.isfinite(current):
        return False
    scale = abs(previous) or 1.0
    return (previous - current) / scale > float(min_gain)


def _clip(text: str, limit: int) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _read_accept(state: ReactState, step: AgentStep):
    args = step.action_input or {}
    attempt_id = str(
        args.get("attempt_id") or args.get("id") or args.get("attempt") or ""
    ).strip()
    if not attempt_id:
        best = state.best_attempt()
        if best is None:
            return (None, None, "", "no attempt to accept")
        attempt = best
    else:
        match = [a for a in state.attempts if a.attempt_id == attempt_id]
        if not match:
            known = [a.attempt_id for a in state.ranked_attempts()][:10]
            return (
                None,
                None,
                "",
                f"unknown attempt_id {attempt_id!r}; known: {known}",
            )
        attempt = match[0]
    confidence: Optional[float] = None
    raw_conf = args.get("confidence", args.get("accept_confidence"))
    if raw_conf is not None:
        try:
            confidence = float(np.clip(float(raw_conf), 0.0, 1.0))
        except (TypeError, ValueError):
            confidence = None
    justification = str(
        args.get("justification") or args.get("rationale") or step.thought or ""
    ).strip()
    return (attempt, confidence, _clip(justification, 1200), "")


def _fallback_justification(
    state: ReactState, series_card: Dict[str, Any], pool_card: Dict[str, Any]
) -> str:
    best = state.best_attempt()
    if best is None:
        return "no attempt was evaluated"
    bits: List[str] = []
    trend = series_card.get("trend_strength")
    seasonal = series_card.get("seasonal_strength")
    if trend is not None and seasonal is not None:
        bits.append(f"trend strength {trend} and seasonal strength {seasonal}")
    stability = pool_card.get("ranking_stability", {})
    tau, verdict = (stability.get("mean_kendall_tau"), stability.get("verdict"))
    if tau is not None:
        bits.append(f"model ranking is {verdict} across windows (Kendall tau {tau})")
    corr = pool_card.get("error_correlation", {})
    if isinstance(corr, dict) and corr.get("n_groups") is not None:
        bits.append(
            f"{corr.get('n_independent')} of {pool_card.get('n_models')} models carry independent error"
        )
    spread = pool_card.get("error_table", {}).get("relative_spread")
    if spread is not None:
        bits.append(f"relative error spread across the pool is {spread}")
    context = "; ".join(bits) if bits else "no distinguishing series characteristics"
    origin = (
        "a seeded deterministic baseline"
        if best.origin == "baseline"
        else "an agent proposal"
    )
    return f"Selected '{_label(best)}' ({origin}) as the best of {len(state.attempts)} backtested attempts, score {round(float(best.score), 4)}. Series context: {context}."


def _label(attempt: Attempt) -> str:
    spec = attempt.spec
    parts = [str(spec.get("combine"))]
    if spec.get("pool") and spec["pool"] != "pool_full":
        parts.append(f"on {spec['pool']}")
    if spec.get("weights"):
        parts.append(f"weighted by {spec['weights']}")
    if spec.get("model"):
        parts.append(str(spec["model"]))
    return " ".join(parts)
