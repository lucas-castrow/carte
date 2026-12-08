from __future__ import annotations
import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Protocol, Sequence
from carte.config import LLMRole


class LLMError(RuntimeError):
    pass


class LLMClient(Protocol):
    name: str

    def complete(self, system: str, user: str) -> str: ...


@dataclass
class ScriptedLLM:
    responses: Sequence[str]
    name: str = "scripted"
    calls: List[Dict[str, str]] = field(default_factory=list)

    def complete(self, system: str, user: str) -> str:
        self.calls.append({"system": system, "user": user})
        idx = len(self.calls) - 1
        if idx >= len(self.responses):
            raise LLMError(
                f"scripted client exhausted after {len(self.responses)} responses; the loop asked for one more turn than the script provides"
            )
        return self.responses[idx]


@dataclass
class OllamaClient:
    role: LLMRole
    num_ctx: int = 8192
    timeout: float = 600.0
    _chat: Any = field(default=None, repr=False)
    last_meta: Dict[str, Any] = field(default_factory=dict, repr=False)
    seed_offset: int = 0

    @property
    def name(self) -> str:
        return self.role.label()

    def _client(self) -> Any:
        if self._chat is None:
            try:
                from ollama import Client
            except Exception as exc:
                raise LLMError("the `ollama` package is not installed") from exc
            self._chat = Client(host=self.role.base_url, timeout=self.timeout)
        return self._chat

    def _request_chat(
        self, system: str, user: str, options: Dict[str, Any], think: Any
    ) -> Any:
        kwargs: Dict[str, Any] = {}
        if think is not None:
            kwargs["think"] = think
        return self._client().chat(
            model=self.role.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            options=options,
            stream=False,
            **kwargs,
        )

    def complete(self, system: str, user: str) -> str:
        num_ctx = int(os.environ.get("OLLAMA_NUM_CTX", self.num_ctx))
        temperature = min(
            0.9, float(self.role.temperature) + 0.15 * int(self.seed_offset)
        )
        options: Dict[str, Any] = {"temperature": temperature, "num_ctx": num_ctx}
        if getattr(self.role, "seed", None) is not None:
            options["seed"] = int(self.role.seed) + int(self.seed_offset)
        think = getattr(self.role, "reasoning", None)
        self.last_meta = {}
        fell_back = False
        try:
            response = self._request_chat(system, user, options, think)
        except Exception as exc:
            if think is not False and _is_tool_call_parse_error(exc):
                try:
                    response = self._request_chat(system, user, options, False)
                    fell_back = True
                except Exception as exc2:
                    raise LLMError(
                        f"Ollama call failed ({self.role.label()}): {exc2}"
                    ) from exc2
            else:
                raise LLMError(
                    f"Ollama call failed ({self.role.label()}): {exc}"
                ) from exc
        message = (
            response.get("message")
            if hasattr(response, "get")
            else getattr(response, "message", None)
        )
        content = (
            message.get("content")
            if hasattr(message, "get")
            else getattr(message, "content", "")
        ) or ""
        thinking = (
            message.get("thinking")
            if hasattr(message, "get")
            else getattr(message, "thinking", "")
        ) or ""
        meta: Dict[str, Any] = {
            "num_ctx": num_ctx,
            "seed": options.get("seed"),
            "temperature": temperature,
            "thinking_chars": len(thinking),
            "content_chars": len(content),
        }
        if thinking:
            meta["thinking_text"] = str(thinking)[:12000]
        if fell_back:
            meta["think_fallback_off"] = True
        for k in _META_KEYS:
            v = (
                response.get(k)
                if hasattr(response, "get")
                else getattr(response, k, None)
            )
            if v is not None:
                meta[k] = v
        self.last_meta = meta
        return str(content)


def _is_tool_call_parse_error(exc: BaseException) -> bool:
    text = str(getattr(exc, "error", "") or exc)
    return "error parsing tool call" in text


_META_KEYS = (
    "prompt_eval_count",
    "eval_count",
    "eval_duration",
    "prompt_eval_duration",
    "total_duration",
    "load_duration",
    "done_reason",
)


def build_client(role: LLMRole) -> Optional[LLMClient]:
    return OllamaClient(role=role) if role.enabled else None


def check_client(client: Optional[LLMClient]) -> tuple[bool, str]:
    if client is None:
        return (True, "no client configured")
    try:
        reply = client.complete("Reply with the single word OK.", "Say OK.")
    except LLMError as exc:
        return (False, str(exc))
    except Exception as exc:
        return (False, f"{type(exc).__name__}: {exc}")
    text = str(reply).strip()
    if not text:
        return (False, "the model answered with an empty string")
    return (True, text[:120])


_THINK = re.compile("<think>(.*?)</think>", re.DOTALL | re.IGNORECASE)
_ORPHAN_THINK = re.compile("^.*?</think>", re.DOTALL | re.IGNORECASE)
_FENCE = re.compile("```(?:json)?\\s*(.*?)```", re.DOTALL)


def split_think(text: str) -> tuple[str, str]:
    if not isinstance(text, str) or not text:
        return ("", "")
    thoughts = [m.strip() for m in _THINK.findall(text)]
    body = _THINK.sub("", text)
    if "</think>" in body.lower():
        head, _, tail = body.partition("</think>")
        thoughts.append(head.strip())
        body = tail
    return ("\n\n".join((t for t in thoughts if t)), body.strip())


def extract_json(text: str) -> Optional[Any]:
    if not isinstance(text, str) or not text.strip():
        return None
    candidates: List[str] = []
    fenced = _FENCE.findall(text)
    candidates.extend((f.strip() for f in fenced))
    candidates.append(text.strip())
    for candidate in candidates:
        if not candidate:
            continue
        try:
            return json.loads(candidate)
        except (json.JSONDecodeError, ValueError):
            pass
        for opener, closer in (("{", "}"), ("[", "]")):
            found = _scan_balanced(candidate, opener, closer)
            if found is not None:
                return found
    return None


def _scan_balanced(text: str, opener: str, closer: str) -> Optional[Any]:
    start = text.find(opener)
    if start == -1:
        return None
    depth, in_string, escaped = (0, False, False)
    for i in range(start, len(text)):
        ch = text[i]
        if escaped:
            escaped = False
            continue
        if ch == "\\" and in_string:
            escaped = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == opener:
            depth += 1
        elif ch == closer:
            depth -= 1
            if depth == 0:
                try:
                    return json.loads(text[start : i + 1])
                except (json.JSONDecodeError, ValueError):
                    return None
    return None


@dataclass
class AgentStep:
    thought: str = ""
    action: str = ""
    action_input: Dict[str, Any] = field(default_factory=dict)
    raw: str = ""
    parse_error: str = ""

    @property
    def ok(self) -> bool:
        return bool(self.action) and (not self.parse_error)


_ACTION = re.compile("^\\s*action\\s*:\\s*(.+?)\\s*$", re.IGNORECASE | re.MULTILINE)
_ACTION_INPUT = re.compile("action\\s*_?\\s*input\\s*:", re.IGNORECASE)
_THOUGHT = re.compile("^\\s*thought\\s*:\\s*(.*?)$", re.IGNORECASE | re.MULTILINE)


def parse_agent_step(text: str) -> AgentStep:
    step = AgentStep(raw=text or "")
    thinking, body = split_think(text or "")
    step.thought = thinking
    if not body.strip():
        step.parse_error = "empty response"
        return step
    obj = extract_json(body)
    if isinstance(obj, dict) and ("action" in obj or "tool" in obj):
        step.action = str(obj.get("action") or obj.get("tool") or "").strip()
        args = obj.get("action_input", obj.get("args", obj.get("input", {})))
        if isinstance(args, str):
            args = extract_json(args) or {}
        step.action_input = args if isinstance(args, dict) else {}
        if not step.thought:
            step.thought = str(obj.get("thought") or obj.get("reasoning") or "").strip()
        if not step.action:
            step.parse_error = "json step without an 'action' field"
        return step
    matches = _ACTION.findall(body)
    action = ""
    for candidate in matches:
        cleaned = (
            candidate.strip().strip("`\"'").split()[0] if candidate.strip() else ""
        )
        if cleaned and (not _ACTION_INPUT.match(candidate.strip())):
            action = cleaned
            break
    if not action:
        step.parse_error = "no 'Action:' line found"
        return step
    step.action = action
    if not step.thought:
        thoughts = _THOUGHT.findall(body)
        step.thought = thoughts[0].strip() if thoughts else ""
    tail = (
        body[body.lower().find("action input") :]
        if _ACTION_INPUT.search(body)
        else body
    )
    args = extract_json(tail)
    step.action_input = args if isinstance(args, dict) else {}
    return step
