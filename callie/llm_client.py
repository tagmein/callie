"""Unified LLM client supporting Local Ollama and OpenAI-compatible URLs."""

from __future__ import annotations

import ast
import json
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any

import httpx

from .config import ConfigManager, model_supports_thinking

_THINK_RE = re.compile(r"<think>.*?(?:</think>|$)", re.DOTALL | re.IGNORECASE)
_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", re.DOTALL | re.IGNORECASE)
_FUNCTION_TAG_RE = re.compile(
    r"<function=([a-zA-Z0-9_.-]+)>\s*(.*?)\s*(?:</function>|$)",
    re.DOTALL | re.IGNORECASE,
)
_PARAM_TAG_RE = re.compile(
    r"<parameter=([a-zA-Z0-9_.-]+)>\s*(.*?)\s*</parameter>",
    re.DOTALL | re.IGNORECASE,
)


def strip_thinking(text: str) -> str:
    cleaned = _THINK_RE.sub("", text or "")
    cleaned = _TOOL_CALL_TAG_RE.sub("", cleaned)
    cleaned = _FUNCTION_TAG_RE.sub("", cleaned)
    return cleaned.strip()


@dataclass(slots=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass(slots=True)
class LLMResponse:
    text: str
    model_id: str
    model_label: str
    provider_kind: str
    latency_ms: float
    tool_calls: list[ToolCall] = field(default_factory=list)


def _strip_code_fences(text: str) -> str:
    s = text.strip()
    s = re.sub(r"^```(?:json|python)?\s*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s*```$", "", s)
    return s.strip()


def _parse_tool_arguments(raw_args: Any) -> dict[str, Any]:
    if isinstance(raw_args, dict):
        return dict(raw_args)
    if isinstance(raw_args, str):
        text = _strip_code_fences(raw_args)
        if not text:
            return {}
        for candidate in (text, re.sub(r",\s*([}\]])", r"\1", text)):
            try:
                parsed = json.loads(candidate)
                if isinstance(parsed, str):
                    inner = _strip_code_fences(parsed)
                    if inner:
                        parsed = json.loads(inner)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                pass
        try:
            lit = ast.literal_eval(text)
            if isinstance(lit, dict):
                return dict(lit)
        except (ValueError, SyntaxError):
            pass
    return {}


def _extract_name_and_args_from_obj(obj: dict[str, Any]) -> tuple[str, Any]:
    if isinstance(obj.get("function"), dict):
        fn = obj["function"]
        name = str(fn.get("name") or "").strip()
        raw_args = (
            fn.get("arguments")
            if "arguments" in fn
            else fn.get("parameters", fn.get("args"))
        )
        return name, raw_args
    name = str(obj.get("name") or obj.get("tool") or "").strip()
    raw_args = (
        obj.get("arguments")
        if "arguments" in obj
        else obj.get("parameters", obj.get("args"))
    )
    return name, raw_args


def _parse_json_object_tolerant(text: str) -> dict[str, Any] | None:
    cleaned = _strip_code_fences(text)
    if not cleaned:
        return None
    for candidate in (cleaned, re.sub(r",\s*([}\]])", r"\1", cleaned)):
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass
    try:
        lit = ast.literal_eval(cleaned)
        if isinstance(lit, dict):
            return dict(lit)
    except (ValueError, SyntaxError):
        pass
    return None


def _extract_tool_calls(
    raw_calls: Any,
    raw_text: str,
    allowed_tool_names: Iterable[str] | None = None,
) -> tuple[list[ToolCall], str]:
    allowed_set = frozenset(str(n).strip() for n in (allowed_tool_names or ()) if str(n).strip())
    calls: list[ToolCall] = []
    if isinstance(raw_calls, list):
        for idx, item in enumerate(raw_calls):
            if not isinstance(item, dict):
                continue
            fn = item.get("function") if isinstance(item.get("function"), dict) else {}
            name = str(fn.get("name") or item.get("name") or "").strip()
            raw_args = fn.get("arguments") if "arguments" in fn else item.get("arguments")
            call_id = str(item.get("id") or f"call_{idx + 1}")
            if name:
                calls.append(ToolCall(id=call_id, name=name, arguments=_parse_tool_arguments(raw_args)))

    text_no_think = _THINK_RE.sub("", raw_text or "")

    # Fallback 1: <tool_call>...</tool_call> (or unclosed <tool_call>{...)
    if not calls and _TOOL_CALL_TAG_RE.search(text_no_think):
        for idx, match in enumerate(_TOOL_CALL_TAG_RE.finditer(text_no_think)):
            inner = match.group(1).strip()
            obj = _parse_json_object_tolerant(inner)
            if obj is not None:
                name, raw_args = _extract_name_and_args_from_obj(obj)
                if name:
                    calls.append(ToolCall(id=f"call_{idx + 1}", name=name, arguments=_parse_tool_arguments(raw_args)))
                continue
            fn_match = _FUNCTION_TAG_RE.search(inner)
            if fn_match:
                name = fn_match.group(1).strip()
                body = fn_match.group(2).strip()
                param_pairs = {pm.group(1).strip(): pm.group(2).strip() for pm in _PARAM_TAG_RE.finditer(body)}
                args_dict = param_pairs if param_pairs else _parse_tool_arguments(body)
                if name:
                    calls.append(ToolCall(id=f"call_{idx + 1}", name=name, arguments=args_dict))

    # Fallback 2: standalone <function=name>...</function>
    if not calls and _FUNCTION_TAG_RE.search(text_no_think):
        for idx, match in enumerate(_FUNCTION_TAG_RE.finditer(text_no_think)):
            name = match.group(1).strip()
            body = match.group(2).strip()
            param_pairs = {pm.group(1).strip(): pm.group(2).strip() for pm in _PARAM_TAG_RE.finditer(body)}
            args_dict = param_pairs if param_pairs else _parse_tool_arguments(body)
            if name:
                calls.append(ToolCall(id=f"call_{idx + 1}", name=name, arguments=args_dict))

    cleaned_text = strip_thinking(text_no_think)

    # Fallback 3: fenced or bare JSON tool call objects matching allowed_tool_names
    if not calls and allowed_set and "{" in cleaned_text:
        spans_to_strip: list[tuple[int, int]] = []
        # Check fenced ```json blocks first
        for fence_m in re.finditer(r"```(?:json)?\s*(.*?)\s*```", cleaned_text, flags=re.DOTALL | re.IGNORECASE):
            obj = _parse_json_object_tolerant(fence_m.group(1))
            if obj is None:
                continue
            name, raw_args = _extract_name_and_args_from_obj(obj)
            if name in allowed_set:
                calls.append(ToolCall(id=f"call_{len(calls) + 1}", name=name, arguments=_parse_tool_arguments(raw_args)))
                spans_to_strip.append((fence_m.start(), fence_m.end()))

        if not calls:
            decoder = json.JSONDecoder()
            pos = 0
            while pos < len(cleaned_text):
                brace_idx = cleaned_text.find("{", pos)
                if brace_idx < 0:
                    break
                try:
                    obj, end_idx = decoder.raw_decode(cleaned_text, brace_idx)
                except json.JSONDecodeError:
                    pos = brace_idx + 1
                    continue
                if isinstance(obj, dict):
                    name, raw_args = _extract_name_and_args_from_obj(obj)
                    if name in allowed_set:
                        calls.append(
                            ToolCall(id=f"call_{len(calls) + 1}", name=name, arguments=_parse_tool_arguments(raw_args))
                        )
                        spans_to_strip.append((brace_idx, end_idx))
                pos = end_idx

        if spans_to_strip:
            pieces: list[str] = []
            cursor = 0
            for start, end in spans_to_strip:
                pieces.append(cleaned_text[cursor:start])
                cursor = end
            pieces.append(cleaned_text[cursor:])
            cleaned_text = re.sub(r"\s+", " ", "".join(pieces)).strip()

    return calls, cleaned_text


def _strip_tool_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Drop tool messages and assistant tool_calls when retrying a non-tool-capable model."""
    cleaned: list[dict[str, Any]] = []
    for msg in messages:
        role = str(msg.get("role") or "user")
        if role == "tool":
            continue
        if role == "assistant" and msg.get("tool_calls"):
            txt = str(msg.get("content") or "").strip()
            if txt:
                cleaned.append({"role": "assistant", "content": txt})
            continue
        cleaned.append(msg)
    return cleaned


def _format_messages_ollama(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    formatted: list[dict[str, Any]] = []
    for msg in messages:
        role = str(msg.get("role") or "user")
        if role == "assistant" and msg.get("tool_calls"):
            out_tcs: list[dict[str, Any]] = []
            for tc in msg["tool_calls"]:
                if isinstance(tc, ToolCall):
                    out_tcs.append({
                        "type": "function",
                        "function": {"name": tc.name, "arguments": dict(tc.arguments)},
                    })
                elif isinstance(tc, dict):
                    fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                    name = str(fn.get("name") or tc.get("name") or "")
                    raw_args = fn.get("arguments") if "arguments" in fn else tc.get("arguments")
                    out_tcs.append({
                        "type": "function",
                        "function": {"name": name, "arguments": _parse_tool_arguments(raw_args)},
                    })
            formatted.append({
                "role": "assistant",
                "content": str(msg.get("content") or ""),
                "tool_calls": out_tcs,
            })
        elif role == "tool":
            tool_msg: dict[str, Any] = {
                "role": "tool",
                "content": str(msg.get("content") or ""),
                "tool_name": str(msg.get("tool_name") or msg.get("name") or ""),
            }
            if msg.get("tool_call_id"):
                tool_msg["tool_call_id"] = str(msg["tool_call_id"])
            formatted.append(tool_msg)
        else:
            formatted.append({
                "role": role,
                "content": str(msg.get("content") or ""),
            })
    return formatted


def _format_messages_openai(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    formatted: list[dict[str, Any]] = []
    for msg in messages:
        role = str(msg.get("role") or "user")
        if role == "assistant" and msg.get("tool_calls"):
            out_tcs: list[dict[str, Any]] = []
            for idx, tc in enumerate(msg["tool_calls"]):
                if isinstance(tc, ToolCall):
                    out_tcs.append({
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.name, "arguments": json.dumps(tc.arguments)},
                    })
                elif isinstance(tc, dict):
                    fn = tc.get("function") if isinstance(tc.get("function"), dict) else {}
                    name = str(fn.get("name") or tc.get("name") or "")
                    raw_args = fn.get("arguments") if "arguments" in fn else tc.get("arguments")
                    args_str = raw_args if isinstance(raw_args, str) else json.dumps(_parse_tool_arguments(raw_args))
                    out_tcs.append({
                        "id": str(tc.get("id") or f"call_{idx + 1}"),
                        "type": "function",
                        "function": {"name": name, "arguments": args_str},
                    })
            formatted.append({
                "role": "assistant",
                "content": str(msg.get("content") or ""),
                "tool_calls": out_tcs,
            })
        elif role == "tool":
            formatted.append({
                "role": "tool",
                "tool_call_id": str(msg.get("tool_call_id") or ""),
                "name": str(msg.get("name") or msg.get("tool_name") or ""),
                "content": str(msg.get("content") or ""),
            })
        else:
            formatted.append({
                "role": role,
                "content": str(msg.get("content") or ""),
            })
    return formatted


class LLMClient:
    """Async client reading active model & provider dynamically per call."""

    def __init__(self, config: ConfigManager, timeout: float = 150.0) -> None:
        self.config = config
        self.timeout = timeout

    def _resolve_target(self, model_id_override: str | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
        cfg = self.config.get()
        if model_id_override:
            model = next((m for m in cfg.get("models", []) if m.get("id") == model_id_override), None)
            if model is None:
                model = self.config.get_active_model()
        else:
            model = self.config.get_active_model()

        provider = self.config.get_provider(model.get("provider_id", "ollama")) or {
            "id": "ollama",
            "name": "Local Ollama",
            "kind": "ollama",
            "base_url": "http://127.0.0.1:11434",
            "api_key": "",
        }
        return model, provider

    async def chat(
        self,
        messages: list[dict[str, Any]],
        json_schema: dict[str, Any] | None = None,
        temperature: float = 0.3,
        max_tokens: int = 384,
        model_id_override: str | None = None,
        force_no_think: bool | None = None,
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        import time

        t0 = time.perf_counter()
        model, provider = self._resolve_target(model_id_override)
        kind = provider.get("kind", "ollama")
        base_url = str(provider.get("base_url", "http://127.0.0.1:11434")).rstrip("/")
        api_key = str(provider.get("api_key", "") or "")
        model_name = str(model.get("model_name", "qwen3:4b"))
        supports_thinking = model_supports_thinking(model)
        if force_no_think is True:
            use_thinking = False
        elif force_no_think is False:
            use_thinking = supports_thinking
        else:
            use_thinking = supports_thinking and bool(self.config.get_value("thinking_enabled", False))
        disable_thinking = not use_thinking

        if kind == "ollama":
            raw_text, raw_calls = await self._chat_ollama(
                base_url=base_url,
                model_name=model_name,
                messages=messages,
                json_schema=json_schema,
                temperature=temperature,
                max_tokens=max_tokens,
                num_ctx=int(model.get("num_ctx", 4096)),
                disable_thinking=disable_thinking,
                tools=tools,
            )
        else:
            raw_text, raw_calls = await self._chat_openai_compat(
                base_url=base_url,
                api_key=api_key,
                model_name=model_name,
                messages=messages,
                json_mode=json_schema is not None,
                temperature=temperature,
                max_tokens=max_tokens,
                tools=tools,
            )

        allowed_names = (
            frozenset(
                str(t.get("function", {}).get("name", "")).strip()
                for t in (tools or [])
                if isinstance(t, dict)
            )
            - {""}
        )
        tool_calls, cleaned_text = _extract_tool_calls(raw_calls, raw_text, allowed_tool_names=allowed_names)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return LLMResponse(
            text=cleaned_text,
            model_id=str(model.get("id", model_name)),
            model_label=str(model.get("label") or model_name),
            provider_kind=kind,
            latency_ms=elapsed_ms,
            tool_calls=tool_calls,
        )

    async def _chat_ollama(
        self,
        base_url: str,
        model_name: str,
        messages: list[dict[str, Any]],
        json_schema: dict[str, Any] | None,
        temperature: float,
        max_tokens: int,
        num_ctx: int,
        disable_thinking: bool,
        tools: list[dict[str, Any]] | None = None,
    ) -> tuple[str, Any]:
        payload: dict[str, Any] = {
            "model": model_name,
            "messages": _format_messages_ollama(messages),
            "stream": False,
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
                "num_ctx": num_ctx,
            },
        }
        if json_schema is not None:
            payload["format"] = json_schema
        elif tools:
            payload["tools"] = tools
        payload["think"] = not disable_thinking

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(f"{base_url}/api/chat", json=payload)
            if resp.status_code == 400 and "think" in resp.text.lower() and "think" in payload:
                payload.pop("think", None)
                resp = await client.post(f"{base_url}/api/chat", json=payload)
            if resp.status_code == 400 and "tools" in payload:
                payload.pop("tools", None)
                payload["messages"] = _format_messages_ollama(_strip_tool_messages(messages))
                resp = await client.post(f"{base_url}/api/chat", json=payload)
            resp.raise_for_status()
            data = resp.json()
            msg_obj = data.get("message") or {}
            return str(msg_obj.get("content") or ""), msg_obj.get("tool_calls")

    async def _chat_openai_compat(
        self,
        base_url: str,
        api_key: str,
        model_name: str,
        messages: list[dict[str, Any]],
        json_mode: bool,
        temperature: float,
        max_tokens: int,
        tools: list[dict[str, Any]] | None = None,
    ) -> tuple[str, Any]:
        # Accept either .../v1 or root host URL cleanly
        url = base_url if base_url.endswith("/v1") else f"{base_url}/v1"
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        payload: dict[str, Any] = {
            "model": model_name,
            "messages": _format_messages_openai(messages),
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": False,
        }
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        elif tools:
            payload["tools"] = tools

        async with httpx.AsyncClient(timeout=self.timeout) as client:
            resp = await client.post(f"{url}/chat/completions", headers=headers, json=payload)
            if resp.status_code == 400 and json_mode:
                # Some minimal OpenAI-compatible servers reject response_format
                payload.pop("response_format", None)
                resp = await client.post(f"{url}/chat/completions", headers=headers, json=payload)
            if resp.status_code == 400 and "tools" in payload:
                payload.pop("tools", None)
                payload["messages"] = _format_messages_openai(_strip_tool_messages(messages))
                resp = await client.post(f"{url}/chat/completions", headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
            choices = data.get("choices") or []
            if not choices:
                return "", None
            msg_obj = choices[0].get("message") or {}
            return str(msg_obj.get("content") or ""), msg_obj.get("tool_calls")

    async def list_ollama_models(self, base_url: str = "http://127.0.0.1:11434") -> list[dict[str, Any]]:
        url = base_url.rstrip("/")
        async with httpx.AsyncClient(timeout=10.0) as client:
            resp = await client.get(f"{url}/api/tags")
            resp.raise_for_status()
            return list(resp.json().get("models", []))

    async def pull_ollama_model(
        self,
        model_name: str,
        base_url: str = "http://127.0.0.1:11434",
        on_progress: Any = None,
    ) -> dict[str, Any]:
        url = base_url.rstrip("/")
        last_status: dict[str, Any] = {"status": "starting"}
        async with httpx.AsyncClient(timeout=httpx.Timeout(600.0, connect=10.0)) as client:
            async with client.stream(
                "POST",
                f"{url}/api/pull",
                json={"model": model_name, "stream": True},
            ) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line:
                        continue
                    try:
                        chunk = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    last_status = chunk
                    if on_progress:
                        await on_progress(chunk)
        return last_status

    async def probe_openai_models(self, base_url: str, api_key: str = "") -> list[str]:
        base = base_url.rstrip("/")
        url = base if base.endswith("/v1") else f"{base}/v1"
        headers: dict[str, str] = {}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        async with httpx.AsyncClient(timeout=12.0) as client:
            resp = await client.get(f"{url}/models", headers=headers)
            resp.raise_for_status()
            data = resp.json()
            models = [str(item.get("id", "")) for item in data.get("data", []) if item.get("id")]
            models.sort()
            return models
