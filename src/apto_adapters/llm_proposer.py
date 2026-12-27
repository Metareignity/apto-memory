"""Stdlib-only multi-provider LLM proposer with strict hallucination firewall & metering."""

from __future__ import annotations

import json, re, time, urllib.error, urllib.request
from typing import Any, Callable, Literal

from src.apto_memory.schema import (
    ActionCall, ContradictionPacket, EffectDiff, Fact, GoalSpec, PatchProposal, SymbolicState,
)

WireDialect = Literal["openai_compat", "gemini", "anthropic"]
_VALID_PATCH_KINDS = frozenset({"guard", "branch", "replace_step", "noop"})
_FENCE_RE = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.DOTALL)


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Extract first valid JSON object from raw text, markdown fences, or surrounding prose."""
    if not isinstance(text, str) or not text.strip():
        return None
    s = text.strip()
    cands = [m.group(1).strip() for m in _FENCE_RE.finditer(s)] + [s]
    for cand in cands:
        try:
            obj = json.loads(cand)
            if isinstance(obj, dict):
                return obj
        except ValueError:
            pass
    start = s.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(s)):
            ch = s[i]
            if in_str:
                esc = (not esc and ch == "\\")
                if not esc and ch == '"' and (i == 0 or s[i - 1] != "\\" or s[i - 2 : i] == "\\\\"):
                    in_str = False
            elif ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(s[start : i + 1])
                        if isinstance(obj, dict):
                            return obj
                    except ValueError:
                        pass
                    break
        start = s.find("{", start + 1)
    return None


def _parse_facts(obj: Any) -> tuple[Fact, ...] | None:
    if obj is None:
        return ()
    if not isinstance(obj, (list, tuple)):
        return None
    out: list[Fact] = []
    for item in obj:
        if not isinstance(item, dict):
            return None
        rel, args = item.get("rel"), item.get("args", ())
        if not isinstance(rel, str) or not rel or not isinstance(args, (list, tuple)) or any(not isinstance(a, str) for a in args):
            return None
        out.append(Fact(rel, tuple(args)))
    return tuple(out)


def _validate_action(obj: Any, allowed_ops: frozenset[str] | None) -> ActionCall | None:
    if not isinstance(obj, dict):
        return None
    op, raw_args = obj.get("op"), obj.get("args", [])
    if not isinstance(op, str) or not op or (allowed_ops is not None and op not in allowed_ops):
        return None
    items: list[tuple[Any, Any]]
    if isinstance(raw_args, dict):
        items = list(raw_args.items())
    elif isinstance(raw_args, (list, tuple)) and all(isinstance(e, (list, tuple)) and len(e) == 2 for e in raw_args):
        items = [(e[0], e[1]) for e in raw_args]
    else:
        return None
    if any(not isinstance(k, str) or not isinstance(v, str) for k, v in items):
        return None
    return ActionCall(op, tuple((k, v) for k, v in items))


def _validate_patch(obj: Any, allowed_ops: frozenset[str] | None) -> PatchProposal | None:
    if not isinstance(obj, dict):
        return None
    kind = obj.get("kind", "branch")
    if not isinstance(kind, str) or kind not in _VALID_PATCH_KINDS:
        return None
    pre, neg = _parse_facts(obj.get("add_pre_facts")), _parse_facts(obj.get("add_neg_pre_facts"))
    if pre is None or neg is None:
        return None
    rep_act: ActionCall | None = None
    if obj.get("replacement_step_action") is not None:
        rep_act = _validate_action(obj["replacement_step_action"], allowed_ops)
        if rep_act is None:
            return None
    rep_diff: EffectDiff | None = None
    if obj.get("replacement_expected_diff") is not None:
        rd = obj["replacement_expected_diff"]
        if not isinstance(rd, dict):
            return None
        add_f, rem_f = _parse_facts(rd.get("added")), _parse_facts(rd.get("removed"))
        if add_f is None or rem_f is None:
            return None
        rep_diff = EffectDiff(added=add_f, removed=rem_f)
    note = obj.get("note", "")
    if not isinstance(note, str):
        return None
    return PatchProposal(kind=kind, add_pre_facts=pre, add_neg_pre_facts=neg, replacement_step_action=rep_act, replacement_expected_diff=rep_diff, note=note)  # type: ignore[arg-type]


def _default_urllib_transport(req_dict: dict[str, Any]) -> dict[str, Any]:
    headers = dict(req_dict["headers"])
    req = urllib.request.Request(
        url=req_dict["url"],
        data=json.dumps(req_dict["body"], sort_keys=True).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=float(req_dict.get("timeout_s", 30.0))) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raw_err = exc.read().decode("utf-8", errors="replace")[:400]
        for hk in ("Authorization", "x-goog-api-key", "x-api-key"):
            hv = headers.get(hk, "")
            if hv:
                raw_err = raw_err.replace(hv, "[REDACTED]").replace(hv.replace("Bearer ", ""), "[REDACTED]")
        raise RuntimeError(f"HTTP {exc.code}: {raw_err}") from None


class HTTPModelTransport:
    """Pure-stdlib multi-dialect HTTP wire adapter (openai_compat, gemini, anthropic)."""

    def __init__(
        self, dialect: WireDialect, base_url: str, model: str, api_key: str = "", *,
        timeout_s: float = 30.0, temperature: float = 0.0, max_tokens: int = 512,
        transport: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    ) -> None:
        if dialect not in ("openai_compat", "gemini", "anthropic"):
            raise ValueError(f"Unsupported dialect: {dialect}")
        self.dialect: WireDialect = dialect
        self.base_url, self.model, self.api_key = base_url.rstrip("/"), str(model), str(api_key)
        self.timeout_s, self.temperature, self.max_tokens = float(timeout_s), float(temperature), int(max_tokens)
        self._transport = transport or _default_urllib_transport

    def build_request(
        self, system_prompt: str, user_prompt: str, *, image_b64: str | None = None, mime_type: str = "image/png"
    ) -> dict[str, Any]:
        if self.dialect == "openai_compat":
            url = self.base_url if self.base_url.endswith("/chat/completions") else f"{self.base_url}/chat/completions"
            headers = {"Content-Type": "application/json", **({"Authorization": f"Bearer {self.api_key}"} if self.api_key else {})}
            content: Any = [{"type": "text", "text": user_prompt}, {"type": "image_url", "image_url": {"url": f"data:{mime_type};base64,{image_b64}"}}] if image_b64 else user_prompt
            body = {"model": self.model, "temperature": self.temperature, "max_tokens": self.max_tokens, "messages": [{"role": "system", "content": system_prompt}, {"role": "user", "content": content}]}
        elif self.dialect == "gemini":
            url = f"{self.base_url}/models/{self.model}:generateContent"
            headers = {"Content-Type": "application/json", **({"x-goog-api-key": self.api_key} if self.api_key else {})}
            parts: list[dict[str, Any]] = [{"text": user_prompt}] + ([{"inlineData": {"mimeType": mime_type, "data": image_b64}}] if image_b64 else [])
            body = {"systemInstruction": {"parts": [{"text": system_prompt}]}, "contents": [{"role": "user", "parts": parts}], "generationConfig": {"temperature": self.temperature, "maxOutputTokens": self.max_tokens}}
        else:
            url = self.base_url if self.base_url.endswith("/messages") else (f"{self.base_url}/messages" if self.base_url.endswith("/v1") else f"{self.base_url}/v1/messages")
            headers = {"Content-Type": "application/json", "anthropic-version": "2023-06-01", **({"x-api-key": self.api_key} if self.api_key else {})}
            content = [{"type": "text", "text": user_prompt}, {"type": "image", "source": {"type": "base64", "media_type": mime_type, "data": image_b64}}] if image_b64 else user_prompt
            body = {"model": self.model, "max_tokens": self.max_tokens, "temperature": self.temperature, "system": system_prompt, "messages": [{"role": "user", "content": content}]}
        return {"dialect": self.dialect, "url": url, "headers": headers, "body": body, "timeout_s": self.timeout_s}

    def parse_response(self, resp: dict[str, Any]) -> tuple[str, int, int, int]:
        if self.dialect == "openai_compat":
            ch = resp.get("choices") or []
            txt = str(((ch[0].get("message") or {}).get("content", "")) if ch else "")
            u = resp.get("usage") or {}
            pt, ct = int(u.get("prompt_tokens", 0)), int(u.get("completion_tokens", 0))
            return txt, pt, ct, int(u.get("total_tokens", pt + ct))
        if self.dialect == "gemini":
            cands = resp.get("candidates") or []
            parts = ((cands[0].get("content") or {}).get("parts") or []) if cands else []
            txt = "".join(str(p.get("text", "")) for p in parts if isinstance(p, dict))
            u = resp.get("usageMetadata") or {}
            pt, ct = int(u.get("promptTokenCount", 0)), int(u.get("candidatesTokenCount", 0))
            return txt, pt, ct, int(u.get("totalTokenCount", pt + ct))
        blocks = resp.get("content") or []
        txt = "".join(str(b.get("text", "")) for b in blocks if isinstance(b, dict) and b.get("type") == "text")
        u = resp.get("usage") or {}
        pt, ct = int(u.get("input_tokens", 0)), int(u.get("output_tokens", 0))
        return txt, pt, ct, pt + ct

    def complete(self, system_prompt: str, user_prompt: str, *, image_b64: str | None = None, mime_type: str = "image/png") -> tuple[str, int, int, int, float]:
        req = self.build_request(system_prompt, user_prompt, image_b64=image_b64, mime_type=mime_type)
        t0 = time.perf_counter()
        resp = self._transport(req)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        txt, pt, ct, tt = self.parse_response(resp)
        return txt, pt, ct, tt, dt_ms


class UniversalLLMProposer:
    """Production stdlib ProposerProtocol adapter with schema firewall and real token metering."""

    _SYS_ACTION = 'Respond with strict JSON only: {"op": str, "args": [[k, v], ...]}.'
    _SYS_PATCH = (
        'Respond with strict JSON only: {"kind": "guard|branch|replace_step|noop", '
        '"add_pre_facts": [{"rel": str, "args": [str]}], "add_neg_pre_facts": [{"rel": str, "args": [str]}], '
        '"replacement_step_action": {"op": str, "args": [[k, v]]} | null, '
        '"replacement_expected_diff": {"added": [...], "removed": [...]} | null, "note": str}.'
    )

    def __init__(self, transport: HTTPModelTransport, *, model_id: str | None = None, allowed_ops: tuple[str, ...] = ()) -> None:
        self._transport = transport
        self.model_id = str(model_id or transport.model)
        self._default_allowed_ops = frozenset(allowed_ops) if allowed_ops else None
        self.api_calls = self.prompt_tokens = self.completion_tokens = self.total_tokens = self.rejected_proposals = 0
        self.latency_ms = 0.0
        self.last_http_status = 200
        self.last_error = ""

    def usage_summary(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id, "dialect": self._transport.dialect, "api_calls": self.api_calls,
            "prompt_tokens": self.prompt_tokens, "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens, "rejected_proposals": self.rejected_proposals, "latency_ms": round(self.latency_ms, 3),
        }

    def _call(self, sys_p: str, payload: dict[str, Any]) -> dict[str, Any] | None:
        try:
            txt, pt, ct, tt, dt = self._transport.complete(sys_p, json.dumps(payload, sort_keys=True, separators=(",", ":")))
            self.last_http_status, self.last_error = 200, ""
        except Exception as exc:
            self.api_calls += 1; self.rejected_proposals += 1
            msg = str(exc)
            if self._transport.api_key:
                msg = msg.replace(self._transport.api_key, "[REDACTED]")
            m = re.match(r"HTTP (\d+):", msg)
            self.last_http_status, self.last_error = (int(m.group(1)) if m else 0), msg[:300]
            return None
        self.api_calls += 1; self.prompt_tokens += pt; self.completion_tokens += ct; self.total_tokens += tt; self.latency_ms += dt
        parsed = extract_json_object(txt)
        if parsed is None:
            self.rejected_proposals += 1
        return parsed

    def propose_action(self, state: SymbolicState, goal: GoalSpec, allowed_ops: tuple[str, ...]) -> ActionCall | None:
        obj = self._call(self._SYS_ACTION, {"state": state.to_dict(), "goal": goal.to_dict(), "allowed_ops": sorted(allowed_ops)})
        if obj is None:
            return None
        act = _validate_action(obj, frozenset(allowed_ops))
        if act is None:
            self.rejected_proposals += 1
        return act

    def propose_patch(self, packet: ContradictionPacket) -> PatchProposal | None:
        pass_u = {f for ps in packet.passing_contexts for f in ps.facts}
        fail_s = set(packet.failing_state.facts)
        payload: dict[str, Any] = {
            "action": packet.action.to_dict(), "expected_diff": packet.expected_diff.to_dict(), "observed_diff": packet.observed_diff.to_dict(),
            "failing_only": [f.to_dict() for f in sorted((f for f in fail_s if f not in pass_u), key=lambda f: f.sort_key())],
            "passing_only": [f.to_dict() for f in sorted((f for f in pass_u if f not in fail_s), key=lambda f: f.sort_key())],
        }
        if self._default_allowed_ops is not None:
            payload["allowed_ops"] = sorted(self._default_allowed_ops)
        obj = self._call(self._SYS_PATCH, payload)
        if obj is None:
            return None
        patch = _validate_patch(obj, self._default_allowed_ops)
        if patch is None:
            self.rejected_proposals += 1
        return patch

    def propose_goals(self, raw_obs: Any) -> tuple[GoalSpec, ...]:
        del raw_obs; return ()

    def score_state(self, raw_obs: Any, goal: GoalSpec) -> float | None:
        del raw_obs, goal; return None


class LLMProposer:
    """Backwards-compatible wrapper over any text-generation callable with strict JSON validation."""

    def __init__(self, client: Callable[[str], str], model_id: str = "llm-stub") -> None:
        self._client, self.model_id, self.rejected_proposals = client, str(model_id), 0

    def propose_action(self, state: SymbolicState, goal: GoalSpec, allowed_ops: tuple[str, ...]) -> ActionCall | None:
        obj = extract_json_object(self._client(json.dumps({"mode": "action", "state": state.to_dict(), "goal": goal.to_dict(), "ops": list(allowed_ops)}, sort_keys=True)) or "")
        act = _validate_action(obj, frozenset(allowed_ops)) if obj is not None else None
        if act is None:
            self.rejected_proposals += 1
        return act

    def propose_patch(self, packet: ContradictionPacket) -> PatchProposal | None:
        obj = extract_json_object(self._client(json.dumps({"mode": "patch", "packet": packet.to_dict()}, sort_keys=True)) or "")
        patch = _validate_patch(obj, None) if obj is not None else None
        if patch is None:
            self.rejected_proposals += 1
        return patch

    def propose_goals(self, raw_obs: Any) -> tuple[GoalSpec, ...]:
        del raw_obs; return ()

    def score_state(self, raw_obs: Any, goal: GoalSpec) -> float | None:
        del raw_obs, goal; return None
