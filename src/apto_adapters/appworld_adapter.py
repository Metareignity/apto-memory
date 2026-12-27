"""Stdlib-only AppWorld StateAdapter with zero-leak slot lifting, progressive docs & coercion.

Lazily imports `appworld` ONLY when connecting to a live AppWorld task so this module
imports cleanly in a pure-stdlib Python environment with zero external dependencies.
"""

from __future__ import annotations

import hashlib, json, random, re
from typing import Any, Protocol, runtime_checkable

from src.apto_memory.schema import ActionCall, Fact, GoalSpec, SymbolicState

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_JSON_MARKER = "__APTO_JSON__"
_SLOT_RE = re.compile(
    r"(?P<Q>'[^']+'|\"[^\"]+\")|(?P<EMAIL>[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,})"
    r"|(?P<DATE>\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}/\d{1,2}/\d{2,4}\b)|(?P<CUR>[$€£]\d+(?:[.,]\d+)?)"
    r"|(?P<HANDLE>@[A-Za-z0-9_]+)|(?P<NUM>\b\d+(?:\.\d+)?\b)|(?P<ENT>(?<!^)(?<!\. )(?<!\? )\b[A-Z][a-z]{2,}\b)"
)


def extract_instruction_slots(instruction: str) -> tuple[str, tuple[tuple[str, str], ...]]:
    """Deterministically normalize instruction into (template_digest, ((slot_0, val), ...))."""
    counts: dict[str, int] = {}
    slots: list[tuple[str, str]] = []

    def _repl(m: re.Match[str]) -> str:
        kind, raw = (m.lastgroup or "TOK"), m.group(0)
        val = raw[1:-1] if kind == "Q" else raw
        idx = counts.get(kind, 0); counts[kind] = idx + 1
        slots.append((f"slot_{len(slots)}", val))
        return f"<{kind}{idx}>"

    norm = re.sub(r"\s+", " ", _SLOT_RE.sub(_repl, instruction or "")).strip().lower()
    return hashlib.blake2b(norm.encode("utf-8"), digest_size=8).hexdigest(), tuple(slots)


def _param_type(p: Any) -> str:
    if isinstance(p, dict):
        t = p.get("type") or (p.get("schema") or {}).get("type") if isinstance(p.get("schema"), dict) else p.get("type")
        return str(t).lower() if t else ""
    return ""


def coerce_api_kwargs(kwargs: dict[str, Any], param_types: dict[str, str] | None = None) -> dict[str, Any]:
    """Coerce string kwargs to schema-declared int/float/bool/list/dict while keeping strings intact."""
    ptypes = param_types or {}
    out: dict[str, Any] = {}
    for k in sorted(kwargs):
        v = kwargs[k]
        t = str(ptypes.get(k, "")).lower()
        if not isinstance(v, str):
            out[str(k)] = v
            continue
        vs = v.strip()
        try:
            if t in ("integer", "int"): out[str(k)] = int(vs)
            elif t in ("number", "float"): out[str(k)] = float(vs)
            elif t in ("boolean", "bool") and vs.lower() in ("true", "false"): out[str(k)] = (vs.lower() == "true")
            elif t in ("array", "list"): pv = json.loads(vs); out[str(k)] = pv if isinstance(pv, list) else v
            elif t in ("object", "dict"): pv = json.loads(vs); out[str(k)] = pv if isinstance(pv, dict) else v
            else: out[str(k)] = v
        except ValueError:
            out[str(k)] = v
    return out


def _extract_doc_hints(obj: Any, valid_apps: set[str] | frozenset[str] | dict[str, Any]) -> tuple[set[str], dict[str, str], dict[str, dict[str, str]]]:
    """Recursively discover app names, endpoint signatures, and parameter types from api_docs JSON."""
    apps: set[str] = set()
    sigs: dict[str, str] = {}
    ptypes: dict[str, dict[str, str]] = {}

    def _walk(node: Any) -> None:
        if isinstance(node, dict):
            an, ep = node.get("app_name"), (node.get("api_name") or node.get("name"))
            if isinstance(an, str) and an in valid_apps:
                apps.add(an)
                if isinstance(ep, str) and ep:
                    pr = node.get("parameters")
                    pn: list[str] = []
                    pm: dict[str, str] = {}
                    if isinstance(pr, list):
                        for p in pr:
                            if isinstance(p, dict) and p.get("name"):
                                nm = str(p["name"]); tp = _param_type(p)
                                d = " ".join(str(p.get("description", "")).split()).rstrip(".")[:40]
                                pn.append(nm + (f": {tp}" if tp else "") + (f" [{d}]" if d else ""))
                                if tp: pm[nm] = tp
                    elif isinstance(pr, dict):
                        for nm in sorted(pr):
                            tp = _param_type(pr[nm])
                            d = " ".join(str(pr[nm].get("description", "")).split()).rstrip(".")[:40] if isinstance(pr[nm], dict) else ""
                            pn.append(str(nm) + (f": {tp}" if tp else "") + (f" [{d}]" if d else ""))
                            if tp: pm[str(nm)] = tp
                    sigs[f"{an}__{ep}"] = f"{an}__{ep}({', '.join(pn[:6])})"
                    if pm: ptypes[f"{an}__{ep}"] = pm
            for v in node.values():
                if isinstance(v, (dict, list)): _walk(v)
        elif isinstance(node, list):
            for item in node:
                if isinstance(item, (dict, list)): _walk(item)

    _walk(obj)
    return apps, sigs, ptypes


def _format_response_snippet(op: str, resp: Any) -> str:
    """Format doc responses without truncating app lists; keep app responses compact up to 900 chars."""
    if op == "api_docs__show_app_descriptions":
        items = resp.get("result") if isinstance(resp, dict) else resp
        if isinstance(resp, dict) and isinstance(resp.get("apps"), dict):
            return "\n".join(f"{k}: {str(v)[:75]}" for k, v in sorted(resp["apps"].items()))
        if isinstance(items, list) and (lines := [f"{e.get('name', e.get('app_name', '?'))}: {str(e.get('description', ''))[:75]}" for e in items if isinstance(e, dict)]):
            return "\n".join(lines)
    if op in ("api_docs__show_api_descriptions", "api_docs__search_api_docs"):
        items = (resp.get("results") or resp.get("result")) if isinstance(resp, dict) else resp
        if isinstance(items, list):
            lines: list[str] = []
            for e in items[:24]:
                if not isinstance(e, dict):
                    continue
                an, ep = e.get("app_name", ""), e.get("api_name", e.get("name", ""))
                pr = e.get("parameters")
                pn = [str(p["name"]) for p in pr if isinstance(p, dict) and p.get("name")] if isinstance(pr, list) else (sorted(map(str, pr)) if isinstance(pr, dict) else [])
                desc = str(e.get("description", "")).replace("\n", " ")[:90]
                lines.append(f"{an}__{ep}({', '.join(pn[:6])})" + (f": {desc}" if desc else ""))
            if lines:
                return "\n".join(lines)[:1800]
    limit = 1200 if op == "api_docs__show_api_doc" else 900
    return json.dumps(resp, sort_keys=True, default=str)[:limit]


@runtime_checkable
class AppWorldExecutor(Protocol):
    """Uniform API execution backend for live AppWorld or deterministic offline mock."""

    def list_apis(self) -> dict[str, tuple[str, ...]]: ...
    def call_api(self, app: str, endpoint: str, kwargs: dict[str, Any]) -> dict[str, Any]: ...
    def evaluate(self) -> tuple[bool, dict[str, Any]]: ...
    def task_metadata(self) -> dict[str, Any]: ...


def _flatten_json(obj: Any, prefix: str = "", *, depth: int = 0, max_depth: int = 2, max_items: int = 8) -> list[tuple[str, str]]:
    """Bounded deterministic JSON flattener (sorted keys, no randomized digests)."""
    out: list[tuple[str, str]] = []
    if isinstance(obj, dict) and depth < max_depth:
        for k in sorted(obj):
            if len(out) >= max_items:
                break
            kp = f"{prefix}.{k}" if prefix else str(k)
            out.extend(_flatten_json(obj[k], kp, depth=depth + 1, max_depth=max_depth, max_items=max_items - len(out)))
    elif isinstance(obj, list) and depth < max_depth:
        for idx, item in enumerate(obj[:max_items]):
            if len(out) >= max_items:
                break
            kp = f"{prefix}[{idx}]" if prefix else f"[{idx}]"
            out.extend(_flatten_json(item, kp, depth=depth + 1, max_depth=max_depth, max_items=max_items - len(out)))
    elif obj is not None:
        val = "true" if obj is True else ("false" if obj is False else str(obj))
        if prefix and len(val) <= 128:
            out.append((prefix, val))
    return out[:max_items]


class LiveAppWorldExecutor:
    """Lazy wrapper around a live `appworld.AppWorld` runtime instance."""

    is_live: bool = True

    def __init__(self, world: Any, params: dict[str, str] | None = None) -> None:
        self.world = world
        self._params = {str(k): str(v) for k, v in (params or {}).items()}
        self._apis_cache: dict[str, tuple[str, ...]] | None = None
        self._param_types: dict[str, dict[str, str]] = {}

    def register_param_types(self, op: str, types_map: dict[str, str]) -> None:
        self._param_types.setdefault(op, {}).update(types_map)

    @classmethod
    def from_task(cls, task_id: str, experiment_name: str = "apto_pilot", root: str | None = None, **kwargs: Any) -> "LiveAppWorldExecutor":
        import os
        if root is not None:
            os.environ["APPWORLD_ROOT"] = str(root)
        from appworld import AppWorld
        extra: dict[str, Any] = {"task_id": task_id, "experiment_name": experiment_name, **kwargs}
        if os.name == "nt" and "timeout_seconds" not in extra:
            extra["timeout_seconds"] = None
        return cls(AppWorld(**extra))

    def list_apis(self) -> dict[str, tuple[str, ...]]:
        if self._apis_cache is not None:
            return self._apis_cache
        docs = getattr(getattr(self.world, "task", None), "api_docs", None)
        self._apis_cache = {str(a): tuple(sorted(str(ep) for ep in docs[a])) for a in sorted(docs) if isinstance(docs[a], dict)} if isinstance(docs, dict) else {}
        return self._apis_cache

    def call_api(self, app: str, endpoint: str, kwargs: dict[str, Any]) -> dict[str, Any]:
        if not (_IDENT_RE.match(app) and _IDENT_RE.match(endpoint)):
            return {"error": "invalid_api_identifier"}
        coerced = coerce_api_kwargs(kwargs, self._param_types.get(f"{app}__{endpoint}"))
        payload_s = json.dumps(json.dumps(coerced, sort_keys=True))
        code = f"import json\n_res = apis.{app}.{endpoint}(**json.loads({payload_s}))\nprint({json.dumps(_JSON_MARKER)} + json.dumps(_res, default=str, sort_keys=True))\n"
        raw_out = str(self.world.execute(code) or "")
        for line in reversed(raw_out.splitlines()):
            if line.startswith(_JSON_MARKER):
                parsed = json.loads(line[len(_JSON_MARKER) :])
                return parsed if isinstance(parsed, dict) else {"result": parsed}
        return {"error": "execution_error", "detail": raw_out.rstrip()[-350:]}

    def evaluate(self) -> tuple[bool, dict[str, Any]]:
        ev = self.world.evaluate()
        passed = bool(ev.success) if hasattr(ev, "success") else bool((nt := int(getattr(ev, "num_tests", getattr(ev, "total_count", 0)) or 0)) > 0 and int(getattr(ev, "pass_count", 0) or 0) == nt)
        return passed, (ev.to_dict() if hasattr(ev, "to_dict") else {"raw": str(ev)[:200]})

    def task_metadata(self) -> dict[str, Any]:
        task = getattr(self.world, "task", None)
        sup_raw = getattr(task, "supervisor", None)
        sup = {k: str(v) for k in ("first_name", "last_name", "email", "phone_number") if sup_raw is not None and (v := (sup_raw.get(k) if isinstance(sup_raw, dict) else getattr(sup_raw, k, None)))}
        meta: dict[str, Any] = {"task_id": str(getattr(task, "task_id", "")), "instruction": str(getattr(task, "instruction", "")), "params": dict(self._params)}
        if sup:
            meta["supervisor"] = sup
        if (dt := getattr(task, "datetime", None)) is not None:
            meta["datetime"] = str(dt)
        return meta


class MockAppWorldExecutor:
    """Offline multi-app API sandbox returning fresh dynamic runtime IDs per variant."""

    is_live: bool = False
    _APIS: dict[str, tuple[str, ...]] = {
        "amazon": ("find_item", "place_order"), "api_docs": ("search_api_docs", "show_api_descriptions", "show_api_doc", "show_app_descriptions"),
        "auth": ("elevate", "login"), "gmail": ("send_receipt",), "orders": ("list", "refund"),
        "spotify": ("like_track", "search_track"), "supervisor": ("complete_task", "show_account_passwords", "show_profile"),
        "venmo": ("dispute", "get_balance", "list_txns", "pay"),
    }

    def __init__(
        self, scenario_id: str, variant_idx: int, params: dict[str, str], *,
        drift_active: bool = False, p_noise: float = 0.0, seed: int = 0, instruction: str = "", task_id: str = "",
    ) -> None:
        self.scenario_id, self.variant_idx = str(scenario_id), int(variant_idx)
        self.params = {str(k): str(v) for k, v in sorted(params.items())}
        self.instruction, self.task_id = str(instruction), str(task_id or f"{self.scenario_id}_{self.variant_idx}")
        self.drift_active, self.p_noise = bool(drift_active), float(p_noise)
        self._rng, self._flake_used = random.Random(int(seed) * 131 + self.variant_idx * 17), set()
        tag = f"{self.params.get('user', 'u')}{self.variant_idx}"
        self._tok, self._order_id, self._txn_id, self._track_id, self._item_id = f"tok_{tag}", f"ord_{tag}", f"txn_{tag}", f"trk_{tag}", f"itm_{tag}"
        self._elevated = self._goal_done = False
        self._done_steps: list[str] = []

    def list_apis(self) -> dict[str, tuple[str, ...]]:
        return dict(self._APIS)

    def _fail_once_noise(self, op: str) -> dict[str, Any] | None:
        if self.p_noise > 0.0 and op not in self._flake_used and self._rng.random() < self.p_noise:
            self._flake_used.add(op); return {"error": "503_retry"}
        return None

    def call_api(self, app: str, endpoint: str, kwargs: dict[str, Any]) -> dict[str, Any]:
        op = f"{app}__{endpoint}"
        if op in self._APIS.get(app, ()) and (ns := self._fail_once_noise(op)) is not None:
            return ns
        if op == "api_docs__show_app_descriptions":
            return {"apps": {k: f"{k} app description for offline testing" for k in sorted(self._APIS)}}
        if op == "api_docs__show_api_descriptions":
            nm = str(kwargs.get("app_name", ""))
            return {"result": [{"app_name": nm, "api_name": ep, "description": f"call {ep}", "parameters": [{"name": "access_token", "type": "string"}]} for ep in self._APIS.get(nm, ())]} if nm in self._APIS else {"error": "404_app"}
        if op == "api_docs__show_api_doc":
            return {"doc": f"{kwargs.get('app_name')}.{kwargs.get('api_name')}"}
        if op == "api_docs__search_api_docs":
            q = str(kwargs.get("query", "")).lower()
            hits = [{"app_name": a, "api_name": ep, "description": f"search hit {ep}", "parameters": [{"name": "access_token", "type": "string"}]} for a in sorted(self._APIS) if a in q or any(ep in q for ep in self._APIS[a]) for ep in self._APIS[a]]
            return {"results": hits[:8]}
        if op == "supervisor__complete_task":
            self._done_steps.append(op); self._goal_done = True; return {"status": "completed"}
        if op == "supervisor__show_profile": return {"email": self.params.get("email", "")}
        if op == "supervisor__show_account_passwords": return {"passwords": "mock"}
        if op == "auth__login":
            if kwargs.get("email") == self.params.get("email"): self._done_steps.append(op); return {"access_token": self._tok}
            return {"error": "401_bad_email"}
        if kwargs.get("access_token") != self._tok: return {"error": "401_bad_token"}
        if op == "auth__elevate": self._elevated = True; self._done_steps.append(op); return {"scope": "admin"}
        simple = {
            "orders__list": (None, None, {"order_id": self._order_id}), "venmo__get_balance": (None, None, {"account_id": self._txn_id}),
            "venmo__list_txns": (None, None, {"txn_id": self._txn_id}), "spotify__search_track": (None, None, {"track_id": self._track_id}),
            "amazon__find_item": (None, None, {"item_id": self._item_id}), "venmo__pay": ("account_id", self._txn_id, {"pay_status": "sent"}),
            "venmo__dispute": ("txn_id", self._txn_id, {"dispute_status": "opened"}), "spotify__like_track": ("track_id", self._track_id, {"like_status": "saved"}),
            "amazon__place_order": ("item_id", self._item_id, {"order_status": "placed"}),
        }
        if op == "orders__refund":
            if self.drift_active and self.params.get("tier") == "enterprise" and not self._elevated:
                return {"error": "403_elevate_required"}
            if kwargs.get("order_id") != self._order_id:
                return {"error": "404_order"}
            self._done_steps.append(op); return {"refund_status": "done"}
        if op == "gmail__send_receipt":
            self._done_steps.append(op); self._goal_done = True; return {"status": "sent"}
        if op in simple:
            req_k, req_v, resp = simple[op]
            if req_k is not None and kwargs.get(req_k) != req_v:
                return {"error": f"404_{req_k}"}
            self._done_steps.append(op); return resp
        return {"error": "404_endpoint"}

    def evaluate(self) -> tuple[bool, dict[str, Any]]:
        need = {"refund_order": "orders__refund", "venmo_split": "venmo__pay", "spotify_share": "spotify__like_track", "amazon_reorder": "amazon__place_order", "dispute_charge": "venmo__dispute"}.get(self.scenario_id, "")
        return (self._goal_done and (need in self._done_steps if need else True)), {"scenario_id": self.scenario_id, "steps_done": list(self._done_steps)}

    def task_metadata(self) -> dict[str, Any]:
        meta: dict[str, Any] = {"task_id": self.task_id, "params": dict(self.params)}
        meta.update({"instruction": self.instruction} if self.instruction else {"scenario_id": self.scenario_id, "variant_idx": self.variant_idx})
        return meta


class AppWorldAdapter:
    """StateAdapter projecting zero-leak instruction slots, progressive api_docs & API returns."""

    def __init__(
        self, executor: AppWorldExecutor, *, max_depth: int = 2, max_items: int = 8,
        progressive_docs: bool | None = None, starter_apps: tuple[str, ...] = ("api_docs", "supervisor"),
    ) -> None:
        self.executor, self.max_depth, self.max_items = executor, int(max_depth), int(max_items)
        self.is_live = bool(getattr(executor, "is_live", False))
        self.progressive_docs = self.is_live if progressive_docs is None else bool(progressive_docs)
        meta = executor.task_metadata()
        self.task_id, self.instruction = str(meta.get("task_id", "")), str(meta.get("instruction", ""))
        self._all_apis_map = executor.list_apis()
        self._all_allowed = frozenset(f"{app}__{ep}" for app, eps in self._all_apis_map.items() for ep in eps)
        self._unlocked_apps: set[str] = set(starter_apps) if self.progressive_docs else set(self._all_apis_map)
        self.endpoint_sigs: dict[str, str] = {}
        self.param_types: dict[str, dict[str, str]] = {}
        self.session_vars: dict[str, Any] = {}
        self.supervisor_info: dict[str, str] = dict(meta.get("supervisor") or {})
        self.task_datetime = str(meta.get("datetime", ""))
        self.api_calls = 0
        self.executed_ops: list[str] = []
        self.op_statuses: list[tuple[str, str]] = []
        self._history: list[dict[str, Any]] = []
        self._ret_facts: set[Fact] = set()
        self._base_facts: set[Fact] = set()
        self._completed_called = self._non_doc_called = False
        self.use_instruction_mode = self.is_live or bool(self.instruction)
        if self.use_instruction_mode:
            tmpl_digest, slots = extract_instruction_slots(self.instruction)
            self.template_digest, self.scenario_id = tmpl_digest, ""
            self._base_facts.add(Fact("instr_template", (tmpl_digest,)))
            self._base_facts.update(Fact("task_param", (sk, sv)) for sk, sv in slots)
            self.goal = GoalSpec((Fact("instr_template", (tmpl_digest,)), Fact("ret_ok", ("supervisor__complete_task",))), goal_id=f"aw_{tmpl_digest}")
        else:
            self.template_digest, self.scenario_id = "", str(meta.get("scenario_id", ""))
            if self.scenario_id: self._base_facts.add(Fact("task_intent", (self.scenario_id,)))
            self._base_facts.update(Fact("task_param", (str(k), str(v))) for k, v in sorted((meta.get("params") or {}).items()))
            g_facts = (Fact("ret_ok", ("gmail__send_receipt",)), Fact("task_intent", (self.scenario_id,))) if self.scenario_id else (Fact("ret_ok", ("gmail__send_receipt",)),)
            self.goal = GoalSpec(g_facts, goal_id=f"aw_{self.scenario_id}")

    def prompt_context(self) -> dict[str, Any]:
        sup = " ".join(f"{k}={self.supervisor_info[k]}" for k in ("first_name", "last_name", "email", "phone_number") if k in self.supervisor_info)
        hdr = "\n".join(ln for ln in (f"supervisor: {sup}" if sup else "", f"datetime: {self.task_datetime}" if self.task_datetime else "") if ln)
        non_doc = [self.endpoint_sigs[k] for k in sorted(self.endpoint_sigs) if k.split("__", 1)[0] in self._unlocked_apps and not k.startswith("api_docs__")]
        return {
            "instruction": self.instruction, "task_header": hdr, "unlocked_apps": sorted(self._unlocked_apps),
            "unlocked_signatures": non_doc[:24], "session_vars": dict(sorted(self.session_vars.items())),
            "recent_history": list(self._history),
            "note": "Complete EVERY requirement in the instruction using real app APIs first; call supervisor__complete_task ONLY once as your final action. Do NOT repeat an identical call that already succeeded above.",
        }

    def _pin_session_vars(self, op: str, app: str, resp: Any) -> None:
        if op == "supervisor__show_account_passwords":
            src = resp.get("result") if isinstance(resp, dict) and isinstance(resp.get("result"), list) else resp
            if isinstance(src, list):
                pws = {str(e["account_name"]): str(e["password"]) for e in src if isinstance(e, dict) and e.get("account_name") and "password" in e}
                if pws:
                    self.session_vars["account_passwords"] = dict(sorted(pws.items()))
        elif isinstance(resp, dict) and resp.get("access_token"):
            self.session_vars[f"{app}.access_token"] = str(resp["access_token"])
        # Bound serialized session_vars <= 700 chars deterministically.
        while self.session_vars and len(json.dumps(self.session_vars, sort_keys=True)) > 700:
            drop_k = next((k for k in sorted(self.session_vars) if k != "account_passwords"), None)
            if drop_k is not None:
                self.session_vars.pop(drop_k, None); continue
            pw_map = dict(self.session_vars["account_passwords"])
            if not pw_map: self.session_vars.pop("account_passwords", None)
            else: pw_map.pop(sorted(pw_map)[-1]); self.session_vars["account_passwords"] = pw_map

    def observe(self, raw_obs: Any = None) -> SymbolicState:
        del raw_obs; return SymbolicState(tuple(self._base_facts | self._ret_facts))

    def current_obs(self) -> SymbolicState:
        return self.observe()

    def allowed_ops(self, raw_obs: Any = None) -> tuple[str, ...]:
        del raw_obs
        if self._completed_called:
            return ()
        ops = [f"{app}__{ep}" for app in self._unlocked_apps for ep in self._all_apis_map.get(app, ())]
        if (self.is_live or self.progressive_docs) and not self._non_doc_called:
            ops = [o for o in ops if o != "supervisor__complete_task"]
        return tuple(sorted(ops))

    def is_goal_met(self, raw_obs: Any, goal: GoalSpec) -> bool:
        if not goal.is_satisfied(self.observe(raw_obs)):
            return False
        return bool(self.executor.evaluate()[0]) if (self.is_live and Fact("ret_ok", ("supervisor__complete_task",)) in goal.required_facts) else True

    def verify(self) -> tuple[bool, dict[str, Any]]:
        return self.executor.evaluate()

    def step(self, action: ActionCall) -> SymbolicState:
        if action.op not in self._all_allowed or "__" not in action.op:
            self._ret_facts.add(Fact("ret_err", (action.op, "disallowed_op")))
            return self.observe()
        app, ep = action.op.split("__", 1)
        kwargs = action.arg_map()
        if action.op == "supervisor__complete_task":
            self._completed_called = True
        elif app != "api_docs":
            self._non_doc_called = True
        self.api_calls += 1; self.executed_ops.append(action.op)
        resp = self.executor.call_api(app, ep, kwargs)
        is_err = isinstance(resp, dict) and "error" in resp
        doc_snip = ""
        if action.op in ("api_docs__search_api_docs", "api_docs__show_api_descriptions", "api_docs__show_api_doc"):
            found_apps, found_sigs, found_types = _extract_doc_hints(resp, self._all_apis_map)
            if (target_app := str(kwargs.get("app_name", ""))) in self._all_apis_map:
                found_apps.add(target_app)
            self._unlocked_apps.update(found_apps)
            self.endpoint_sigs.update(found_sigs)
            for op_k, tmap in found_types.items():
                self.param_types.setdefault(op_k, {}).update(tmap)
                if hasattr(self.executor, "register_param_types"):
                    self.executor.register_param_types(op_k, tmap)  # type: ignore[attr-defined]
            if not is_err:
                doc_snip = f"ok: unlocked {sorted(found_apps)}, cached {len(found_sigs)} sigs"[:160]
        if not is_err:
            self._pin_session_vars(action.op, app, resp)
        status = "err" if is_err else "ok"
        self.op_statuses.append((action.op, status))
        self._history.append({"step": self.api_calls, "op": action.op, "args": dict(sorted(kwargs.items())), "status": status, "resp": doc_snip or _format_response_snippet(action.op, resp)})
        if len(self._history) > 6:
            self._history = self._history[-6:]
        if is_err:
            self._ret_facts.add(Fact("ret_err", (action.op, str(resp["error"]))))
            return self.observe()
        self._ret_facts = {f for f in self._ret_facts if not (f.rel == "ret_err" and f.args[:1] == (action.op,))}
        self._ret_facts.add(Fact("ret_ok", (action.op,)))
        self._ret_facts.update(Fact("ret", (action.op, fp, val)) for fp, val in _flatten_json(resp, max_depth=self.max_depth, max_items=self.max_items))
        return self.observe()
