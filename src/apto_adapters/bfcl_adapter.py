"""Pure-stdlib-at-import BFCL V4 multi-turn adapter, macro bridge, and mock/live executors.

Zero `bfcl_eval` imports at module load time (lazy-imported only inside live helpers).
Zero built-in digest randomization, zero entry-ID or ground-truth leakage.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
import json
from pathlib import Path
import re
from typing import Any

from src.apto_memory.compiler import MacroSkill, SkillCompiler, SkillStep
from src.apto_memory.runtime import AptoRuntime
from src.apto_memory.schema import (
    ActionCall, ContradictionPacket, Fact, GoalSpec, PatchProposal,
    SymbolicState, is_var, substitute_action, substitute_diff, substitute_facts,
)
from src.apto_memory.store import SkillStore

_ERR_PFX = ("error", "traceback", "exception", "failed:")
_MAX_STR, _MAX_COLL, _MAX_MACROS, _MAX_MACRO_STEPS, _MACRO_PFX = 48, 8, 3, 4, "macro__"


def _is_inspection_probe(op: str, items: tuple[tuple[str, str], ...], mutated: bool) -> bool:
    if mutated: return False
    if op.startswith("show_") or op.endswith("_status"): return True
    return all(v.lower() in ("true", "false", ".", "") for _, v in items)


def _scalar_ret_consumed(raw_ret: str, next_items: tuple[tuple[str, str], ...]) -> bool:
    if not raw_ret or not next_items: return False
    nvals = {str(v) for _, v in next_items if str(v) and str(v).lower() not in ("true", "false", "none", ".")}
    if not nvals: return False
    parsed = _parse_obj(raw_ret)
    if isinstance(parsed, dict):
        return any(str(v) in nvals for v in parsed.values() if isinstance(v, (str, int, float)) and not isinstance(v, bool))
    return isinstance(parsed, str) and parsed.strip() in nvals


def trim_exploratory_probes(
    steps: list[tuple[str, dict[str, Any]]], *,
    mutated: list[bool] | None = None, returns: list[str] | None = None,
) -> tuple[list[tuple[str, tuple[tuple[str, str], ...]]], bool]:
    """Strip leading/trailing read-only state-inspection probes that neither mutate nor pass a scalar ID."""
    norm = [(op, tuple((k, str(v)) for k, v in sorted(kw.items()))) for op, kw in steps]
    mut = list(mutated) if mutated is not None else [True] * len(norm)
    rets = list(returns) if returns is not None else [""] * len(norm)
    lo, hi = 0, len(norm)
    while lo < hi and _is_inspection_probe(norm[lo][0], norm[lo][1], mut[lo]):
        if lo + 1 < hi and _scalar_ret_consumed(rets[lo], norm[lo + 1][1]): break
        lo += 1
    while hi > lo and _is_inspection_probe(norm[hi - 1][0], norm[hi - 1][1], mut[hi - 1]):
        hi -= 1
    return norm[lo:hi], any(mut[lo:hi])


def _clip(v: Any) -> str:
    s = str(v); return s if len(s) <= _MAX_STR else s[:_MAX_STR]


def _parse_obj(raw: Any) -> Any:
    if isinstance(raw, (dict, list)): return raw
    txt = str(raw).strip()
    if not txt or txt[0] not in "{[": return txt
    try: return json.loads(txt)
    except ValueError:
        try: return ast.literal_eval(txt)
        except (ValueError, SyntaxError): return txt


def _classify_error(raw: str) -> str | None:
    parsed = _parse_obj(raw)
    low = str(raw).strip().lower()
    has_err_key = isinstance(parsed, dict) and any(str(k).lower() == "error" for k in parsed)
    if not low or (not has_err_key and not (low.startswith(_ERR_PFX) or '"error"' in low or "'error'" in low)):
        return None
    for toks, code in ((("not found", "does not exist", "no such"), "not_found"), (("auth", "login", "logged in", "credential", "permission"), "auth_required"), (("already exists", "duplicate"), "exists"), (("type", "invalid", "missing", "argument", "required"), "invalid_arg")):
        if any(k in low for k in toks): return code
    return "runtime_err"


def coerce_arg_value(raw: Any, schema: dict[str, Any] | None) -> Any:
    """Coerce string/JSON kwargs against official BFCL parameter schema types."""
    if schema is None: return raw
    pt = str(schema.get("type", "string")).lower()
    if raw is None or (isinstance(raw, str) and raw == "None" and str(schema.get("default", "")) == "None"): return None
    if pt == "integer":
        if isinstance(raw, (bool, int)): return int(raw)
        try: return int(str(raw).strip())
        except ValueError:
            fv = float(str(raw).strip()); return int(fv) if fv.is_integer() else int(round(fv))
    if pt in ("number", "float"): return float(raw)
    if pt == "boolean":
        if isinstance(raw, bool): return raw
        low = str(raw).strip().lower()
        if low in ("true", "1", "yes"): return True
        if low in ("false", "0", "no"): return False
        raise ValueError(f"Invalid boolean literal: {raw!r}")
    if pt in ("array", "object", "dict"):
        obj = raw if isinstance(raw, (list, dict)) else _parse_obj(raw)
        if isinstance(obj, (list, dict)): return obj
        raise ValueError(f"Invalid {pt} literal: {raw!r}")
    return str(raw)


def _fmt_lit(v: Any) -> str:
    if v is None: return "None"
    if isinstance(v, bool): return "True" if v else "False"
    if isinstance(v, (int, float)): return repr(v)
    if isinstance(v, list): return "[" + ", ".join(_fmt_lit(x) for x in v) + "]"
    if isinstance(v, tuple):
        inner = ", ".join(_fmt_lit(x) for x in v)
        return f"({inner},)" if len(v) == 1 else f"({inner})"
    if isinstance(v, dict): return "{" + ", ".join(f"{_fmt_lit(k)}: {_fmt_lit(v[k])}" for k in sorted(v, key=str)) + "}"
    return json.dumps(str(v))


def format_bfcl_call(op: str, kwargs: dict[str, Any], schema: dict[str, Any] | None = None) -> str:
    """Format a primitive call into deterministic BFCL Python-call syntax."""
    props = (schema or {}).get("parameters", {}).get("properties", {}) if schema else {}
    return f"{op}(" + ", ".join(f"{k}={_fmt_lit(coerce_arg_value(kwargs[k], props.get(k)))}" for k in sorted(kwargs)) + ")"


def format_tool_signature(doc: dict[str, Any]) -> str:
    pr = doc.get("parameters", {}) or {}
    props, req = pr.get("properties", {}) or {}, set(pr.get("required", []) or ())
    return f"{doc['name']}(" + ", ".join(f"{p}{'' if p in req else '?'}: {(props[p] or {}).get('type', 'any')}" for p in sorted(props)) + ")"


def format_tool_doc(doc: dict[str, Any]) -> dict[str, Any]:
    raw_desc = str(doc.get("description", "")).strip()
    desc = raw_desc.split("Tool description:", 1)[1].strip() if "Tool description:" in raw_desc else raw_desc
    pr = doc.get("parameters", {}) or {}
    props, req = pr.get("properties", {}) or {}, set(pr.get("required", []) or ())
    params = {p: f"({(props[p] or {}).get('type', 'any')}, {'required' if p in req else 'optional'}{(', default=' + str(props[p]['default'])) if 'default' in (props[p] or {}) else ''}) {str((props[p] or {}).get('description', '')).strip()}".strip() for p in sorted(props)}
    return {"name": doc["name"], "description": desc, "params": params}


def to_openai_json_schema(schema: Any) -> Any:
    """Recursively convert BFCL schema types ('dict'->'object', 'float'->'number') to OpenAI JSON Schema."""
    if not isinstance(schema, dict): return schema
    out: dict[str, Any] = {}
    for k in sorted(schema):
        v = schema[k]
        if k == "type" and isinstance(v, str):
            out[k] = {"dict": "object", "float": "number"}.get(v.lower(), v.lower())
        elif k == "properties" and isinstance(v, dict):
            out[k] = {pk: to_openai_json_schema(v[pk]) for pk in sorted(v)}
        elif k == "items":
            out[k] = to_openai_json_schema(v)
        elif k in ("description", "required", "enum"):
            out[k] = list(v) if isinstance(v, (list, tuple)) else v
    return out


def bfcl_doc_to_openai_tool(doc: dict[str, Any]) -> dict[str, Any]:
    """Convert one BFCL multi_turn_func_doc entry into native OpenAI Chat Completions tool schema."""
    raw_desc = str(doc.get("description", "")).strip()
    desc = raw_desc.split("Tool description:", 1)[1].strip() if "Tool description:" in raw_desc else raw_desc
    params = to_openai_json_schema(doc.get("parameters", {"type": "dict", "properties": {}}))
    params.setdefault("type", "object"); params.setdefault("properties", {})
    return {"type": "function", "function": {"name": doc["name"], "description": desc, "parameters": params}}


def project_backend_state(
    instances: dict[str, Any], *, last_op: str = "", last_result: Any = None,
    last_err: str | None = None, include_ret_scalars: bool = True,
) -> SymbolicState:
    """Deterministically project public backend attributes + bounded return fields."""
    facts: list[Fact] = []
    for cn in sorted(instances):
        inst = instances[cn]
        for attr in sorted(vars(inst)):
            if attr.startswith("_"): continue
            val = getattr(inst, attr)
            if isinstance(val, bool): facts.append(Fact(f"st_{cn}", (attr, "true" if val else "false")))
            elif isinstance(val, int): facts.append(Fact(f"st_{cn}", (attr, str(val))))
            elif isinstance(val, float): facts.append(Fact(f"st_{cn}", (attr, f"{val:.4f}")))
            elif isinstance(val, str): facts.append(Fact(f"st_{cn}", (attr, _clip(val))))
            elif isinstance(val, dict):
                facts.append(Fact(f"len_{cn}", (attr, str(len(val)))))
                facts.extend(Fact(f"key_{cn}", (attr, _clip(k))) for k in sorted(val, key=str)[:_MAX_COLL])
            elif isinstance(val, (list, tuple, set)): facts.append(Fact(f"len_{cn}", (attr, str(len(val)))))
            elif hasattr(val, "contents") and isinstance(getattr(val, "contents"), dict):
                facts.append(Fact(f"len_{cn}", (attr, str(len(val.contents)))))
        cd = getattr(inst, "_current_dir", None)
        if cd is not None and hasattr(cd, "name"): facts.append(Fact(f"st_{cn}", ("cwd", _clip(cd.name))))
    if last_op:
        if last_err: facts.append(Fact("ret_err", (last_op, last_err)))
        else:
            facts.append(Fact("ret_ok", (last_op,)))
            parsed = _parse_obj(last_result) if include_ret_scalars else None
            if isinstance(parsed, dict):
                for k in sorted(parsed, key=str)[:_MAX_COLL]:
                    v = parsed[k]
                    if isinstance(v, (bool, int, float, str)):
                        facts.append(Fact("ret", (last_op, _clip(k), ("true" if v else "false") if isinstance(v, bool) else _clip(v))))
    return SymbolicState(tuple(facts))


def _scope_key(classes: tuple[str, ...] | list[str]) -> str:
    return "+".join(sorted(set(classes)))


def _non_ret_facts(state: SymbolicState) -> tuple[Fact, ...]:
    return tuple(f for f in state.facts if not f.rel.startswith("ret"))


def _bool_state_facts(state: SymbolicState) -> tuple[Fact, ...]:
    return tuple(f for f in state.facts if f.rel.startswith("st_") and len(f.args) == 2 and f.args[1] in ("true", "false"))


def load_bfcl_entries(category: str, indices: list[int] | None = None) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]]]:
    from bfcl_eval.utils import load_dataset_entry, load_ground_truth_entry
    ok = {f"{category}_{i}" for i in indices} if indices is not None else None
    es = sorted((e for e in load_dataset_entry(category) if ok is None or e["id"] in ok), key=lambda e: int(e["id"].rsplit("_", 1)[1]))
    return es, {g["id"]: g for g in load_ground_truth_entry(category) if ok is None or g["id"] in ok}


def load_bfcl_func_docs_with_owners(involved_classes: list[str] | tuple[str, ...]) -> tuple[dict[str, dict[str, Any]], dict[str, str]]:
    from bfcl_eval.constants import eval_config
    from bfcl_eval.constants.executable_backend_config import MULTI_TURN_FUNC_DOC_FILE_MAPPING
    docs, owners, root = {}, {}, Path(eval_config.MULTI_TURN_FUNC_DOC_PATH)
    for cn in sorted(set(involved_classes)):
        fn = MULTI_TURN_FUNC_DOC_FILE_MAPPING.get(cn)
        if fn and (p := root / fn).exists():
            for ln in p.read_text(encoding="utf-8").splitlines():
                if ln.strip(): d = json.loads(ln); docs[d["name"]] = d; owners[d["name"]] = cn
    return docs, owners


def load_bfcl_func_docs(involved_classes: list[str] | tuple[str, ...]) -> dict[str, dict[str, Any]]:
    return load_bfcl_func_docs_with_owners(involved_classes)[0]


def score_bfcl_entry(decoded: list[list[list[str]]], gt: list[list[str]], entry: dict[str, Any], category: str, model_name: str) -> dict[str, Any]:
    from bfcl_eval.eval_checker.multi_turn_eval.multi_turn_checker import multi_turn_checker
    return multi_turn_checker(decoded, gt, entry, category, model_name)


@dataclass(slots=True)
class StepOutcome:
    call_str: str
    raw_result: str
    error_code: str | None


class LiveBFCLExecutor:
    """Wraps bfcl_eval's execute_multi_turn_func_call with isolated per-run cleanup."""

    def __init__(self, entry: dict[str, Any], model_tag: str = "apto_exec", *, long_context: bool = False) -> None:
        self.entry, self.entry_id = entry, str(entry["id"])
        self.involved_classes = tuple(entry["involved_classes"])
        self.model_tag, self.long_context, self.instances = re.sub(r"[^a-zA-Z0-9_]", "_", model_tag), bool(long_context), {}
        self.tool_docs, self.op_to_class = load_bfcl_func_docs_with_owners(self.involved_classes)
        self.cleanup(); self._exec([])

    def _keys(self) -> list[str]:
        return [re.sub(r"[-./:]", "_", f"{self.model_tag}_{self.entry_id}_{c}_instance") for c in self.involved_classes]

    def _exec(self, calls: list[str]) -> list[str]:
        from bfcl_eval.eval_checker.multi_turn_eval import multi_turn_utils
        res, self.instances = multi_turn_utils.execute_multi_turn_func_call(
            calls, self.entry.get("initial_config", {}), list(self.involved_classes),
            self.model_tag, self.entry_id, long_context=self.long_context, is_evaL_run=False,
        )
        return res

    def execute_call(self, op: str, kwargs: dict[str, Any]) -> StepOutcome:
        call = format_bfcl_call(op, kwargs, self.tool_docs.get(op))
        res = self._exec([call]); raw = res[0] if res else ""
        return StepOutcome(call, raw, _classify_error(raw))

    def snapshot_state(self, last_op: str = "", last_result: Any = None, last_err: str | None = None) -> SymbolicState:
        return project_backend_state(self.instances, last_op=last_op, last_result=last_result, last_err=last_err)

    def cleanup(self) -> None:
        from bfcl_eval.eval_checker.multi_turn_eval import multi_turn_utils
        for k in self._keys(): multi_turn_utils.__dict__.pop(k, None)


class _MockFS:
    def __init__(self, folders: dict[str, dict[str, str]], cwd: str = "root") -> None:
        self.cwd, self.folders = cwd, {k: dict(v) for k, v in folders.items()}


class _MockTrade:
    def __init__(self, logged_in: bool = False) -> None:
        self.authenticated, self.orders = logged_in, []


MOCK_TOOL_DOCS: dict[str, dict[str, Any]] = {
    "cd": {"name": "cd", "description": "Change current working directory one level at a time.", "parameters": {"type": "dict", "properties": {"folder": {"type": "string", "description": "Single folder name in current directory; no multi-segment path allowed."}}, "required": ["folder"]}},
    "mv": {"name": "mv", "description": "Move a local file or directory to a destination name or folder.", "parameters": {"type": "dict", "properties": {"source": {"type": "string", "description": "Local file name. No path is allowed in source argument when moving within cwd."}, "destination": {"type": "string", "description": "Destination directory or new file name local to cwd; no nested path is allowed."}}, "required": ["source", "destination"]}},
    "wc": {"name": "wc", "description": "Count lines, words, or characters in a file.", "parameters": {"type": "dict", "properties": {"file_name": {"type": "string", "description": "Local file name in current directory."}, "mode": {"type": "string", "description": "l, w, or c.", "default": "l"}}, "required": ["file_name"]}},
    "mkdir": {"name": "mkdir", "description": "Create a new directory in cwd.", "parameters": {"type": "dict", "properties": {"dir_name": {"type": "string", "description": "Directory name without path separators."}}, "required": ["dir_name"]}},
    "pwd": {"name": "pwd", "description": "Return current working directory.", "parameters": {"type": "dict", "properties": {}, "required": []}},
    "ls": {"name": "ls", "description": "List contents of current directory.", "parameters": {"type": "dict", "properties": {"a": {"type": "boolean", "description": "Show hidden entries.", "default": False}}, "required": []}},
    "login": {"name": "login", "description": "Authenticate user session.", "parameters": {"type": "dict", "properties": {"username": {"type": "string", "description": "Account username."}}, "required": ["username"]}},
    "place_order": {"name": "place_order", "description": "Submit a trade order.", "parameters": {"type": "dict", "properties": {"symbol": {"type": "string", "description": "Ticker symbol."}, "amount": {"type": "integer", "description": "Share count."}, "price": {"type": "float", "description": "Limit price."}, "confirm": {"type": "boolean", "description": "Confirm order."}, "tags": {"type": "array", "items": {"type": "string"}, "description": "Optional order tags."}}, "required": ["symbol", "amount", "price", "confirm"]}},
}
_MOCK_OWNERS = {"cd": "GorillaFileSystem", "mv": "GorillaFileSystem", "wc": "GorillaFileSystem", "mkdir": "GorillaFileSystem", "pwd": "GorillaFileSystem", "ls": "GorillaFileSystem", "login": "TradingBot", "place_order": "TradingBot"}


class MockBFCLExecutor:
    """Offline stateful mock simulating GorillaFileSystem + TradingBot for unit & CI tests."""

    def __init__(self, entry_id: str, involved_classes: tuple[str, ...] = ("GorillaFileSystem",), *,
                 folders: dict[str, dict[str, str]] | None = None, logged_in: bool = False,
                 fail_on: dict[tuple[str, str], str] | None = None) -> None:
        self.entry_id, self.involved_classes = entry_id, tuple(involved_classes)
        self.fs = _MockFS(folders or {"root": {}, "docs": {"a.txt": "x\ny\n"}, "archive": {}})
        self.trade = _MockTrade(logged_in=logged_in)
        self.instances = {k: v for k, v in (("GorillaFileSystem", self.fs), ("TradingBot", self.trade)) if k in self.involved_classes}
        self.op_to_class = {k: c for k, c in _MOCK_OWNERS.items() if c in self.involved_classes}
        self.tool_docs = {k: MOCK_TOOL_DOCS[k] for k in self.op_to_class}
        self._fail_on = dict(fail_on or {})

    def execute_call(self, op: str, kwargs: dict[str, Any]) -> StepOutcome:
        doc = self.tool_docs.get(op); props = (doc or {}).get("parameters", {}).get("properties", {})
        cw = {k: coerce_arg_value(v, props.get(k)) for k, v in kwargs.items()}
        cs = format_bfcl_call(op, cw, doc)
        for (fop, fval), msg in sorted(self._fail_on.items()):
            if op == fop and (not fval or fval in str(cw)): return StepOutcome(cs, msg, _classify_error(msg) or "runtime_err")
        if op == "pwd": return StepOutcome(cs, json.dumps({"current_working_directory": self.fs.cwd}), None)
        if op == "ls": return StepOutcome(cs, json.dumps({"current_directory_content": sorted(self.fs.folders.get(self.fs.cwd, {}))}), None)
        if op == "cd":
            tgt = cw["folder"]
            if tgt == "..": self.fs.cwd = "root"
            elif tgt in self.fs.folders: self.fs.cwd = tgt
            else: return StepOutcome(cs, f"Error: Directory '{tgt}' not found.", "not_found")
            return StepOutcome(cs, json.dumps({"current_working_directory": self.fs.cwd}), None)
        if op == "mkdir":
            self.fs.folders.setdefault(cw["dir_name"], {})
            return StepOutcome(cs, json.dumps({"result": f"created {cw['dir_name']}"}), None)
        if op == "mv":
            src, dst, cur = cw["source"], cw["destination"], self.fs.folders.setdefault(self.fs.cwd, {})
            if src not in cur: return StepOutcome(cs, f"Error: File '{src}' not found.", "not_found")
            (self.fs.folders[dst] if dst in self.fs.folders else cur)[src if dst in self.fs.folders else dst] = cur.pop(src)
            return StepOutcome(cs, json.dumps({"result": f"moved {src} to {dst}"}), None)
        if op == "wc":
            fn = cw["file_name"]
            found = self.fs.folders.get(self.fs.cwd, {}).get(fn) or next((fd[fn] for fd in self.fs.folders.values() if fn in fd), None)
            if found is None: return StepOutcome(cs, f"Error: File '{fn}' not found.", "not_found")
            return StepOutcome(cs, json.dumps({"count": max(1, found.count("\n")), "type": "lines"}), None)
        if op == "login":
            self.trade.authenticated = True; return StepOutcome(cs, json.dumps({"status": "logged_in", "user": cw["username"]}), None)
        if op == "place_order":
            if not self.trade.authenticated: return StepOutcome(cs, "Error: authentication required.", "auth_required")
            self.trade.orders.append(dict(cw)); return StepOutcome(cs, json.dumps({"status": "filled", "symbol": cw["symbol"]}), None)
        return StepOutcome(cs, f"Error: Unknown operation '{op}'.", "invalid_arg")

    def snapshot_state(self, last_op: str = "", last_result: Any = None, last_err: str | None = None) -> SymbolicState:
        return project_backend_state(self.instances, last_op=last_op, last_result=last_result, last_err=last_err)

    def cleanup(self) -> None:
        pass


class _SilentPatchProposer:
    model_id = "bfcl-silent-guard"
    def propose_action(self, state: SymbolicState, goal: GoalSpec, allowed_ops: tuple[str, ...]) -> ActionCall | None: del state, goal, allowed_ops; return None
    def propose_patch(self, packet: ContradictionPacket) -> PatchProposal | None: del packet; return PatchProposal(kind="noop")
    def propose_goals(self, raw_obs: Any) -> tuple[GoalSpec, ...]: del raw_obs; return ()
    def score_state(self, raw_obs: Any, goal: GoalSpec) -> float | None: del raw_obs, goal; return None


def _step_state(scope: str, op: str = "", kwargs: dict[str, str] | None = None, err: str | None = None, extra: tuple[Fact, ...] = ()) -> SymbolicState:
    fs: list[Fact] = [Fact("scope", (scope,)), *extra]
    if op:
        fs.append(Fact("ret_err", (op, err)) if err else Fact("ret_ok", (op,)))
        fs.extend(Fact("step_arg", (op, k, str(v))) for k, v in sorted((kwargs or {}).items()))
    return SymbolicState(tuple(fs))


def _skill_vars(sk: MacroSkill) -> list[str]:
    return sorted({v for st in sk.steps for _, v in st.action_schema.args if is_var(v)}, key=lambda x: int(x[2:]) if x[2:].isdigit() else 999)


def macro_param_map(sk: MacroSkill) -> tuple[dict[str, str], dict[str, str]]:
    """Derive deterministic descriptive parameter names from underlying primitive arg keys."""
    v2p: dict[str, str] = {}
    used: set[str] = set()
    for st in sk.steps:
        for k, v in st.action_schema.args:
            if is_var(v) and v not in v2p:
                cand, idx = k, 2
                while cand in used: cand = f"{k}_{idx}"; idx += 1
                v2p[v] = cand; used.add(cand)
    return v2p, {p: v for v, p in v2p.items()}


def _format_macro_summary(sk: MacroSkill) -> str:
    v2p, _ = macro_param_map(sk)
    args = ", ".join(v2p[v] for v in _skill_vars(sk))
    chain = " -> ".join(f"{st.action_schema.op}(" + ", ".join(f"{k}={v2p[v] if is_var(v) else v}" for k, v in st.action_schema.args) + ")" for st in sk.steps)
    return f"{_MACRO_PFX}{sk.skill_id}({args}): runs {chain}"


def macro_to_openai_tool(sk: MacroSkill, tool_docs: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Emit a native OpenAI tool schema with descriptive parameter names & step summary."""
    v2p, _ = macro_param_map(sk)
    props: dict[str, Any] = {}
    for st in sk.steps:
        sp = (tool_docs.get(st.action_schema.op) or {}).get("parameters", {}).get("properties", {})
        for k, v in st.action_schema.args:
            if is_var(v) and v2p[v] not in props:
                base = to_openai_json_schema(sp.get(k, {"type": "string"}))
                base["description"] = f"Maps to {st.action_schema.op}.{k}. {base.get('description', '')}".strip()
                props[v2p[v]] = base
    chain = " -> ".join(f"{st.action_schema.op}(" + ", ".join(f"{k}={v2p[v] if is_var(v) else v}" for k, v in st.action_schema.args) + ")" for st in sk.steps)
    return {"type": "function", "function": {"name": f"{_MACRO_PFX}{sk.skill_id}", "description": f"Verified multi-step macro executing: {chain}. Call ONLY when all steps match the request and current state.", "parameters": {"type": "object", "properties": props, "required": sorted(props)}}}


class BFCLMacroBridge:
    """Compiles clean >=2-step turns scoped to minimal owning classes and gates exposure by state & BetaUtilityGate."""

    def __init__(self, store: SkillStore | None = None, compiler: SkillCompiler | None = None) -> None:
        self.store = store if store is not None else SkillStore()
        self.compiler = compiler if compiler is not None else SkillCompiler()

    def compile_turn(
        self, classes: tuple[str, ...], steps: list[tuple[str, dict[str, Any]]], *,
        op_to_class: dict[str, str] | None = None, any_state_changed: bool = True,
        initial_state: SymbolicState | None = None, step_mutated: list[bool] | None = None,
        step_returns: list[str] | None = None,
    ) -> MacroSkill | None:
        if len(steps) < 2 or not any_state_changed: return None
        norm, trimmed_mut = trim_exploratory_probes(steps, mutated=step_mutated, returns=step_returns)
        if not (2 <= len(norm) <= _MAX_MACRO_STEPS) or not trimmed_mut: return None
        if any(norm[i] == norm[i - 1] for i in range(1, len(norm))) or len(set(norm)) < 2: return None
        owned = sorted({op_to_class[op] for op, _ in norm if op_to_class and op in op_to_class})
        scope = _scope_key(owned or classes)
        extra = tuple(f for f in _bool_state_facts(initial_state) if any(f.rel == f"st_{c}" for c in (owned or classes))) if initial_state else ()
        cur, trace = _step_state(scope, extra=extra), []
        for op, items in norm:
            nxt = _step_state(scope, op=op, kwargs=dict(items), extra=extra)
            trace.append((cur, ActionCall(op, items), nxt)); cur = nxt
        goal = GoalSpec((Fact("scope", (scope,)), Fact("ret_ok", (norm[-1][0],))), goal_id=f"bfcl_{scope}")
        sk = self.compiler.lift_single_trace(trace, goal, origin_model="bfcl-turn")
        pre0 = tuple(sorted({Fact("scope", (scope,)), *extra}, key=lambda f: f.sort_key()))
        s0 = sk.steps[0]
        sk.steps = (SkillStep(pre0, s0.neg_pre_facts, s0.action_schema, s0.expected_diff_schema, s0.outcome_dist, s0.passing_contexts),) + sk.steps[1:]
        return self.store.get(sk.skill_id) or (self.store.put(sk) or sk)

    def applicable_skills(self, classes: tuple[str, ...], *, current_state: SymbolicState | None = None, proposer_cost: float = 10.0, step_cost: float = 1.0) -> list[MacroSkill]:
        avail, present, cs = set(classes), (set(current_state.facts) if current_state is not None else None), []
        for s in self.store.all_skills():
            if not s.steps or not s.gate.should_invoke(min_prob=0.55, proposer_cost=proposer_cost, step_cost=step_cost): continue
            sc = next((f.args[0] for f in s.steps[0].pre_facts if f.rel == "scope" and f.args), "")
            if not sc or not set(sc.split("+")).issubset(avail): continue
            if present is not None:
                if any(f.rel != "scope" and f not in present for f in s.steps[0].pre_facts): continue
                if any(f in present for f in s.steps[0].neg_pre_facts): continue
            cs.append(s)
        cs.sort(key=lambda s: (-s.gate.posterior_mean(), len(s.steps), s.skill_id))
        picked, seen_skel = [], set()
        for s in cs:
            skel = tuple(st.action_schema.op for st in s.steps)
            if skel not in seen_skel:
                seen_skel.add(skel); picked.append(s)
                if len(picked) >= _MAX_MACROS: break
        return picked

    def macro_docs(self, classes: tuple[str, ...], *, current_state: SymbolicState | None = None) -> list[str]:
        return [_format_macro_summary(sk) for sk in self.applicable_skills(classes, current_state=current_state)]

    def macro_ops(self, classes: tuple[str, ...], *, current_state: SymbolicState | None = None) -> tuple[str, ...]:
        return tuple(f"{_MACRO_PFX}{sk.skill_id}" for sk in self.applicable_skills(classes, current_state=current_state))

    def execute_macro(self, executor: LiveBFCLExecutor | MockBFCLExecutor, macro_op: str, kwargs: dict[str, Any]) -> tuple[bool, list[StepOutcome], int, str]:
        sk = self.store.get(macro_op[len(_MACRO_PFX):] if macro_op.startswith(_MACRO_PFX) else macro_op)
        if sk is None: return False, [], 0, "unknown_macro"
        _, p2v = macro_param_map(sk)
        binds: dict[str, str] = {}
        for k, val in kwargs.items():
            if k in p2v: binds[p2v[k]] = str(val)
            elif re.fullmatch(r"v\d+", k): binds[f"${k}"] = str(val)
        rv = _skill_vars(sk)
        if not all(v in binds for v in rv): return False, [], 0, "missing_macro_arg"
        sc_fact = next((f for f in sk.steps[0].pre_facts if f.rel == "scope"), Fact("scope", (_scope_key(executor.involved_classes),)))
        scope = sc_fact.args[0]
        extra = tuple(f for f in sk.steps[0].pre_facts if f.rel != "scope")
        gs = tuple(SkillStep(substitute_facts(s.pre_facts, binds), substitute_facts(s.neg_pre_facts, binds), substitute_action(s.action_schema, binds), substitute_diff(s.expected_diff_schema, binds)) for s in sk.steps)
        gg = GoalSpec(substitute_facts(sk.goal_schema.required_facts, binds), goal_id=sk.goal_schema.goal_id)
        tmp = SkillStore(); tmp.put(MacroSkill(sk.skill_id, sk.level, gg, gs, gate=sk.gate, origin_model=sk.origin_model, melted_count=sk.melted_count))
        outs: list[StepOutcome] = []

        class _Exec:
            def observe(self, raw_obs: Any) -> SymbolicState: return raw_obs if isinstance(raw_obs, SymbolicState) else _step_state(scope, extra=extra)
            def allowed_ops(self, raw_obs: Any) -> tuple[str, ...]: del raw_obs; return ()
            def is_goal_met(self, raw_obs: Any, goal: GoalSpec) -> bool: del raw_obs, goal; return len(outs) == len(gs) and all(o.error_code is None for o in outs)
            def step(self, action: ActionCall) -> SymbolicState:
                o = executor.execute_call(action.op, action.arg_map()); outs.append(o)
                return _step_state(scope, op=action.op, kwargs=action.arg_map(), err=o.error_code, extra=extra)

        res = AptoRuntime(tmp, self.compiler, _SilentPatchProposer(), _Exec(), min_prob=0.55).solve_episode(_step_state(scope, extra=extra), gg, max_steps=len(gs))
        if (upd := tmp.get(sk.skill_id)) is not None: sk.melted_count, sk.gate = upd.melted_count, upd.gate
        self.store.put(sk)
        return res.solved, outs, res.melts, ("ok" if res.solved else "contradiction")


class BFCLAdapter:
    """Unified StateAdapter-compatible facade pairing a BFCL executor, OpenAI schemas, and macro bridge."""

    def __init__(self, executor: LiveBFCLExecutor | MockBFCLExecutor, bridge: BFCLMacroBridge | None = None) -> None:
        self.executor, self.bridge, self.last_op, self.last_result, self.last_err = executor, bridge, "", None, None
        self.turn_history: list[dict[str, Any]] = []
        self._ok_steps: list[tuple[str, dict[str, Any]]] = []
        self._ok_mutated: list[bool] = []
        self._ok_returns: list[str] = []
        self._turn_calls: list[list[str]] = []
        self._turn_had_err = self._turn_state_changed = False
        self._turn_start_state: SymbolicState | None = None

    def reset_turn(self) -> None:
        self._ok_steps, self._ok_mutated, self._ok_returns, self._turn_calls, self.turn_history = [], [], [], [], []
        self._turn_had_err = self._turn_state_changed = False
        self._turn_start_state = self.executor.snapshot_state()

    def observe(self, raw_obs: Any = None) -> SymbolicState:
        return raw_obs if isinstance(raw_obs, SymbolicState) else self.executor.snapshot_state(self.last_op, self.last_result, self.last_err)

    def allowed_ops(self, raw_obs: Any = None) -> tuple[str, ...]:
        del raw_obs; st = self.executor.snapshot_state()
        return tuple(sorted(self.executor.tool_docs) + (list(self.bridge.macro_ops(self.executor.involved_classes, current_state=st)) if self.bridge else []))

    def openai_tools(self) -> list[dict[str, Any]]:
        tools = [bfcl_doc_to_openai_tool(self.executor.tool_docs[k]) for k in sorted(self.executor.tool_docs)]
        if self.bridge:
            st = self.executor.snapshot_state()
            tools.extend(macro_to_openai_tool(sk, self.executor.tool_docs) for sk in self.bridge.applicable_skills(self.executor.involved_classes, current_state=st))
        return tools

    def is_goal_met(self, raw_obs: Any, goal: GoalSpec) -> bool:
        return goal.is_satisfied(self.observe(raw_obs))

    def _rec(self, o: StepOutcome) -> None:
        self._turn_calls.append([o.call_str])
        ent: dict[str, Any] = {"call": o.call_str, "err": o.error_code or "", "result": o.raw_result[:360]}
        if self.turn_history and self.turn_history[-1]["call"] == o.call_str:
            ent["warning"] = "DUPLICATE CALL: identical (op, args) just executed. Do not repeat."
        self.turn_history = (self.turn_history + [ent])[-8:]

    def step(self, action: ActionCall) -> SymbolicState:
        self.step_action(action); return self.observe()

    def step_action(self, action: ActionCall) -> tuple[bool, list[StepOutcome], int, str]:
        pre_s = _non_ret_facts(self.executor.snapshot_state())
        if action.op.startswith(_MACRO_PFX) and self.bridge is not None:
            ok, outs, melts, st = self.bridge.execute_macro(self.executor, action.op, action.arg_map())
            for o in outs: self._rec(o)
            if outs: self.last_op, self.last_result, self.last_err = action.op, outs[-1].raw_result, outs[-1].error_code
            if not ok: self._turn_had_err = True
            return ok, outs, melts, st
        o = self.executor.execute_call(action.op, action.arg_map())
        self.last_op, self.last_result, self.last_err = action.op, o.raw_result, o.error_code
        self._rec(o)
        if o.error_code is None:
            changed = _non_ret_facts(self.executor.snapshot_state()) != pre_s
            self._ok_steps.append((action.op, action.arg_map()))
            self._ok_mutated.append(changed)
            self._ok_returns.append(o.raw_result)
            if changed: self._turn_state_changed = True
        else: self._turn_had_err = True
        return o.error_code is None, [o], 0, ("ok" if o.error_code is None else o.error_code)

    def turn_trace_decoded(self) -> list[list[str]]: return list(self._turn_calls)

    def compile_turn_if_clean(self) -> MacroSkill | None:
        if not self.bridge or self._turn_had_err or len(self._ok_steps) < 2: return None
        return self.bridge.compile_turn(self.executor.involved_classes, self._ok_steps, op_to_class=getattr(self.executor, "op_to_class", None), any_state_changed=self._turn_state_changed, initial_state=self._turn_start_state, step_mutated=self._ok_mutated, step_returns=self._ok_returns)

    def prompt_context(self) -> dict[str, Any]:
        ctx: dict[str, Any] = {"involved_classes": list(self.executor.involved_classes), "tool_signatures": [format_tool_signature(self.executor.tool_docs[k]) for k in sorted(self.executor.tool_docs)], "tool_docs": [format_tool_doc(self.executor.tool_docs[k]) for k in sorted(self.executor.tool_docs)], "recent_history": list(self.turn_history)}
        if self.bridge and (md := self.bridge.macro_docs(self.executor.involved_classes, current_state=self.executor.snapshot_state())): ctx["compiled_macros"] = md
        return ctx
