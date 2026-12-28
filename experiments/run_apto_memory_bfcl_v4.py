"""Stage 2 BFCL V4 Multi-Turn Runner: Native OpenAI Tools, Paired Resumable Checkpointing & Quota Fuse.

Pure stdlib at import time (lazy-loads `bfcl_eval` only in `--mode live`).
Dry-run default uses MockBFCLExecutor + mocked HTTP transport; live requires --mode live --live.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json, os, random, re, subprocess, sys, time, urllib.error, urllib.request
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.apto_adapters.bfcl_adapter import BFCLAdapter, BFCLMacroBridge, LiveBFCLExecutor, MockBFCLExecutor, load_bfcl_entries, score_bfcl_entry
from src.apto_memory.schema import ActionCall
from src.apto_memory.store import SkillStore

CATEGORIES = ("multi_turn_base", "multi_turn_miss_func", "multi_turn_miss_param", "multi_turn_long_context")
MODES = ("Stateless-Live", "Apto-Memory-Live")
DEFAULT_BASE_URL = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
MAX_STEPS_PER_TURN = 20
_SYS_PROMPT = (
    "You are a precise multi-turn tool-using assistant. Use ONLY the provided tools to satisfy each user turn. "
    "Obey every parameter constraint (such as single-level directory navigation or disallowing paths in local filenames). "
    "Check tool results carefully before assuming success, avoid repeating identical failed calls, and finish a turn with a brief confirmation once every requirement is met."
)
_MACRO_SYS_HINT = " When a `macro__*` tool matches your exact next 2-4 operations and current state, prefer calling it in a single tool call instead of separate primitive calls."


def compact_completed_turn_tools(messages: list[dict[str, Any]], max_chars: int = 260) -> None:
    """Compact prior completed turns' long role:tool payloads in-place without touching user/assistant messages."""
    suffix = "...[truncated]"
    for msg in messages:
        if msg.get("role") == "tool":
            txt = msg.get("content")
            if isinstance(txt, str) and len(txt) > max_chars and not txt.endswith(suffix):
                msg["content"] = txt[:max_chars] + suffix
MOCK_SCENARIOS = (
    ("bfcl_mock_0", "docs", "a.txt", "archive"), ("bfcl_mock_1", "logs", "b.txt", "backup"),
    ("bfcl_mock_2", "src", "c.txt", "dist"), ("bfcl_mock_3", "notes", "d.txt", "old"),
    ("bfcl_mock_4", "reports", "e.txt", "out"), ("bfcl_mock_5", "data", "f.txt", "saved"),
)


class _HTTPStatusError(RuntimeError):
    def __init__(self, code: int, body: str, retry_after_s: float | None = None) -> None:
        super().__init__(f"HTTP {code}: {body}")
        self.code, self.body, self.retry_after_s = int(code), body, retry_after_s


def _redact(text: str, secret: str) -> str:
    return text.replace(secret, "[REDACTED]")[:500] if secret else text[:500]


def _encode_arg(val: Any) -> str:
    if val is None: return "None"
    if isinstance(val, bool): return "true" if val else "false"
    if isinstance(val, (int, float, str)): return str(val)
    return json.dumps(val, sort_keys=True, separators=(",", ":"))


class _OpenAINativeToolClient:
    """Pure-stdlib OpenAI Chat Completions native tool-calling client with pacing, 429/5xx backoff & quota fuse."""

    def __init__(
        self, base_url: str, model: str, api_key: str = "", *,
        enable_thinking: bool = False, max_tokens: int = 1024, timeout_s: float = 60.0,
        pace_seconds: float = 0.0, retry_429_wait: float = 15.0, retry_429_max: int = 3,
        transport: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self.url = base_url.rstrip("/") if base_url.rstrip("/").endswith("/chat/completions") else f"{base_url.rstrip('/')}/chat/completions"
        self.model, self.api_key = str(model), str(api_key)
        self.enable_thinking, self.max_tokens, self.timeout_s = bool(enable_thinking), int(max_tokens), float(timeout_s)
        self.pace_seconds, self.retry_429_wait, self.retry_429_max = float(pace_seconds), float(retry_429_wait), int(retry_429_max)
        self._transport, self._sleep = transport, sleep_fn
        self.use_thinking_field = True
        self.api_calls = self.prompt_tokens = self.completion_tokens = self.total_tokens = self.cached_tokens = 0
        self.rejected_proposals = self.retries_429 = 0
        self.pace_sleep_ms = 0.0
        self.last_http_status = 200
        self.last_error = ""
        self.quota_exhausted = False
        self._raw_calls = 0

    def _pause(self, secs: float) -> None:
        if secs > 0.0: self._sleep(secs); self.pace_sleep_ms += secs * 1000.0

    def _send(self, body: dict[str, Any]) -> dict[str, Any]:
        headers = {"Content-Type": "application/json", **({"Authorization": f"Bearer {self.api_key}"} if self.api_key else {})}
        req_dict = {"url": self.url, "headers": headers, "body": body, "timeout_s": self.timeout_s}
        if self._transport is not None: return self._transport(req_dict)
        req = urllib.request.Request(self.url, json.dumps(body, sort_keys=True).encode("utf-8"), headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            raw = _redact(exc.read().decode("utf-8", errors="replace"), self.api_key)
            ra = exc.headers.get("Retry-After") if exc.headers else None
            ra_s = float(ra) if (ra and ra.replace(".", "", 1).isdigit()) else None
            raise _HTTPStatusError(exc.code, raw, ra_s) from None

    def complete_tools(self, messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> dict[str, Any] | None:
        if self._raw_calls > 0 and self.pace_seconds > 0.0: self._pause(self.pace_seconds)
        self._raw_calls += 1
        for attempt in range(self.retry_429_max + 1):
            body: dict[str, Any] = {"model": self.model, "messages": messages, "tools": tools, "tool_choice": "auto", "temperature": 0.0, "max_tokens": self.max_tokens}
            if not self.enable_thinking and self.use_thinking_field: body["enable_thinking"] = False
            try:
                resp = self._send(body)
                self.api_calls += 1; self.last_http_status = 200; self.last_error = ""
                u = resp.get("usage") or {}
                pt, ct = int(u.get("prompt_tokens", 0)), int(u.get("completion_tokens", 0))
                self.prompt_tokens += pt; self.completion_tokens += ct; self.total_tokens += int(u.get("total_tokens", pt + ct))
                self.cached_tokens += int((u.get("prompt_tokens_details") or {}).get("cached_tokens", 0))
                return ((resp.get("choices") or [{}])[0].get("message") or {})
            except _HTTPStatusError as exc:
                self.last_http_status, self.last_error = exc.code, _redact(exc.body, self.api_key)
                if exc.code == 400 and self.use_thinking_field and ("enable_thinking" in exc.body or "unknown" in exc.body.lower()):
                    self.use_thinking_field = False; continue
                if exc.code == 403 and "AllocationQuota.FreeTierOnly" in exc.body:
                    self.api_calls += 1; self.quota_exhausted = True; return None
                if (exc.code == 429 or 500 <= exc.code < 600) and attempt < self.retry_429_max:
                    self.retries_429 += 1
                    wait = exc.retry_after_s if (exc.retry_after_s and exc.retry_after_s > 0) else (self.retry_429_wait * (2 ** attempt))
                    self._pause(wait); continue
                self.api_calls += 1
                if exc.code == 429: self.quota_exhausted = True
                return None
            except Exception as exc:
                self.api_calls += 1; self.last_http_status = 0; self.last_error = _redact(str(exc), self.api_key)
                if attempt < self.retry_429_max:
                    self.retries_429 += 1; self._pause(self.retry_429_wait * (2 ** attempt)); continue
                return None
        return None


def _mock_openai_transport(req: dict[str, Any]) -> dict[str, Any]:
    body = req["body"]; msgs = body["messages"]; tools = body.get("tools", [])
    pt = 80 + len(json.dumps(body)) // 4
    user_txt = next((m["content"] for m in reversed(msgs) if m["role"] == "user"), "")
    m = re.search(r"folder='([^']+)' file='([^']+)' dest='([^']+)'", user_txt)
    folder, fname, dest = m.groups() if m else ("docs", "a.txt", "archive")
    called = [tc["function"]["name"] for msg in msgs if msg["role"] == "assistant" for tc in (msg.get("tool_calls") or ())]
    if any(n == "wc" or n.startswith("macro__") for n in called):
        return {"choices": [{"message": {"role": "assistant", "content": "Done."}}], "usage": {"prompt_tokens": pt, "completion_tokens": 6, "total_tokens": pt + 6}}
    macro_tools = [t["function"] for t in tools if t["function"]["name"].startswith("macro__") and "cd(" in t["function"]["description"] and "mv(" in t["function"]["description"] and "wc(" in t["function"]["description"]]
    if macro_tools and not called:
        fn = macro_tools[0]; args = {}
        for pk, pv in fn["parameters"]["properties"].items():
            pd = pv.get("description", "")
            if "cd.folder" in pd: args[pk] = folder
            elif "mv.destination" in pd: args[pk] = dest
            elif "mv.source" in pd or "wc.file_name" in pd: args[pk] = fname
            elif "wc.mode" in pd: args[pk] = "l"
        tcs = [{"id": f"call_{len(called)+1}", "type": "function", "function": {"name": fn["name"], "arguments": json.dumps(args)}}]
    else:
        # Emit parallel multi-call pair cd + mv on first turn, then wc on second.
        if "cd" not in called:
            tcs = [
                {"id": "call_1", "type": "function", "function": {"name": "cd", "arguments": json.dumps({"folder": folder})}},
                {"id": "call_2", "type": "function", "function": {"name": "mv", "arguments": json.dumps({"source": fname, "destination": dest})}},
            ]
        else:
            tcs = [{"id": "call_3", "type": "function", "function": {"name": "wc", "arguments": json.dumps({"file_name": fname, "mode": "l"})}}]
    return {"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": tcs}}], "usage": {"prompt_tokens": pt, "completion_tokens": 20, "total_tokens": pt + 20}}


def _build_mock_stream() -> list[tuple[dict[str, Any], dict[str, Any]]]:
    return [({"id": eid, "involved_classes": ["GorillaFileSystem"], "initial_config": {}, "_mock_cfg": {"folder": fd, "fname": fn, "dest": dst}, "question": [[{"role": "user", "content": f"Switch to folder='{fd}' file='{fn}' dest='{dst}', move file to dest, and count lines."}]]}, {"id": eid, "expect_moved": (dst, fn)}) for eid, fd, fn, dst in MOCK_SCENARIOS]


def _hardware_check() -> tuple[int, int]:
    bat = int(subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Battery).BatteryStatus"], capture_output=True, text=True, check=True).stdout.strip().splitlines()[-1])
    pids = subprocess.run(["powershell", "-NoProfile", "-Command", "@(Get-Process -Name python* -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Id)"], capture_output=True, text=True, check=True).stdout.split()
    self_pids = {str(os.getpid()), str(os.getppid())}
    return bat, sum(1 for pid in pids if pid.strip().isdigit() and pid.strip() not in self_pids)


def _paired_boot_ci(diffs: list[float], n_boot: int = 10000, seed: int = 2026) -> tuple[float, float, float]:
    if not diffs: return (0.0, 0.0, 0.0)
    rng, n = random.Random(seed), len(diffs)
    bs = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / float(n) for _ in range(n_boot))
    return (sum(diffs) / float(n), bs[int(0.025 * n_boot)], bs[int(0.975 * n_boot)])


def _run_one_entry(
    client: _OpenAINativeToolClient, entry: dict[str, Any], gt_obj: dict[str, Any], *,
    mode: str, mode_name: str, category: str, split: str, model: str,
    bridge: BFCLMacroBridge | None, max_total_tokens: int, cum_tokens: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    eid = str(entry["id"])
    executor: LiveBFCLExecutor | MockBFCLExecutor = (
        MockBFCLExecutor(eid, tuple(entry["involved_classes"]), folders={"root": {}, entry["_mock_cfg"]["folder"]: {entry["_mock_cfg"]["fname"]: "l1\nl2\n"}, entry["_mock_cfg"]["dest"]: {}})
        if mode == "dry-run" else LiveBFCLExecutor(entry, model_tag=f"{mode_name}_run", long_context=("long_context" in category))
    )
    adapter = BFCLAdapter(executor, bridge=bridge)
    c0, r0, pt0, ct0, tt0, ca0, sl0, rt0 = client.api_calls, client.rejected_proposals, client.prompt_tokens, client.completion_tokens, client.total_tokens, client.cached_tokens, client.pace_sleep_ms, client.retries_429
    t0, prim, minv, mexp, melts, tdone, decoded, fail_reason = time.perf_counter(), 0, 0, 0, 0, 0, [], ""
    messages: list[dict[str, Any]] = [{"role": "system", "content": _SYS_PROMPT}]
    try:
        for tmsgs in entry["question"]:
            adapter.reset_turn(); had_err = False
            messages.append({"role": "user", "content": "\n".join(str(m.get("content", "")) for m in tmsgs if m.get("role") == "user")})
            for _ in range(MAX_STEPS_PER_TURN):
                if (cum_tokens + (client.total_tokens - tt0)) >= max_total_tokens: client.quota_exhausted = True; break
                tools = adapter.openai_tools()
                allowed = {t["function"]["name"] for t in tools}
                has_macro = any(n.startswith("macro__") for n in allowed)
                call_msgs = ([{"role": "system", "content": _SYS_PROMPT + _MACRO_SYS_HINT}, *messages[1:]] if has_macro else messages)
                msg = client.complete_tools(call_msgs, tools)
                if msg is None: break
                tcs = msg.get("tool_calls") or []
                messages.append({"role": "assistant", "content": str(msg.get("content") or ""), **({"tool_calls": tcs} if tcs else {})})
                if not tcs: break
                for idx, tc in enumerate(tcs):
                    tc_id = str(tc.get("id") or f"call_{idx}")
                    fn = tc.get("function") or {}
                    name = str(fn.get("name", ""))
                    raw_args = fn.get("arguments", "{}")
                    if name not in allowed:
                        client.rejected_proposals += 1; had_err = True
                        messages.append({"role": "tool", "tool_call_id": tc_id, "content": json.dumps({"error": f"Unknown tool: {name}"})}); continue
                    try:
                        parsed = raw_args if isinstance(raw_args, dict) else json.loads(str(raw_args or "{}"))
                        if not isinstance(parsed, dict): raise ValueError("arguments must be JSON object")
                    except Exception as exc:
                        client.rejected_proposals += 1; had_err = True
                        messages.append({"role": "tool", "tool_call_id": tc_id, "content": json.dumps({"error": f"Invalid JSON arguments: {exc}"})}); continue
                    act = ActionCall(name, tuple(sorted((str(k), _encode_arg(v)) for k, v in parsed.items())))
                    ok, outs, mc_i, status = adapter.step_action(act)
                    melts += mc_i; prim += len(outs)
                    if name.startswith("macro__"):
                        minv += 1; mexp += len(outs)
                        tool_txt = json.dumps({"macro": name, "status": status, "expanded_calls": [o.call_str for o in outs], "results": [o.raw_result[:300] for o in outs]}, sort_keys=True)
                    else:
                        tool_txt = outs[0].raw_result if outs else ""
                    if not ok: had_err = True
                    messages.append({"role": "tool", "tool_call_id": tc_id, "content": tool_txt})
            decoded.append(adapter.turn_trace_decoded()); tdone += 1
            compact_completed_turn_tools(messages, max_chars=260)
            if not had_err and bridge is not None: adapter.compile_turn_if_clean()
            if client.quota_exhausted or client.last_http_status in (401, 403): break
        if mode == "dry-run":
            dst, fn = gt_obj["expect_moved"]
            passed = isinstance(executor, MockBFCLExecutor) and (fn in executor.fs.folders.get(dst, {})) and len(decoded[0]) >= 3
        elif client.quota_exhausted or client.last_http_status in (401, 403):
            passed, fail_reason = False, f"HALTED_HTTP_{client.last_http_status}"
        else:
            chk = score_bfcl_entry(decoded, gt_obj["ground_truth"], entry, category, f"{mode_name}_chk")
            passed = bool(chk.get("valid"))
            if not passed: fail_reason = f"{chk.get('error_type', '')}: {str(chk.get('error_message', ''))[:200]}"
    finally:
        ep_slp = round(client.pace_sleep_ms - sl0, 3)
        wall_ms = round(max(0.0, (time.perf_counter() - t0) * 1000.0 - ep_slp), 3)
        executor.cleanup()
    row = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(), "mode": mode_name, "category": category, "split": split, "model": model,
        "entry_id": eid, "bfcl_official_pass": bool(passed), "turns_completed": tdone, "primitive_tool_calls": prim,
        "macro_invocations": minv, "macro_expanded_steps": mexp, "api_calls": client.api_calls - c0,
        "rejected_proposals": client.rejected_proposals - r0, "prompt_tokens": client.prompt_tokens - pt0,
        "completion_tokens": client.completion_tokens - ct0, "total_tokens": client.total_tokens - tt0,
        "cached_tokens": client.cached_tokens - ca0, "wall_ms": wall_ms, "pace_sleep_ms": ep_slp,
        "retries_429": client.retries_429 - rt0, "melts": melts, "http_status": client.last_http_status,
        "error": client.last_error, "fail_reason": fail_reason,
    }
    return row, {"id": eid, "result": decoded}


def _summarize_rows(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for m in MODES:
        mr = [r for r in rows if r["mode"] == m]
        if not mr: continue
        out[m] = {
            "pass_rate_pct": round(100.0 * sum(r["bfcl_official_pass"] for r in mr) / len(mr), 2),
            "entries": len(mr), "api_calls": sum(r["api_calls"] for r in mr),
            "primitive_tool_calls": sum(r["primitive_tool_calls"] for r in mr),
            "macro_invocations": sum(r["macro_invocations"] for r in mr), "macro_expanded_steps": sum(r["macro_expanded_steps"] for r in mr),
            "rejected_proposals": sum(r["rejected_proposals"] for r in mr),
            "prompt_tokens": sum(r["prompt_tokens"] for r in mr), "completion_tokens": sum(r["completion_tokens"] for r in mr),
            "total_tokens": sum(r["total_tokens"] for r in mr), "cached_tokens": sum(r.get("cached_tokens", 0) for r in mr),
            "wall_ms": round(sum(r["wall_ms"] for r in mr), 3), "pace_sleep_ms": round(sum(r["pace_sleep_ms"] for r in mr), 3),
            "retries_429": sum(r.get("retries_429", 0) for r in mr), "melts": sum(r["melts"] for r in mr),
        }
    if "Stateless-Live" in out and "Apto-Memory-Live" in out:
        st_s, ap_s = out["Stateless-Live"], out["Apto-Memory-Live"]
        ap_s["call_reduction_pct"] = round(100.0 * (1.0 - ap_s["api_calls"] / max(1, st_s["api_calls"])), 2)
        ap_s["token_reduction_pct"] = round(100.0 * (1.0 - ap_s["total_tokens"] / max(1, st_s["total_tokens"])), 2)
    return out


def compute_paired_bootstrap(rows: list[dict[str, Any]]) -> dict[str, list[float]]:
    by_me = {(r["mode"], r["entry_id"]): r for r in rows}
    eids = sorted({r["entry_id"] for r in rows if ("Stateless-Live", r["entry_id"]) in by_me and ("Apto-Memory-Live", r["entry_id"]) in by_me})
    if not eids: return {}
    specs = (("official_pass_rate_pct", lambda r: 100.0 if r["bfcl_official_pass"] else 0.0), ("api_calls", lambda r: float(r["api_calls"])), ("total_tokens", lambda r: float(r["total_tokens"])), ("wall_ms", lambda r: float(r["wall_ms"])))
    return {k: [round(x, 3) for x in _paired_boot_ci([fn(by_me[("Apto-Memory-Live", e)]) - fn(by_me[("Stateless-Live", e)]) for e in eids])] for k, fn in specs}


def _flush_results(bfcl_result_dir: Path | None, bfcl_out: dict[str, list[dict[str, Any]]], category: str) -> None:
    if bfcl_result_dir is None: return
    bfcl_result_dir.mkdir(parents=True, exist_ok=True)
    for m_name, recs in bfcl_out.items():
        (bfcl_result_dir / f"{m_name}_{category}.json").write_text("\n".join(json.dumps(x, sort_keys=True) for x in recs) + ("\n" if recs else ""), encoding="utf-8")


def run_live_wire_probe(base_url: str, model: str, api_key: str, *, pace_seconds: float = 0.0) -> dict[str, Any]:
    cl = _OpenAINativeToolClient(base_url, model, api_key, pace_seconds=pace_seconds, retry_429_max=2)
    tools = [{"type": "function", "function": {"name": "ping", "description": "Health ping.", "parameters": {"type": "object", "properties": {"msg": {"type": "string", "description": "Message"}}, "required": ["msg"]}}}]
    msg = cl.complete_tools([{"role": "system", "content": "Call ping tool."}, {"role": "user", "content": "Ping with msg=ok"}], tools)
    return {"http_status": cl.last_http_status, "error": cl.last_error, "use_thinking_field": cl.use_thinking_field, "has_tool_calls": bool(msg and msg.get("tool_calls")), "tool_calls": (msg or {}).get("tool_calls", []), "prompt_tokens": cl.prompt_tokens, "completion_tokens": cl.completion_tokens, "total_tokens": cl.total_tokens}


def run_bfcl_v4(
    *, mode: str = "dry-run", live: bool = False, category: str = "multi_turn_base",
    split: str = "dev", allow_held_out: bool = False, base_url: str = DEFAULT_BASE_URL,
    model: str = "qwen4-max", api_key_env: str = "DASHSCOPE_API_KEY", enable_thinking: bool = False,
    pace_seconds: float = 0.0, retry_429_wait: float = 15.0, retry_429_max: int = 3,
    max_total_tokens: int = 920000, prior_tokens: int = 0, resume: bool = False,
    output_path: Path | None = None, skills_out: Path | None = None, bfcl_result_dir: Path | None = None,
    limit: int | None = None, transport_override: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    if mode == "live" and not live: raise ValueError("REFUSED: --mode live requires explicit --live flag.")
    if split == "held_out" and not allow_held_out: raise ValueError("REFUSED: --split held_out requires explicit --allow-held-out flag.")
    if output_path is not None and output_path.exists() and not resume: raise FileExistsError(f"REFUSED: {output_path} already exists (pass --resume to continue).")
    api_key = "" if (mode == "dry-run" or api_key_env in ("", "NONE")) else os.environ.get(api_key_env, "")
    if mode == "live" and api_key_env not in ("", "NONE") and not api_key: raise ValueError(f"Missing API key env var: {api_key_env}")
    if mode == "dry-run":
        stream = _build_mock_stream()
    else:
        es, gts = load_bfcl_entries(category, list(range(20)) if split == "dev" else list(range(20, 200)))
        stream = [(e, gts[e["id"]]) for e in es]
    if limit is not None: stream = stream[: int(limit)]

    rows: list[dict[str, Any]] = []; bfcl_out: dict[str, list[dict[str, Any]]] = {m: [] for m in MODES}
    bridge = BFCLMacroBridge()
    if resume and output_path is not None and output_path.exists():
        rows = [json.loads(l) for l in output_path.read_text(encoding="utf-8").splitlines() if l.strip()]
        if skills_out is not None and skills_out.exists(): bridge.store.load(skills_out)
        if bfcl_result_dir is not None:
            for m in MODES:
                p = bfcl_result_dir / f"{m}_{category}.json"
                if p.exists(): bfcl_out[m] = [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]
    done_pairs = {e_id for e_id in {r["entry_id"] for r in rows} if sum(1 for r in rows if r["entry_id"] == e_id) >= 2}
    if output_path is not None: output_path.parent.mkdir(parents=True, exist_ok=True)
    base_fn = transport_override if transport_override is not None else (_mock_openai_transport if mode == "dry-run" else None)
    cl_st = _OpenAINativeToolClient(base_url, model, api_key, enable_thinking=enable_thinking, pace_seconds=pace_seconds, retry_429_wait=retry_429_wait, retry_429_max=retry_429_max, transport=base_fn, sleep_fn=sleep_fn)
    cl_ap = _OpenAINativeToolClient(base_url, model, api_key, enable_thinking=enable_thinking, pace_seconds=pace_seconds, retry_429_wait=retry_429_wait, retry_429_max=retry_429_max, transport=base_fn, sleep_fn=sleep_fn)
    cum_tok = int(prior_tokens) + sum(r["total_tokens"] for r in rows)
    stop_reason = "COMPLETE"
    for entry, gt_obj in stream:
        if entry["id"] in done_pairs: continue
        if cum_tok >= max_total_tokens: stop_reason = "FREE_QUOTA_CAP"; break
        r_st, res_st = _run_one_entry(cl_st, entry, gt_obj, mode=mode, mode_name="Stateless-Live", category=category, split=split, model=model, bridge=None, max_total_tokens=max_total_tokens, cum_tokens=cum_tok)
        cum_tok += r_st["total_tokens"]
        if cl_st.quota_exhausted or cl_st.last_http_status in (401, 403):
            stop_reason = "AUTH_ERROR" if cl_st.last_http_status == 401 else "FREE_QUOTA_CAP"; break
        r_ap, res_ap = _run_one_entry(cl_ap, entry, gt_obj, mode=mode, mode_name="Apto-Memory-Live", category=category, split=split, model=model, bridge=bridge, max_total_tokens=max_total_tokens, cum_tokens=cum_tok)
        cum_tok += r_ap["total_tokens"]
        if cl_ap.quota_exhausted or cl_ap.last_http_status in (401, 403):
            stop_reason = "AUTH_ERROR" if cl_ap.last_http_status == 401 else "FREE_QUOTA_CAP"; break
        rows.extend([r_st, r_ap]); bfcl_out["Stateless-Live"].append(res_st); bfcl_out["Apto-Memory-Live"].append(res_ap)
        if output_path is not None:
            with output_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(r_st, sort_keys=True) + "\n" + json.dumps(r_ap, sort_keys=True) + "\n")
        if skills_out is not None: bridge.store.save(skills_out)
        _flush_results(bfcl_result_dir, bfcl_out, category)
    return {"stop_reason": stop_reason, "summary": _summarize_rows(rows), "boot_ci": compute_paired_bootstrap(rows), "rows": rows, "cumulative_tokens": cum_tok, "skills_jsonl": bridge.store.serialize_jsonl(), "compiled_skill_count": len(bridge.store)}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("dry-run", "live"), default="dry-run"); p.add_argument("--live", action="store_true")
    p.add_argument("--probe-only", action="store_true"); p.add_argument("--resume", action="store_true")
    p.add_argument("--category", choices=CATEGORIES, default="multi_turn_base"); p.add_argument("--split", choices=("dev", "held_out"), default="dev")
    p.add_argument("--allow-held-out", action="store_true"); p.add_argument("--base-url", default=DEFAULT_BASE_URL)
    p.add_argument("--model", default="qwen4-max"); p.add_argument("--api-key-env", default="DASHSCOPE_API_KEY")
    p.add_argument("--enable-thinking", action="store_true"); p.add_argument("--pace-seconds", type=float, default=0.5)
    p.add_argument("--retry-429-wait", type=float, default=15.0); p.add_argument("--retry-429-max", type=int, default=3)
    p.add_argument("--max-total-tokens", type=int, default=920000); p.add_argument("--prior-tokens", type=int, default=0)
    p.add_argument("--limit", "--max-entries", dest="limit", type=int, default=None)
    p.add_argument("--output", default=""); p.add_argument("--skills-out", default=""); p.add_argument("--bfcl-result-dir", default="")
    a = p.parse_args()
    if a.mode == "live":
        bat, procs = _hardware_check()
        if bat != 2: raise SystemExit(f"ABORT: BatteryStatus={bat} (must be 2)")
        if procs > 0: raise SystemExit(f"ABORT: PythonProcs={procs}")
    if a.probe_only:
        if not a.live: raise SystemExit("REFUSED: --probe-only requires --live")
        key = os.environ.get(a.api_key_env, "")
        if not key: raise SystemExit(f"Missing API key env var: {a.api_key_env}")
        print(json.dumps(run_live_wire_probe(a.base_url, a.model, key, pace_seconds=a.pace_seconds), indent=2, sort_keys=True)); return
    res = run_bfcl_v4(
        mode=a.mode, live=a.live, category=a.category, split=a.split, allow_held_out=a.allow_held_out,
        base_url=a.base_url, model=a.model, api_key_env=a.api_key_env, enable_thinking=a.enable_thinking,
        pace_seconds=a.pace_seconds, retry_429_wait=a.retry_429_wait, retry_429_max=a.retry_429_max,
        max_total_tokens=a.max_total_tokens, prior_tokens=a.prior_tokens, resume=a.resume, limit=a.limit,
        output_path=(Path(a.output) if a.output else None), skills_out=(Path(a.skills_out) if a.skills_out else None),
        bfcl_result_dir=(Path(a.bfcl_result_dir) if a.bfcl_result_dir else None),
    )
    print(json.dumps({"stop_reason": res["stop_reason"], "cumulative_tokens": res["cumulative_tokens"], "compiled_skill_count": res["compiled_skill_count"], "summary": res["summary"], "boot_ci": res["boot_ci"]}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
