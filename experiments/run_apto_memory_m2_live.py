"""Milestone 2B Live: 2-Way Real-Disk Continual Benchmark (WorkspaceCLIAdapter x LLM).

Runs Apto-Memory-Live FIRST, then Stateless-Live across the same 12-episode real-filesystem
stream with honest pacing/429-sleep exclusion from wall_ms. Dry-run default; live needs --mode live --live.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json, os, random, shutil, subprocess, sys, time, urllib.error, urllib.request
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.apto_adapters.llm_proposer import (
    HTTPModelTransport, UniversalLLMProposer, _validate_action, _validate_patch,
)
from src.apto_adapters.workspace_cli_adapter import WORKSPACE_OPS, WorkspaceCLIAdapter
from src.apto_memory.compiler import SkillCompiler
from src.apto_memory.runtime import AptoRuntime
from src.apto_memory.schema import ActionCall, ContradictionPacket, GoalSpec, SymbolicState
from src.apto_memory.store import SkillStore

OUT_DEFAULT = REPO_ROOT / "telemetry" / "apto_memory_m2_live_gemini_3_5_flash_lite.jsonl"
SKILLS_DEFAULT = REPO_ROOT / "telemetry" / "apto_memory_m2_live_skills_3_5_flash_lite.jsonl"
LIVE_URLS: dict[str, str] = {
    "gemini": "https://generativelanguage.googleapis.com/v1beta",
    "openai_compat": "https://api.openai.com/v1",
    "anthropic": "https://api.anthropic.com/v1",
}
OP_DOCS: tuple[str, ...] = (
    "remove_lock(service: str) -> removes lock_present, adds lock_clear",
    "set_env(service: str) -> removes env_unset, adds env_set",
    "add_auth_header(service: str) -> removes auth_missing, adds auth_set",
    "migrate_schema(service: str) -> adds migrated (use on v2 before set_config)",
    "set_config(service: str) -> removes config_unset, adds config_set (NOOP if prerequisite missing)",
    "run_healthcheck(service: str) -> removes health_bad, adds health_ok (only when all prerequisites met)",
)
STREAM_12: tuple[tuple[str, str, str | None], ...] = (
    ("svc_00", "v1", None), ("svc_01", "v1", None), ("svc_02", "v1", None), ("svc_03", "v1", None),
    ("svc_04", "v1", None), ("svc_05", "v1", "set_env"), ("svc_06", "v1", None),
    ("svc_07", "v2", None), ("svc_08", "v2", None), ("svc_09", "v1", None),
    ("svc_10", "v1", None), ("svc_11", "v2", None),
)
MODES: tuple[str, ...] = ("Apto-Memory-Live", "Stateless-Live")


class _FlakeWorkspaceAdapter(WorkspaceCLIAdapter):
    """Subclasses untouched WorkspaceCLIAdapter solely to inject 1 deterministic transient flake."""

    def __init__(self, service_name: str, *, flake_op: str | None = None, **kw: Any) -> None:
        super().__init__(service_name, **kw)
        self._flake_op, self._flake_fired, self.history, self._step_num = flake_op, False, [], 0

    def step(self, action: ActionCall) -> SymbolicState:
        prev = self.observe(); self._step_num += 1
        if self._flake_op and not self._flake_fired and action.op == self._flake_op:
            self._flake_fired = True
            self.history = (self.history + [{"step": self._step_num, "op": action.op, "args": action.arg_map(), "status": "transient_err", "diff": "NOOP"}])[-6:]
            return prev
        nxt = super().step(action); df = prev.diff(nxt)
        dtxt = "NOOP (state unchanged)" if df.is_empty else f"+{[f.rel for f in df.added]} -{[f.rel for f in df.removed]}"
        self.history = (self.history + [{"step": self._step_num, "op": action.op, "args": action.arg_map(), "status": ("noop" if df.is_empty else "ok"), "diff": dtxt}])[-6:]
        return nxt


def _redact_text(text: str, headers: dict[str, str]) -> str:
    out = text
    for hk in ("Authorization", "x-goog-api-key", "x-api-key"):
        hv = headers.get(hk, "")
        if hv:
            out = out.replace(hv, "[REDACTED]").replace(hv.replace("Bearer ", ""), "[REDACTED]")
    return out[:450]


def _default_send_with_retry_after(req_dict: dict[str, Any]) -> tuple[dict[str, Any], float | None]:
    headers = dict(req_dict["headers"])
    req = urllib.request.Request(url=req_dict["url"], data=json.dumps(req_dict["body"], sort_keys=True).encode("utf-8"), headers=headers, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=float(req_dict.get("timeout_s", 30.0))) as resp:
            return json.loads(resp.read().decode("utf-8")), None
    except urllib.error.HTTPError as exc:
        body = _redact_text(exc.read().decode("utf-8", errors="replace"), headers)
        ra_raw = exc.headers.get("Retry-After") if exc.headers else None
        ra_s = float(ra_raw) if (ra_raw and ra_raw.replace(".", "", 1).isdigit()) else None
        raise _HTTPStatusError(exc.code, body, ra_s) from None


class _HTTPStatusError(RuntimeError):
    def __init__(self, code: int, body: str, retry_after_s: float | None = None) -> None:
        super().__init__(f"HTTP {code}: {body}")
        self.code, self.body, self.retry_after_s = int(code), body, retry_after_s


class _PacedTransport:
    """Inter-call pacing + bounded 429 Retry-After backoff with explicit sleep accounting."""

    def __init__(
        self, base_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None, *,
        pace_seconds: float = 0.0, retry_429_wait: float = 35.0, retry_429_max: int = 2,
        sleep_fn: Callable[[float], None] = time.sleep,
    ) -> None:
        self._base_fn = base_fn
        self.pace_seconds = float(pace_seconds)
        self.retry_429_wait = float(retry_429_wait)
        self.retry_429_max = int(retry_429_max)
        self._sleep = sleep_fn
        self.pace_sleep_ms = 0.0
        self.retries_429 = 0
        self._calls = 0

    def _do_sleep(self, secs: float) -> None:
        if secs > 0.0:
            self._sleep(secs)
            self.pace_sleep_ms += secs * 1000.0

    def __call__(self, req_dict: dict[str, Any]) -> dict[str, Any]:
        if self._calls > 0 and self.pace_seconds > 0.0:
            self._do_sleep(self.pace_seconds)
        self._calls += 1
        for attempt in range(self.retry_429_max + 1):
            try:
                if self._base_fn is not None:
                    return self._base_fn(req_dict)
                data, _ = _default_send_with_retry_after(req_dict)
                return data
            except _HTTPStatusError as exc:
                if exc.code == 429 and attempt < self.retry_429_max:
                    wait_s = exc.retry_after_s if (exc.retry_after_s is not None and exc.retry_after_s > 0.0) else self.retry_429_wait
                    self.retries_429 += 1
                    self._do_sleep(wait_s)
                    continue
                raise
        raise RuntimeError("Unreachable pacing retry exit")


def _mock_ws_transport(req: dict[str, Any]) -> dict[str, Any]:
    """Deterministic offline HTTP transport mirroring Gemini wire format."""
    payload = json.loads(req["body"]["messages"][-1]["content"] if req["dialect"] != "gemini" else req["body"]["contents"][0]["parts"][0]["text"])
    pt = 110 + len(json.dumps(payload)) // 4
    if "failing_only" in payload:
        tgt = dict(payload["action"]["args"]).get("service", "")
        is_v2 = any(f["rel"] == "schema" and f["args"] == [tgt, "v2"] for f in payload["failing_only"])
        if payload["action"]["op"] == "set_config" and is_v2:
            gf = {"rel": "schema", "args": [tgt, "v2"]}
            txt = json.dumps({"kind": "branch", "add_pre_facts": [gf], "add_neg_pre_facts": [gf], "replacement_step_action": {"op": "migrate_schema", "args": [["service", tgt]]}, "replacement_expected_diff": {"added": [{"rel": "migrated", "args": [tgt]}], "removed": []}, "note": "v2_requires_migrate_schema"})
        else:
            txt = '{"kind":"noop","add_pre_facts":[],"add_neg_pre_facts":[],"replacement_step_action":null,"replacement_expected_diff":null,"note":"none"}'
        return {"candidates": [{"content": {"parts": [{"text": txt}]}}], "usageMetadata": {"promptTokenCount": pt, "candidatesTokenCount": 36, "totalTokenCount": pt + 36}}
    facts = payload["state"]["facts"]
    has = lambda rel, *args: any(f["rel"] == rel and tuple(f["args"]) == args for f in facts)
    tgt = next((f["args"][0] for f in facts if f["rel"] == "schema"), "")
    op = ("remove_lock" if has("lock_present", tgt) else "set_env" if has("env_unset", tgt) else "add_auth_header" if has("auth_missing", tgt)
          else "migrate_schema" if (has("schema", tgt, "v2") and not has("migrated", tgt)) else "set_config" if has("config_unset", tgt) else "run_healthcheck")
    return {"candidates": [{"content": {"parts": [{"text": json.dumps({"op": op, "args": [["service", tgt]]})}]}}], "usageMetadata": {"promptTokenCount": pt, "candidatesTokenCount": 18, "totalTokenCount": pt + 18}}


class _LiveWSProposer(UniversalLLMProposer):
    """Wraps UniversalLLMProposer with tool docs, rolling history, budget fuse, and 2 repair retries."""

    _PATCH_RULE = 'Return strict JSON: {"kind":"branch","add_pre_facts":[{"rel":"...","args":["..."]}],"add_neg_pre_facts":[{"rel":"...","args":["..."]}],"replacement_step_action":{"op":"...","args":[["service","..."]]},"replacement_expected_diff":{"added":[{"rel":"...","args":["..."]}],"removed":[]},"note":"..."}. Discriminate failing_only vs passing_only.'

    def __init__(self, transport: HTTPModelTransport, *, max_api_calls: int, max_retries: int = 2) -> None:
        super().__init__(transport, allowed_ops=WORKSPACE_OPS)
        self._max_calls, self._max_retries, self._history_fn, self.budget_hit = int(max_api_calls), int(max_retries), None, False

    def _call_with_retry(self, sys_p: str, payload: dict[str, Any], validator: Any) -> Any:
        cur = dict(payload)
        for attempt in range(self._max_retries + 1):
            if self.api_calls >= self._max_calls:
                self.budget_hit = True; return None
            raw_obj = self._call(sys_p, cur)
            if self.last_http_status in (401, 403, 429):
                return None
            parsed = validator(raw_obj) if raw_obj is not None else None
            if parsed is not None:
                return parsed
            if raw_obj is not None:
                self.rejected_proposals += 1
            if attempt < self._max_retries:
                cur["retry_feedback"] = f"Rejected (http={self.last_http_status}, err={self.last_error[:80]}). Return valid JSON matching schema & allowed_ops."
        return None

    def propose_action(self, state: SymbolicState, goal: GoalSpec, allowed_ops: tuple[str, ...]) -> ActionCall | None:
        payload: dict[str, Any] = {"state": state.to_dict(), "goal": goal.to_dict(), "allowed_ops": sorted(allowed_ops), "op_docs": list(OP_DOCS), "rule": "Call each needed op to reach health_ok. Do NOT repeat succeeded ops; on NOOP check missing prerequisites."}
        if self._history_fn is not None and (h := self._history_fn()):
            payload["recent_history"] = h
        return self._call_with_retry(self._SYS_ACTION, payload, lambda o: _validate_action(o, frozenset(allowed_ops)))

    def propose_patch(self, packet: ContradictionPacket):
        pass_u, fail_s = {f for ps in packet.passing_contexts for f in ps.facts}, set(packet.failing_state.facts)
        payload: dict[str, Any] = {
            "action": packet.action.to_dict(), "expected_diff": packet.expected_diff.to_dict(), "observed_diff": packet.observed_diff.to_dict(),
            "failing_only": [f.to_dict() for f in sorted((f for f in fail_s if f not in pass_u), key=lambda f: f.sort_key())],
            "passing_only": [f.to_dict() for f in sorted((f for f in pass_u if f not in fail_s), key=lambda f: f.sort_key())],
            "allowed_ops": sorted(WORKSPACE_OPS), "op_docs": list(OP_DOCS), "patch_rule": self._PATCH_RULE,
        }
        return self._call_with_retry(self._SYS_PATCH, payload, lambda o: _validate_patch(o, frozenset(WORKSPACE_OPS)))


def _paired_boot_ci(diffs: list[float], n_boot: int = 10000, seed: int = 2026) -> tuple[float, float, float]:
    rng, n = random.Random(seed), len(diffs)
    bs = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / float(n) for _ in range(n_boot))
    return sum(diffs) / float(n), bs[int(0.025 * n_boot)], bs[int(0.975 * n_boot)]


def _hardware_check() -> tuple[int, int]:
    bat = int(subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Battery).BatteryStatus"], capture_output=True, text=True, check=True).stdout.strip().splitlines()[-1])
    procs = int(subprocess.run(["powershell", "-NoProfile", "-Command", "@(Get-Process -Name python* -ErrorAction SilentlyContinue).Count"], capture_output=True, text=True, check=True).stdout.strip().splitlines()[-1])
    return bat, procs


def run_m2_live(
    *, mode: str = "dry-run", live: bool = False, dialect: str = "gemini", model: str = "gemini-3.5-flash-lite",
    base_url: str = "", api_key_env: str = "GEMINI_API_KEY", max_api_calls: int = 120,
    preflight_only: bool = False, output_path: Path | None = None, skills_out: Path | None = None,
    pace_seconds: float = 0.0, retry_429_wait: float = 35.0, retry_429_max: int = 2,
    transport_override: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    if mode == "live" and not live: raise ValueError("REFUSED: --mode live requires explicit --live flag.")
    if output_path is not None and output_path.exists(): raise FileExistsError(f"REFUSED: {output_path} already exists (non-overwrite guard).")
    api_key = "" if (mode == "dry-run" or api_key_env in ("", "NONE")) else os.environ.get(api_key_env, "")
    if mode == "live" and api_key_env not in ("", "NONE") and not api_key: raise ValueError(f"Missing API key env var: {api_key_env}")
    url = base_url or (LIVE_URLS[dialect] if mode == "live" else "http://local.invalid/v1")
    stream, run_modes = (STREAM_12[:2], ("Apto-Memory-Live",)) if preflight_only else (STREAM_12, MODES)
    ws_root = REPO_ROOT / ".pytest_cache" / f"m2_live_{os.getpid()}_{int(time.time() * 1000)}"
    rows, summary, saved_store = [], {}, None
    try:
        for m_name in run_modes:
            base_fn = transport_override if transport_override is not None else (_mock_ws_transport if mode == "dry-run" else None)
            paced = _PacedTransport(base_fn, pace_seconds=pace_seconds, retry_429_wait=retry_429_wait, retry_429_max=retry_429_max, sleep_fn=sleep_fn)
            tr = HTTPModelTransport(dialect, url, model, api_key=api_key, transport=paced)  # type: ignore[arg-type]
            prop = _LiveWSProposer(tr, max_api_calls=max_api_calls)
            store = SkillStore() if m_name == "Apto-Memory-Live" else None
            compiler = SkillCompiler() if store is not None else None
            m_rows: list[dict[str, Any]] = []
            for ep_idx, (svc, ver, flake_op) in enumerate(stream):
                ad = _FlakeWorkspaceAdapter(svc, flake_op=flake_op, workspace_root=ws_root, schema_version=ver, drift_active=True, seed=ep_idx)
                prop._history_fn = lambda a=ad: a.history
                c0, r0, pt0, ct0, tt0, sl0 = prop.api_calls, prop.rejected_proposals, prop.prompt_tokens, prop.completion_tokens, prop.total_tokens, paced.pace_sleep_ms
                t0, sk_st, melts, noise_abs, steps = time.perf_counter(), 0, 0, 0, 0
                try:
                    if store is not None and compiler is not None:
                        res = AptoRuntime(store, compiler, prop, ad).solve_episode(ad.current_obs(), ad.goal, max_steps=16)
                        steps, sk_st, melts, noise_abs = res.steps, res.skill_steps, res.melts, res.noise_absorbed
                    else:
                        st = ad.current_obs()
                        for _ in range(16):
                            if ad.is_goal_met(st, ad.goal) or prop.api_calls >= max_api_calls: break
                            act = prop.propose_action(st, ad.goal, ad.allowed_ops())
                            if act is None: break
                            st = ad.step(act); steps += 1
                    solved = ad.verify_on_disk()
                finally:
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    ep_sleep_ms = round(paced.pace_sleep_ms - sl0, 3)
                    wall_ms = round(max(0.0, elapsed_ms - ep_sleep_ms), 3)
                    ad.cleanup()
                row = {
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(), "mode": m_name, "model": model,
                    "ep_idx": ep_idx, "service": svc, "schema_version": ver, "flake_op": flake_op or "",
                    "solved": bool(solved), "steps": steps, "api_calls": prop.api_calls - c0,
                    "rejected_proposals": prop.rejected_proposals - r0, "prompt_tokens": prop.prompt_tokens - pt0,
                    "completion_tokens": prop.completion_tokens - ct0, "total_tokens": prop.total_tokens - tt0,
                    "wall_ms": wall_ms, "pace_sleep_ms": ep_sleep_ms, "skill_steps": sk_st, "melts": melts,
                    "noise_absorbed": noise_abs, "http_status": prop.last_http_status, "error": prop.last_error, "budget_hit": prop.budget_hit,
                }
                m_rows.append(row); rows.append(row)
                if prop.last_http_status in (401, 403, 429): break
            if store is not None: saved_store = store
            tot_st = max(1, sum(r["steps"] for r in m_rows))
            summary[m_name] = {
                "solve_pct": round(100.0 * sum(r["solved"] for r in m_rows) / max(1, len(m_rows)), 2),
                "api_calls": sum(r["api_calls"] for r in m_rows), "rejected_proposals": sum(r["rejected_proposals"] for r in m_rows),
                "prompt_tokens": sum(r["prompt_tokens"] for r in m_rows), "completion_tokens": sum(r["completion_tokens"] for r in m_rows),
                "total_tokens": sum(r["total_tokens"] for r in m_rows), "wall_ms": round(sum(r["wall_ms"] for r in m_rows), 3),
                "pace_sleep_ms": round(sum(r["pace_sleep_ms"] for r in m_rows), 3), "retries_429": paced.retries_429,
                "skill_steps_pct": round(100.0 * sum(r["skill_steps"] for r in m_rows) / tot_st, 2),
                "melts": sum(r["melts"] for r in m_rows), "noise_absorbed": sum(r["noise_absorbed"] for r in m_rows),
                "v1_retention_calls": sum(r["api_calls"] for r in m_rows if r["ep_idx"] in (9, 10) and r["schema_version"] == "v1"),
                "budget_hit": any(r["budget_hit"] for r in m_rows),
            }
    finally:
        if ws_root.exists(): shutil.rmtree(ws_root, ignore_errors=True)
    if "Stateless-Live" in summary and "Apto-Memory-Live" in summary:
        st_s, ap_s = summary["Stateless-Live"], summary["Apto-Memory-Live"]
        ap_s["call_reduction_pct"] = round(100.0 * (1.0 - ap_s["api_calls"] / max(1, st_s["api_calls"])), 2)
        ap_s["token_reduction_pct"] = round(100.0 * (1.0 - ap_s["total_tokens"] / max(1, st_s["total_tokens"])), 2)
        ap_s["latency_speedup_x"] = round(st_s["wall_ms"] / max(0.001, ap_s["wall_ms"]), 2)
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open("x", encoding="utf-8") as fh:
            for r in rows: fh.write(json.dumps(r, sort_keys=True) + "\n")
    if skills_out is not None and saved_store is not None: saved_store.save(skills_out)
    return {"summary": summary, "rows": rows, "boot_ci": _compute_boot(rows)}


def _compute_boot(rows: list[dict[str, Any]]) -> dict[str, tuple[float, float, float]]:
    by_me = {(r["mode"], r["ep_idx"]): r for r in rows}
    eps = sorted({r["ep_idx"] for r in rows if ("Stateless-Live", r["ep_idx"]) in by_me and ("Apto-Memory-Live", r["ep_idx"]) in by_me})
    return {k: _paired_boot_ci([float(by_me[("Apto-Memory-Live", e)][k] - by_me[("Stateless-Live", e)][k]) for e in eps]) for k in ("api_calls", "total_tokens", "wall_ms")} if eps else {}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("dry-run", "live"), default="dry-run")
    p.add_argument("--live", action="store_true")
    p.add_argument("--dialect", choices=("gemini", "openai_compat", "anthropic"), default="gemini")
    p.add_argument("--model", default="gemini-3.5-flash-lite")
    p.add_argument("--base-url", default="")
    p.add_argument("--api-key-env", default="GEMINI_API_KEY")
    p.add_argument("--max-api-calls", type=int, default=120)
    p.add_argument("--pace-seconds", type=float, default=0.0)
    p.add_argument("--retry-429-wait", type=float, default=35.0)
    p.add_argument("--retry-429-max", type=int, default=2)
    p.add_argument("--preflight-only", action="store_true")
    p.add_argument("--output", default=str(OUT_DEFAULT))
    p.add_argument("--skills-out", default=str(SKILLS_DEFAULT))
    args = p.parse_args()
    if args.mode == "live":
        bat, procs = _hardware_check()
        if bat != 2: raise SystemExit(f"ABORT: BatteryStatus={bat} (must be 2)")
        if procs > 1: raise SystemExit(f"ABORT: PythonProcs={procs}")
    res = run_m2_live(
        mode=args.mode, live=args.live, dialect=args.dialect, model=args.model, base_url=args.base_url,
        api_key_env=args.api_key_env, max_api_calls=(min(args.max_api_calls, 20) if args.preflight_only else args.max_api_calls),
        preflight_only=args.preflight_only, output_path=(Path(args.output) if args.output else None),
        skills_out=(Path(args.skills_out) if (args.skills_out and not args.preflight_only) else None),
        pace_seconds=args.pace_seconds, retry_429_wait=args.retry_429_wait, retry_429_max=args.retry_429_max,
    )
    print(json.dumps(res["summary"], indent=2, sort_keys=True))
    if res["boot_ci"]: print("BOOT_95CI (Apto - Stateless):", {k: [round(x, 2) for x in v] for k, v in res["boot_ci"].items()})
    for r in res["rows"]:
        print(f"  {r['mode']:16s} ep={r['ep_idx']:2d} {r['service']} {r['schema_version']} flk={r['flake_op'] or '-':7s} sol={int(r['solved'])} st={r['steps']:2d} api={r['api_calls']:2d} rej={r['rejected_proposals']} tok={r['total_tokens']:5d} wall={r['wall_ms']:8.1f} slp={r['pace_sleep_ms']:8.1f} sk={r['skill_steps']} m={r['melts']} na={r['noise_absorbed']} http={r['http_status']}")


if __name__ == "__main__":
    main()
