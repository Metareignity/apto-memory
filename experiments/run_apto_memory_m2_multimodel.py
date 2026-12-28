"""Stage 1B: Multi-Model Live Replication & Cross-Vendor Skill Portability on WorkspaceCLIAdapter.

Reuses sealed `run_apto_memory_m2_live.py` primitives untouched (zero edits to any frozen file).
Pure stdlib, zero built-in digest randomization, strict non-overwrite guards & secret redaction.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json, os, shutil, sys, time
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.run_apto_memory_m2_live import (
    MODES, STREAM_12, _FlakeWorkspaceAdapter, _LiveWSProposer, _PacedTransport,
    _compute_boot, _default_send_with_retry_after, _hardware_check,
)
from src.apto_adapters.llm_proposer import HTTPModelTransport
from src.apto_memory.compiler import SkillCompiler
from src.apto_memory.runtime import AptoRuntime
from src.apto_memory.schema import ActionCall, ContradictionPacket, GoalSpec, SymbolicState
from src.apto_memory.store import SkillStore

DEFAULT_URL = "https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
CROSS_SCHEDULE: tuple[tuple[str, str, str, str | None], ...] = (
    ("phase1_model_a", "svc_00", "v1", None),
    ("phase2_no_model", "svc_01", "v1", None),
    ("phase2_no_model", "svc_02", "v1", None),
    ("phase2_no_model", "svc_03", "v1", None),
    ("phase2_no_model", "svc_04", "v1", None),
    ("phase2_no_model", "svc_05", "v1", "set_env"),
    ("phase3_model_b", "svc_06", "v2", None),
    ("phase3_model_b", "svc_07", "v2", None),
    ("phase3_model_b", "svc_08", "v1", None),
    ("phase3_model_b", "svc_09", "v2", None),
)


class _NullProposer:
    """Zero-model proposer guaranteeing Phase 2 makes 0 LLM calls and uses 0 tokens."""
    model_id = "NONE"
    api_calls = prompt_tokens = completion_tokens = total_tokens = rejected_proposals = 0
    last_http_status, last_error, budget_hit = 0, "", False
    def propose_action(self, state: SymbolicState, goal: GoalSpec, allowed_ops: tuple[str, ...]) -> ActionCall | None:
        raise AssertionError("Phase 2 zero-model execution attempted propose_action()")
    def propose_patch(self, packet: ContradictionPacket) -> Any:
        raise AssertionError("Phase 2 zero-model execution attempted propose_patch()")
    def propose_goals(self, raw_obs: Any) -> tuple[GoalSpec, ...]: del raw_obs; return ()
    def score_state(self, raw_obs: Any, goal: GoalSpec) -> float | None: del raw_obs, goal; return None


def _wrap_disable_thinking(base_fn: Callable[[dict[str, Any]], dict[str, Any]] | None, disable: bool) -> Callable[[dict[str, Any]], dict[str, Any]]:
    def _send(req: dict[str, Any]) -> dict[str, Any]:
        r = dict(req)
        if disable and r.get("dialect") == "openai_compat":
            b = dict(r["body"]); b["enable_thinking"] = False; r["body"] = b
        return base_fn(r) if base_fn is not None else _default_send_with_retry_after(r)[0]
    return _send


def _mock_oai_ws_transport(req: dict[str, Any]) -> dict[str, Any]:
    payload = json.loads(req["body"]["messages"][-1]["content"])
    pt = 120 + len(json.dumps(payload)) // 4
    if "failing_only" in payload:
        tgt = dict(payload["action"]["args"]).get("service", "")
        is_v2 = any(f["rel"] == "schema" and f["args"] == [tgt, "v2"] for f in payload["failing_only"])
        if payload["action"]["op"] == "set_config" and is_v2:
            gf = {"rel": "schema", "args": [tgt, "v2"]}
            txt = json.dumps({"kind": "branch", "add_pre_facts": [gf], "add_neg_pre_facts": [gf], "replacement_step_action": {"op": "migrate_schema", "args": [["service", tgt]]}, "replacement_expected_diff": {"added": [{"rel": "migrated", "args": [tgt]}], "removed": []}, "note": "v2_migrate"})
        else:
            txt = '{"kind":"noop","add_pre_facts":[],"add_neg_pre_facts":[],"replacement_step_action":null,"replacement_expected_diff":null,"note":"none"}'
        return {"choices": [{"message": {"content": txt}}], "usage": {"prompt_tokens": pt, "completion_tokens": 35, "total_tokens": pt + 35}}
    facts = payload["state"]["facts"]
    has = lambda rel, *args: any(f["rel"] == rel and tuple(f["args"]) == args for f in facts)
    tgt = next((f["args"][0] for f in facts if f["rel"] == "schema"), "")
    op = ("remove_lock" if has("lock_present", tgt) else "set_env" if has("env_unset", tgt) else "add_auth_header" if has("auth_missing", tgt)
          else "migrate_schema" if (has("schema", tgt, "v2") and not has("migrated", tgt)) else "set_config" if has("config_unset", tgt) else "run_healthcheck")
    return {"choices": [{"message": {"content": json.dumps({"op": op, "args": [["service", tgt]]})}}], "usage": {"prompt_tokens": pt, "completion_tokens": 18, "total_tokens": pt + 18}}


def _run_episode(
    prop: Any, paced: _PacedTransport | None, store: SkillStore | None, compiler: SkillCompiler | None,
    *, ws_root: Path, ep_idx: int, svc: str, ver: str, flake_op: str | None,
    mode_label: str, model_label: str, max_api_calls: int, phase: str = "",
) -> dict[str, Any]:
    ad = _FlakeWorkspaceAdapter(svc, flake_op=flake_op, workspace_root=ws_root, schema_version=ver, drift_active=True, seed=ep_idx)
    if isinstance(prop, _LiveWSProposer): prop._history_fn = lambda a=ad: a.history
    c0, r0, pt0, ct0, tt0 = prop.api_calls, prop.rejected_proposals, prop.prompt_tokens, prop.completion_tokens, prop.total_tokens
    sl0 = paced.pace_sleep_ms if paced is not None else 0.0
    t0, sk_st, melts, na, steps = time.perf_counter(), 0, 0, 0, 0
    try:
        if store is not None and compiler is not None:
            res = AptoRuntime(store, compiler, prop, ad).solve_episode(ad.current_obs(), ad.goal, max_steps=16)
            steps, sk_st, melts, na = res.steps, res.skill_steps, res.melts, res.noise_absorbed
        else:
            st = ad.current_obs()
            for _ in range(16):
                if ad.is_goal_met(st, ad.goal) or prop.api_calls >= max_api_calls: break
                act = prop.propose_action(st, ad.goal, ad.allowed_ops())
                if act is None: break
                st = ad.step(act); steps += 1
        solved = ad.verify_on_disk()
    finally:
        ep_slp = round((paced.pace_sleep_ms if paced is not None else 0.0) - sl0, 3)
        wall_ms = round(max(0.0, (time.perf_counter() - t0) * 1000.0 - ep_slp), 3)
        ad.cleanup()
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(), "mode": mode_label, "phase": phase, "model": model_label,
        "ep_idx": ep_idx, "service": svc, "schema_version": ver, "flake_op": flake_op or "",
        "solved": bool(solved), "steps": steps, "api_calls": prop.api_calls - c0,
        "rejected_proposals": prop.rejected_proposals - r0, "prompt_tokens": prop.prompt_tokens - pt0,
        "completion_tokens": prop.completion_tokens - ct0, "total_tokens": prop.total_tokens - tt0,
        "wall_ms": wall_ms, "pace_sleep_ms": ep_slp, "skill_steps": sk_st, "melts": melts,
        "noise_absorbed": na, "http_status": prop.last_http_status, "error": prop.last_error, "budget_hit": bool(prop.budget_hit),
    }


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as fh:
        for r in rows: fh.write(json.dumps(r, sort_keys=True) + "\n")


def run_replicate(
    *, mode: str = "dry-run", live: bool = False, base_url: str = DEFAULT_URL, model: str = "qwen4-35b-a3b",
    api_key_env: str = "DASHSCOPE_API_KEY", disable_thinking: bool = True, pace_seconds: float = 0.5,
    retry_429_wait: float = 20.0, retry_429_max: int = 3, max_api_calls: int = 120,
    output_path: Path | None = None, skills_out: Path | None = None,
    transport_override: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    if mode == "live" and not live: raise ValueError("REFUSED: --mode live requires --live.")
    if output_path is not None and output_path.exists(): raise FileExistsError(f"REFUSED: {output_path} exists.")
    api_key = "" if mode == "dry-run" else os.environ.get(api_key_env, "")
    if mode == "live" and not api_key: raise ValueError(f"Missing API key env var: {api_key_env}")
    url = base_url if mode == "live" else "http://local.invalid/v1"
    raw_fn = _wrap_disable_thinking(transport_override or (_mock_oai_ws_transport if mode == "dry-run" else None), disable_thinking)
    ws_root = REPO_ROOT / ".pytest_cache" / f"m2_mm_{os.getpid()}_{int(time.time()*1000)}"
    rows, summary, saved_store = [], {}, None
    try:
        for m_name in MODES:
            paced = _PacedTransport(raw_fn, pace_seconds=pace_seconds, retry_429_wait=retry_429_wait, retry_429_max=retry_429_max, sleep_fn=sleep_fn)
            prop = _LiveWSProposer(HTTPModelTransport("openai_compat", url, model, api_key=api_key, transport=paced), max_api_calls=max_api_calls)
            store, comp = (SkillStore(), SkillCompiler()) if m_name == "Apto-Memory-Live" else (None, None)
            mr = []
            for ep_idx, (svc, ver, flk) in enumerate(STREAM_12):
                r = _run_episode(prop, paced, store, comp, ws_root=ws_root, ep_idx=ep_idx, svc=svc, ver=ver, flake_op=flk, mode_label=m_name, model_label=model, max_api_calls=max_api_calls)
                mr.append(r); rows.append(r)
                if prop.last_http_status in (401, 403, 429): break
            if store is not None: saved_store = store
            tot_st = max(1, sum(r["steps"] for r in mr))
            summary[m_name] = {
                "solve_pct": round(100.0 * sum(r["solved"] for r in mr) / max(1, len(mr)), 2), "entries": len(mr),
                "api_calls": sum(r["api_calls"] for r in mr), "rejected_proposals": sum(r["rejected_proposals"] for r in mr),
                "prompt_tokens": sum(r["prompt_tokens"] for r in mr), "completion_tokens": sum(r["completion_tokens"] for r in mr),
                "total_tokens": sum(r["total_tokens"] for r in mr), "wall_ms": round(sum(r["wall_ms"] for r in mr), 3),
                "pace_sleep_ms": round(sum(r["pace_sleep_ms"] for r in mr), 3), "retries_429": paced.retries_429,
                "skill_steps_pct": round(100.0 * sum(r["skill_steps"] for r in mr) / tot_st, 2),
                "melts": sum(r["melts"] for r in mr), "noise_absorbed": sum(r["noise_absorbed"] for r in mr),
                "v1_retention_calls": sum(r["api_calls"] for r in mr if r["ep_idx"] in (9, 10) and r["schema_version"] == "v1"),
            }
    finally:
        if ws_root.exists(): shutil.rmtree(ws_root, ignore_errors=True)
    st_s, ap_s = summary["Stateless-Live"], summary["Apto-Memory-Live"]
    ap_s["call_reduction_pct"] = round(100.0 * (1.0 - ap_s["api_calls"] / max(1, st_s["api_calls"])), 2)
    ap_s["token_reduction_pct"] = round(100.0 * (1.0 - ap_s["total_tokens"] / max(1, st_s["total_tokens"])), 2)
    ap_s["latency_speedup_x"] = round(st_s["wall_ms"] / max(0.001, ap_s["wall_ms"]), 2)
    if output_path is not None: _write_jsonl(output_path, rows)
    if skills_out is not None and saved_store is not None: saved_store.save(skills_out)
    return {"summary": summary, "boot_ci": _compute_boot(rows), "rows": rows}


def run_cross_model(
    *, mode: str = "dry-run", live: bool = False, base_url: str = DEFAULT_URL,
    model_a: str = "qwen4-35b-a3b", model_b: str = "deepseek-v4.1-flash-1214",
    api_key_env: str = "DASHSCOPE_API_KEY", disable_thinking: bool = True, pace_seconds: float = 0.5,
    retry_429_wait: float = 20.0, retry_429_max: int = 3, max_api_calls: int = 60,
    output_path: Path | None = None, skills_a_out: Path | None = None, skills_out: Path | None = None,
    transport_override: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    if mode == "live" and not live: raise ValueError("REFUSED: --mode live requires --live.")
    if output_path is not None and output_path.exists(): raise FileExistsError(f"REFUSED: {output_path} exists.")
    api_key = "" if mode == "dry-run" else os.environ.get(api_key_env, "")
    if mode == "live" and not api_key: raise ValueError(f"Missing API key env var: {api_key_env}")
    url = base_url if mode == "live" else "http://local.invalid/v1"
    raw_fn = _wrap_disable_thinking(transport_override or (_mock_oai_ws_transport if mode == "dry-run" else None), disable_thinking)
    ws_root = REPO_ROOT / ".pytest_cache" / f"m2_cross_{os.getpid()}_{int(time.time()*1000)}"
    rows: list[dict[str, Any]] = []; store_a, store_b, comp = SkillStore(), SkillStore(), SkillCompiler()
    try:
        p_a = _PacedTransport(raw_fn, pace_seconds=pace_seconds, retry_429_wait=retry_429_wait, retry_429_max=retry_429_max, sleep_fn=sleep_fn)
        prop_a = _LiveWSProposer(HTTPModelTransport("openai_compat", url, model_a, api_key=api_key, transport=p_a), max_api_calls=max_api_calls)
        p_b = _PacedTransport(raw_fn, pace_seconds=pace_seconds, retry_429_wait=retry_429_wait, retry_429_max=retry_429_max, sleep_fn=sleep_fn)
        prop_b = _LiveWSProposer(HTTPModelTransport("openai_compat", url, model_b, api_key=api_key, transport=p_b), max_api_calls=max_api_calls)
        null_p = _NullProposer()
        p2_tmp = skills_a_out if skills_a_out is not None else (ws_root / "qwen_tmp.jsonl")
        for ep_idx, (phase, svc, ver, flk) in enumerate(CROSS_SCHEDULE):
            if phase == "phase1_model_a":
                r = _run_episode(prop_a, p_a, store_a, comp, ws_root=ws_root, ep_idx=ep_idx, svc=svc, ver=ver, flake_op=flk, mode_label="Cross-Model-Live", model_label=model_a, max_api_calls=max_api_calls, phase=phase)
                store_a.save(p2_tmp); store_b.load(p2_tmp)
            elif phase == "phase2_no_model":
                r = _run_episode(null_p, None, store_b, comp, ws_root=ws_root, ep_idx=ep_idx, svc=svc, ver=ver, flake_op=flk, mode_label="Cross-Model-Live", model_label="NONE", max_api_calls=0, phase=phase)
            else:
                r = _run_episode(prop_b, p_b, store_b, comp, ws_root=ws_root, ep_idx=ep_idx, svc=svc, ver=ver, flake_op=flk, mode_label="Cross-Model-Live", model_label=model_b, max_api_calls=max_api_calls, phase=phase)
            rows.append(r)
            if r["http_status"] in (401, 403, 429): break
    finally:
        if ws_root.exists(): shutil.rmtree(ws_root, ignore_errors=True)
    if output_path is not None: _write_jsonl(output_path, rows)
    if skills_out is not None: store_b.save(skills_out)
    return {"rows": rows, "phase2_calls": sum(r["api_calls"] for r in rows if r["phase"] == "phase2_no_model"), "v1_ret_calls": sum(r["api_calls"] for r in rows if r["service"] == "svc_08"), "v2_xfer_calls": sum(r["api_calls"] for r in rows if r["service"] == "svc_09")}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=("replicate", "cross-model"), required=True)
    p.add_argument("--mode", choices=("dry-run", "live"), default="dry-run"); p.add_argument("--live", action="store_true")
    p.add_argument("--base-url", default=DEFAULT_URL); p.add_argument("--model", default="qwen4-35b-a3b")
    p.add_argument("--model-a", default="qwen4-35b-a3b"); p.add_argument("--model-b", default="deepseek-v4.1-flash-1214")
    p.add_argument("--api-key-env", default="DASHSCOPE_API_KEY"); p.add_argument("--disable-thinking", action="store_true")
    p.add_argument("--pace-seconds", type=float, default=0.5); p.add_argument("--max-api-calls", type=int, default=120)
    p.add_argument("--output", default=""); p.add_argument("--skills-a-out", default=""); p.add_argument("--skills-out", default="")
    a = p.parse_args()
    if a.mode == "live":
        bat, procs = _hardware_check()
        if bat != 2: raise SystemExit(f"ABORT: BatteryStatus={bat} (must be 2)")
        if procs > 1: raise SystemExit(f"ABORT: PythonProcs={procs}")
    kw = {"mode": a.mode, "live": a.live, "base_url": a.base_url, "api_key_env": a.api_key_env, "disable_thinking": a.disable_thinking, "pace_seconds": a.pace_seconds, "max_api_calls": a.max_api_calls, "output_path": (Path(a.output) if a.output else None), "skills_out": (Path(a.skills_out) if a.skills_out else None)}
    res = run_replicate(model=a.model, **kw) if a.task == "replicate" else run_cross_model(model_a=a.model_a, model_b=a.model_b, skills_a_out=(Path(a.skills_a_out) if a.skills_a_out else None), **kw)
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=2, sort_keys=True))
    for r in res["rows"]:
        print(f"  {r['phase'] or r['mode']:16s} ep={r['ep_idx']} {r['service']} {r['schema_version']} m={r['model']} sol={int(r['solved'])} api={r['api_calls']} rej={r['rejected_proposals']} tok={r['total_tokens']:5d} wall={r['wall_ms']:7.1f} slp={r['pace_sleep_ms']:6.1f} mlt={r['melts']} na={r['noise_absorbed']} http={r['http_status']}")


if __name__ == "__main__":
    main()
