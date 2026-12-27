"""Recompute and verify every published metric and 10k paired bootstrap CI from sealed JSONLs."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import random
import sys
from typing import Any

BENCH_DIR = Path(__file__).resolve().parents[1] / "benchmarks"
CHECKSUMS_FILE = BENCH_DIR / "checksums.sha256"


def _load_jsonl(rel: str) -> list[dict[str, Any]]:
    path = BENCH_DIR / rel
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _verify_checksums() -> list[str]:
    errors: list[str] = []
    if not CHECKSUMS_FILE.exists():
        return [f"Missing checksums file: {CHECKSUMS_FILE}"]
    for line in CHECKSUMS_FILE.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected, rel = line.split()
        target = BENCH_DIR / rel
        if not target.exists():
            errors.append(f"MISSING {rel}")
            continue
        actual = hashlib.sha256(target.read_bytes()).hexdigest()
        if actual != expected:
            errors.append(f"SHA256 MISMATCH {rel}: {actual} != {expected}")
    return errors


def _paired_boot_ci(diffs: list[float], n_boot: int = 10000, seed: int = 2026) -> tuple[float, float, float]:
    rng, n = random.Random(seed), len(diffs)
    bs = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / float(n) for _ in range(n_boot))
    return sum(diffs) / float(n), bs[int(0.025 * n_boot)], bs[int(0.975 * n_boot)]


def _summarize_m1_locked() -> dict[str, Any]:
    rows = _load_jsonl("telemetry/apto_memory_m1_locked.jsonl")
    by_mode: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_mode.setdefault(r["mode"], []).append(r)
    out: dict[str, Any] = {"n_rows": len(rows), "modes": {}}
    for mode in sorted(by_mode):
        rs = by_mode[mode]
        p_b = [r for r in rs if r["phase"] == "B"]
        p_c = [r for r in rs if r["phase"] == "C"]
        p_d = [r for r in rs if r["phase"] == "D"]
        out["modes"][mode] = {
            "n": len(rs),
            "solve_pct": round(100.0 * sum(r["solved"] for r in rs) / len(rs), 2),
            "calls": sum(r["proposer_calls"] for r in rs),
            "sim_tokens": sum(r["sim_tokens"] for r in rs),
            "skill_steps_pct": round(100.0 * sum(r["skill_steps"] for r in rs) / max(1, sum(r["steps"] for r in rs)), 2),
            "phase_b_calls": sum(r["proposer_calls"] for r in p_b),
            "phase_b_noise_abs": sum(r["noise_absorbed"] for r in p_b),
            "phase_b_melts": sum(r["melts"] for r in p_b),
            "phase_c_solve_pct": round(100.0 * sum(r["solved"] for r in p_c) / max(1, len(p_c)), 2),
            "phase_c_calls": sum(r["proposer_calls"] for r in p_c),
            "phase_c_melts": sum(r["melts"] for r in p_c),
            "phase_c_rag_stale": sum(r["rag_stale_errs"] for r in p_c),
            "phase_d_calls": sum(r["proposer_calls"] for r in p_d),
            "phase_d_solve_pct": round(100.0 * sum(r["solved"] for r in p_d) / max(1, len(p_d)), 2),
            "cpu_ms_total": round(sum(r["cpu_ms"] for r in rs), 2),
        }
    # Paired bootstrap per seed (Apto-Memory-Probabilistic - Stateless-Proposer)
    seeds = sorted({r["seed"] for r in rows})
    diffs_calls, diffs_tok = [], []
    for s in seeds:
        st_c = sum(r["proposer_calls"] for r in by_mode["Stateless-Proposer"] if r["seed"] == s)
        ap_c = sum(r["proposer_calls"] for r in by_mode["Apto-Memory-Probabilistic"] if r["seed"] == s)
        st_t = sum(r["sim_tokens"] for r in by_mode["Stateless-Proposer"] if r["seed"] == s)
        ap_t = sum(r["sim_tokens"] for r in by_mode["Apto-Memory-Probabilistic"] if r["seed"] == s)
        diffs_calls.append(float(ap_c - st_c))
        diffs_tok.append(float(ap_t - st_t))
    out["boot_prob_vs_stateless_per_seed"] = {
        "calls": [round(x, 2) for x in _paired_boot_ci(diffs_calls)],
        "sim_tokens": [round(x, 2) for x in _paired_boot_ci(diffs_tok)],
    }
    return out


def _summarize_live_ws(rel: str) -> dict[str, Any]:
    rows = _load_jsonl(rel)
    by_m: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_m.setdefault(r["mode"], []).append(r)
    st, ap = by_m["Stateless-Live"], by_m["Apto-Memory-Live"]
    res: dict[str, Any] = {}
    for lbl, rs in (("Stateless-Live", st), ("Apto-Memory-Live", ap)):
        res[lbl] = {
            "n": len(rs),
            "solve_pct": round(100.0 * sum(r["solved"] for r in rs) / len(rs), 2),
            "api_calls": sum(r["api_calls"] for r in rs),
            "rejected": sum(r["rejected_proposals"] for r in rs),
            "total_tokens": sum(r["total_tokens"] for r in rs),
            "wall_ms": round(sum(r["wall_ms"] for r in rs), 1),
            "pace_sleep_ms": round(sum(r["pace_sleep_ms"] for r in rs), 1),
            "skill_steps_pct": round(100.0 * sum(r["skill_steps"] for r in rs) / max(1, sum(r["steps"] for r in rs)), 2),
            "melts": sum(r["melts"] for r in rs),
            "noise_absorbed": sum(r["noise_absorbed"] for r in rs),
            "v1_ret_calls": sum(r["api_calls"] for r in rs if r["ep_idx"] in (9, 10) and r["schema_version"] == "v1"),
        }
    st_s, ap_s = res["Stateless-Live"], res["Apto-Memory-Live"]
    res["call_reduction_pct"] = round(100.0 * (1.0 - ap_s["api_calls"] / max(1, st_s["api_calls"])), 2)
    res["token_reduction_pct"] = round(100.0 * (1.0 - ap_s["total_tokens"] / max(1, st_s["total_tokens"])), 2)
    res["speedup_x"] = round(st_s["wall_ms"] / max(0.001, ap_s["wall_ms"]), 2)
    by_me = {(r["mode"], r["ep_idx"]): r for r in rows}
    eps = sorted({r["ep_idx"] for r in st})
    res["boot_95ci"] = {
        k: [round(x, 2) for x in _paired_boot_ci([float(by_me[("Apto-Memory-Live", e)][k] - by_me[("Stateless-Live", e)][k]) for e in eps])]
        for k in ("api_calls", "total_tokens", "wall_ms")
    }
    return res


def _summarize_cross() -> dict[str, Any]:
    rows = sorted(_load_jsonl("telemetry/apto_memory_m2_live_cross_qwen_to_deepseek.jsonl"), key=lambda r: r["ep_idx"])
    return {
        "solved": sum(r["solved"] for r in rows),
        "n": len(rows),
        "total_calls": sum(r["api_calls"] for r in rows),
        "total_tokens": sum(r["total_tokens"] for r in rows),
        "phase2_calls": sum(r["api_calls"] for r in rows if r["phase"] == "phase2_no_model"),
        "v1_ret_calls": sum(r["api_calls"] for r in rows if r["ep_idx"] == 8 and r["schema_version"] == "v1"),
        "episodes": [
            {k: r[k] for k in ("ep_idx", "phase", "service", "schema_version", "flake_op", "model", "solved", "api_calls", "total_tokens", "wall_ms", "melts", "noise_absorbed", "steps", "skill_steps")}
            for r in rows
        ],
    }


def _summarize_bfcl(rel: str) -> dict[str, Any]:
    rows = _load_jsonl(rel)
    by_m: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_m.setdefault(r["mode"], []).append(r)
    res: dict[str, Any] = {}
    for m in ("Stateless-Live", "Apto-Memory-Live"):
        rs = by_m[m]
        res[m] = {
            "n": len(rs),
            "pass_pct": round(100.0 * sum(r["bfcl_official_pass"] for r in rs) / len(rs), 2),
            "api_calls": sum(r["api_calls"] for r in rs),
            "primitive_calls": sum(r["primitive_tool_calls"] for r in rs),
            "macro_invocations": sum(r["macro_invocations"] for r in rs),
            "rejected": sum(r["rejected_proposals"] for r in rs),
            "prompt_tokens": sum(r["prompt_tokens"] for r in rs),
            "cached_tokens": sum(r["cached_tokens"] for r in rs),
            "completion_tokens": sum(r["completion_tokens"] for r in rs),
            "total_tokens": sum(r["total_tokens"] for r in rs),
            "wall_ms": round(sum(r["wall_ms"] for r in rs), 1),
            "pace_sleep_ms": round(sum(r["pace_sleep_ms"] for r in rs), 1),
        }
    st_s, ap_s = res["Stateless-Live"], res["Apto-Memory-Live"]
    res["call_reduction_pct"] = round(100.0 * (1.0 - ap_s["api_calls"] / max(1, st_s["api_calls"])), 2)
    res["token_reduction_pct"] = round(100.0 * (1.0 - ap_s["total_tokens"] / max(1, st_s["total_tokens"])), 2)
    by_me = {(r["mode"], r["entry_id"]): r for r in rows}
    eids = sorted({r["entry_id"] for r in by_m["Stateless-Live"] if ("Apto-Memory-Live", r["entry_id"]) in by_me})
    res["boot_95ci"] = {
        k: [round(x, 3) for x in _paired_boot_ci([float(by_me[("Apto-Memory-Live", e)][k] - by_me[("Stateless-Live", e)][k]) for e in eids])]
        for k in ("api_calls", "total_tokens", "wall_ms")
    }
    return res


def main() -> int:
    errs = _verify_checksums()
    if errs:
        print("CHECKSUM VERIFICATION FAILED:", *errs, sep="\n  ")
        return 1
    report = {
        "checksums_ok": True,
        "m1_locked": _summarize_m1_locked(),
        "live_workspace": {
            "gemini-3.5-flash-lite": _summarize_live_ws("telemetry/apto_memory_m2_live_gemini_3_5_flash_lite.jsonl"),
            "qwen4-35b-a3b": _summarize_live_ws("telemetry/apto_memory_m2_live_qwen4_35b_a3b.jsonl"),
            "deepseek-v4.1-flash-1214": _summarize_live_ws("telemetry/apto_memory_m2_live_deepseek_v4_1_flash.jsonl"),
        },
        "cross_vendor": _summarize_cross(),
        "bfcl_v4": {
            "qwen4-max": _summarize_bfcl("telemetry/bfcl_v4_qwen4max_dev20.jsonl"),
            "glm-5.4": _summarize_bfcl("telemetry/bfcl_v4_s2c_glm_5_4_dev20.jsonl"),
        },
    }
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
