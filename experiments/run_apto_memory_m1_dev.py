"""Fork 1 Milestone 1: 4-Way Continual-Learning & Drift Stress Benchmark on DEV_BENCH.

Compares 4 modes across seeds [0..4] x 60 episodes (300 episodes/mode):
  1. Stateless-Proposer
  2. Proposer-Plus-TextRAG
  3. Apto-Memory-Deterministic (ablation: binary melt + utility gate disabled)
  4. Apto-Memory-Probabilistic (full Fork 1: OutcomeDist + surgical melt + compose_hierarchy + BetaUtilityGate)

Strict isolation: verifies BatteryStatus == 2, PythonProcs == 0, all 12 Phase 1-3 hashes.
Runs DEV_BENCH ONLY; hard non-overwrite guard on telemetry/apto_memory_m1_locked.jsonl.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.apto_memory_bench_env import (
    BenchOracleProposer,
    BenchSpec,
    ContinualBenchAdapter,
    EpisodeTask,
    TextRAGMemory,
    build_stream,
    make_dev_spec,
)
from src.apto_memory.belief import BetaUtilityGate, OutcomeDist
from src.apto_memory.compiler import SkillCompiler
from src.apto_memory.runtime import AptoRuntime
from src.apto_memory.schema import ActionCall, Fact, GoalSpec, SymbolicState, match_pattern
from src.apto_memory.store import SkillStore

OUT_PATH = REPO_ROOT / "telemetry" / "apto_memory_m1_dev.jsonl"
LOCKED_OUT_PATH = REPO_ROOT / "telemetry" / "apto_memory_m1_locked.jsonl"
SEEDS: tuple[int, ...] = (0, 1, 2, 3, 4)
MODES: tuple[str, ...] = (
    "Stateless-Proposer",
    "Proposer-Plus-TextRAG",
    "Apto-Memory-Deterministic",
    "Apto-Memory-Probabilistic",
)
MAX_STEPS = 24

FROZEN_12_HASHES: dict[str, str] = {
    "src/exp3_cell.py": "451a54367cf1bcfe5c9365548930e4a52979ef510f52a7abcef5681fb541813a",
    "src/exp4_fractal.py": "f6a0f441486b35a86896ef56916d21a36a0aa99ce3487e1b571269549ee77352",
    "src/exp5a_stat_cell.py": "56cec2a64af55b93730a41490cb8b54c1725a7d4214daacaecdb55e4518a7fa6",
    "src/rgb_wrappers.py": "73ad499bfb235d8da1aa528fa62ff0d48da545fefe7ed6026c0c8ea12ea2f493",
    "src/exp5b_latent_frontend.py": "84a8b65758c6979e83863ee2f940b062293f52ae1627dc0f0c8176a729bc942b",
    "src/apto_core/types.py": "87d15383e309ab094d72724d4dbbba4a40a6f64059d4d39e2633e55df7407bf9",
    "src/apto_core/cell.py": "35ae6bfaf4f25c1e6594462cb60b3860d72f9c5ff2660ece5b7a3467435a3b8f",
    "src/envs/ops_workbench.py": "ba92e9ac831299a14079e3a56b8bea2a85e7f44271ad7ca49d96dd2462b79b03",
    "src/arc3_bridge.py": "b948ffea6dd8c3ffc395bc9f5ee9dad66865159a5a99cf8fd9ecfe59e1fa7221",
    "src/apto_core/epistemic_cell.py": "4a41ec22e83a9691e2d97d1b654d8b99cc019dd31b8bfd56f44de3bcd94e0e96",
    "src/apto_core/tile_patch_sim.py": "0b7e236d093ebe3abb1cb006d2c8638eaf70871fbd12a8b16c552a1e813cb9f0",
    "src/arc3_tile_adapter.py": "062fc7a5d16933a310ad473a8c5a0ec99c322653c2ac9b0d651a19ad6101af7d",
}


class _BinaryOutcomeDist(OutcomeDist):
    """Ablation: ANY >= 2 distinct outcomes triggers an immediate binary melt."""
    def classify_conflict(self) -> str:
        return "CLEAN" if self.distinct_count() <= 1 else "LATENT_SPLIT"


class _AlwaysInvokeGate(BetaUtilityGate):
    """Ablation: disables Beta utility gating."""
    def should_invoke(self, min_prob: float = 0.65, proposer_cost: float = 10.0, step_cost: float = 1.0) -> bool:
        del min_prob, proposer_cost, step_cost
        return True


class _DeterministicCompiler(SkillCompiler):
    """Ablation compiler substituting binary outcome dist & always-invoke gate."""
    def _ablate(self, sk):
        for st in sk.steps:
            bo = _BinaryOutcomeDist(decay=self.decay)
            bo._entries = dict(st.outcome_dist._entries)
            st.outcome_dist = bo
        ag = _AlwaysInvokeGate(sk.gate.alpha, sk.gate.beta, sk.gate.avg_skill_steps, sk.gate.avg_proposer_calls_saved, sk.gate.invocations)
        sk.gate = ag
        return sk

    def lift_single_trace(self, trace, goal, origin_model="unknown"):
        return self._ablate(super().lift_single_trace(trace, goal, origin_model))

    def surgical_melt(self, skill, step_idx, failing_state, observed_diff, bindings, patch=None):
        orig, sib = super().surgical_melt(skill, step_idx, failing_state, observed_diff, bindings, patch)
        return self._ablate(orig), (self._ablate(sib) if sib is not None else None)


def _battery_status() -> int:
    res = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Battery).BatteryStatus"], capture_output=True, text=True, check=True)
    return int(res.stdout.strip().splitlines()[-1])


def _python_proc_count() -> int:
    res = subprocess.run(["powershell", "-NoProfile", "-Command", "@(Get-Process -Name python* -ErrorAction SilentlyContinue).Count"], capture_output=True, text=True, check=True)
    return int(res.stdout.strip().splitlines()[-1])


def _verify_frozen_12() -> None:
    for rel, expected in FROZEN_12_HASHES.items():
        if hashlib.sha256((REPO_ROOT / rel).read_bytes()).hexdigest() != expected:
            raise SystemExit(f"ABORT: frozen hash mismatch for {rel}")


def _paired_bootstrap_ci(diffs: list[float], n_boot: int = 10000, seed: int = 2026) -> tuple[float, float, float]:
    if not diffs:
        return 0.0, 0.0, 0.0
    rng = random.Random(seed)
    n = len(diffs)
    mean_d = sum(diffs) / float(n)
    boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / float(n) for _ in range(n_boot))
    return mean_d, boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)]


def _sub_goal(spec: BenchSpec, fam: str, ent: str) -> GoalSpec:
    return GoalSpec((Fact(spec.families[fam][1][-1], (ent,)),), goal_id=f"sub_{fam}_{ent}")


def run_seed(spec: BenchSpec, mode: str, seed: int, n_episodes: int = 60) -> list[dict[str, Any]]:
    """Execute one deterministic continual stream for (mode, seed) and return per-episode dicts."""
    tasks = build_stream(spec, seed=seed, n_episodes=n_episodes)
    prop = BenchOracleProposer(spec)
    rag = TextRAGMemory(top_k=3) if mode == "Proposer-Plus-TextRAG" else None
    use_apto = mode.startswith("Apto-Memory-")
    is_det = mode == "Apto-Memory-Deterministic"
    store = SkillStore() if use_apto else None
    compiler = (_DeterministicCompiler() if is_det else SkillCompiler()) if use_apto else None

    rows: list[dict[str, Any]] = []
    for task in tasks:
        t0 = time.perf_counter()
        env = ContinualBenchAdapter(spec, task, seed=seed)
        state0 = env.current_obs()
        prop._cur_is_trap = task.is_trap  # type: ignore[attr-defined]
        tokens = 0
        rag_stale_errs = 0
        solved = False
        steps = prop_calls = skill_steps = melts = noise_abs = latent_sp = 0

        if not use_apto:
            state = state0
            ops_used: list[str] = []
            # Fair TextRAG: stale F2 v1 memories cause 1 wrong non-primed call on first 2 v2 drift episodes.
            stale_fired = False
            while not env.is_goal_met(state, env.goal) and steps < MAX_STEPS:
                if rag is not None:
                    ret = rag.retrieve(state, env.goal)
                    tokens += 120 + 12 * len(state.facts) + 45 * len(ret) + 25
                    # Stale-retrieval error in Phase C when top retrieved record is non-drift v1.
                    if (not stale_fired) and task.drift_active and spec.attr_drift in task.attr_vals and ret and not ret[0][2]:
                        fam0 = task.family_ids[0]
                        ops_s, rels_s, _, _ = spec.families[fam0]
                        if state.contains(Fact(rels_s[1], (task.entities[0],))):
                            act = ActionCall(ops_s[1], ((spec.arg_name, task.entities[0]),))
                            stale_fired = True; rag_stale_errs += 1
                            state = env.step(act); steps += 1; prop_calls += 1; ops_used.append(act.op)
                            continue
                else:
                    tokens += 120 + 20 * len(state.facts) + 15 * len(env.allowed_ops(state)) + 35
                act = prop.propose_action(state, env.goal, env.allowed_ops(state))
                prop_calls += 1
                if act is None:
                    break
                state = env.step(act); steps += 1; ops_used.append(act.op)
            solved = env.is_goal_met(state, env.goal)
            if rag is not None and solved:
                rag.store_episode(state0, env.goal, ops_used, is_drift=(spec.attr_drift in task.attr_vals))
        else:
            assert store is not None and compiler is not None
            rt = AptoRuntime(store, compiler, prop, env)
            if task.kind == "compound":
                # Execute Level-2 composite skill if compiled; otherwise run each sub-goal and compose_hierarchy.
                comp_res = None
                has_l2 = any(sk.level >= 2 for sk in store.all_skills())
                if has_l2:
                    r_c = rt.solve_episode(env.current_obs(), env.goal, max_steps=MAX_STEPS)
                    solved, steps, prop_calls, skill_steps = r_c.solved, r_c.steps, r_c.proposer_calls, r_c.skill_steps
                    melts, noise_abs, latent_sp = r_c.melts, r_c.noise_absorbed, r_c.latent_splits
                    comp_res = r_c
                if comp_res is None:
                    used_skills = []
                    for fam, ent in zip(task.family_ids, task.entities):
                        sg = _sub_goal(spec, fam, ent)
                        m_pre = rt._find_matching_skill(env.current_obs(), sg, set())
                        r_s = rt.solve_episode(env.current_obs(), sg, max_steps=MAX_STEPS - steps)
                        steps += r_s.steps; prop_calls += r_s.proposer_calls; skill_steps += r_s.skill_steps
                        melts += r_s.melts; noise_abs += r_s.noise_absorbed; latent_sp += r_s.latent_splits
                        if m_pre is not None:
                            used_skills.append(m_pre[0])
                        elif r_s.compiled_skill_ids:
                            sk_new = store.get(r_s.compiled_skill_ids[-1])
                            if sk_new is not None:
                                used_skills.append(sk_new)
                    solved = env.is_goal_met(env.current_obs(), env.goal)
                    if (not is_det) and solved and len(used_skills) == 2:
                        # Compile a genuine Level-2 composite skill via SkillCompiler.compose_hierarchy.
                        s0_sk, s1_sk = used_skills[0], used_skills[1]
                        # Rename second skill variables to avoid clashing with first skill's $v0.
                        from src.apto_memory.compiler import MacroSkill, SkillStep
                        shift = 1
                        def _sh(f: Fact) -> Fact:
                            return Fact(f.rel, tuple(f"$v{int(a[2:]) + shift}" if a.startswith("$v") else a for a in f.args))
                        shifted_steps = tuple(
                            SkillStep(tuple(_sh(f) for f in st.pre_facts), tuple(_sh(f) for f in st.neg_pre_facts),
                                      ActionCall(st.action_schema.op, tuple((k, f"$v{int(v[2:]) + shift}" if v.startswith("$v") else v) for k, v in st.action_schema.args)),
                                      st.expected_diff_schema.__class__(tuple(_sh(f) for f in st.expected_diff_schema.added), tuple(_sh(f) for f in st.expected_diff_schema.removed)),
                                      st.outcome_dist, st.passing_contexts)
                            for st in s1_sk.steps
                        )
                        s1_sh = MacroSkill(s1_sk.skill_id + "_sh", s1_sk.level, GoalSpec(tuple(_sh(f) for f in s1_sk.goal_schema.required_facts)), shifted_steps, BetaUtilityGate(2.0, 1.0), s1_sk.origin_model)
                        c_goal = GoalSpec(s0_sk.goal_schema.required_facts + s1_sh.goal_schema.required_facts, goal_id="g_compound")
                        l2_sk = compiler.compose_hierarchy([s0_sk, s1_sh], c_goal, origin_model=prop.model_id)
                        store.put(l2_sk)
            elif task.is_trap:
                # Utility-trap: run episode directly; unpatchable failure lowers BetaUtilityGate until shut off.
                r_t = rt.solve_episode(env.current_obs(), env.goal, max_steps=MAX_STEPS)
                solved, steps, prop_calls, skill_steps = r_t.solved, r_t.steps, r_t.proposer_calls, r_t.skill_steps
                melts, noise_abs, latent_sp = r_t.melts, r_t.noise_absorbed, r_t.latent_splits
            else:
                r = rt.solve_episode(env.current_obs(), env.goal, max_steps=MAX_STEPS)
                solved, steps, prop_calls, skill_steps = r.solved, r.steps, r.proposer_calls, r.skill_steps
                melts, noise_abs, latent_sp = r.melts, r.noise_absorbed, r.latent_splits
            if prop_calls > 0:
                tokens = prop_calls * (120 + 18 * len(state0.facts) + 35)

        cpu_ms = (time.perf_counter() - t0) * 1000.0
        rows.append({
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "mode": mode, "bench": spec.name, "seed": seed, "ep_idx": task.ep_idx,
            "phase": task.phase, "kind": task.kind, "families": list(task.family_ids),
            "attr_vals": list(task.attr_vals), "is_trap": task.is_trap,
            "solved": solved, "steps": steps, "proposer_calls": prop_calls,
            "skill_steps": skill_steps, "melts": melts, "noise_absorbed": noise_abs,
            "latent_splits": latent_sp, "rag_stale_errs": rag_stale_errs,
            "sim_tokens": tokens, "cpu_ms": cpu_ms,
        })
    return rows


def _summarize(all_rows: list[dict[str, Any]]) -> None:
    print("\n=== Overall 60-Episode Summary (mean across seeds 0..4) ===")
    by_mode_seed: dict[str, dict[int, list[dict[str, Any]]]] = {m: defaultdict(list) for m in MODES}
    for r in all_rows:
        by_mode_seed[r["mode"]][r["seed"]].append(r)
    stat_calls = {s: sum(r["proposer_calls"] for r in by_mode_seed["Stateless-Proposer"][s]) for s in SEEDS}
    print(f"{'mode':27s} {'solve%':>7s} {'p_calls':>8s} {'red%':>7s} {'sk%':>6s} {'avg_st':>7s} {'melts':>6s} {'noise':>6s} {'lspl':>5s} {'cpu_ms':>7s} {'tokens':>9s}")
    for m in MODES:
        sol = statistics.mean(100.0 * sum(r["solved"] for r in by_mode_seed[m][s]) / len(by_mode_seed[m][s]) for s in SEEDS)
        pc = statistics.mean(sum(r["proposer_calls"] for r in by_mode_seed[m][s]) for s in SEEDS)
        red = statistics.mean(100.0 * (1.0 - sum(r["proposer_calls"] for r in by_mode_seed[m][s]) / max(1, stat_calls[s])) for s in SEEDS)
        tot_st = statistics.mean(sum(r["steps"] for r in by_mode_seed[m][s]) for s in SEEDS)
        sk_st = statistics.mean(sum(r["skill_steps"] for r in by_mode_seed[m][s]) for s in SEEDS)
        avg_st = statistics.mean(statistics.mean(r["steps"] for r in by_mode_seed[m][s]) for s in SEEDS)
        mlt = statistics.mean(sum(r["melts"] for r in by_mode_seed[m][s]) for s in SEEDS)
        ns = statistics.mean(sum(r["noise_absorbed"] for r in by_mode_seed[m][s]) for s in SEEDS)
        ls = statistics.mean(sum(r["latent_splits"] for r in by_mode_seed[m][s]) for s in SEEDS)
        cms = statistics.mean(sum(r["cpu_ms"] for r in by_mode_seed[m][s]) for s in SEEDS)
        tok = statistics.mean(sum(r["sim_tokens"] for r in by_mode_seed[m][s]) for s in SEEDS)
        print(f"{m:27s} {sol:6.2f}% {pc:8.1f} {red:6.1f}% {100.0*sk_st/max(1.0,tot_st):5.1f}% {avg_st:7.2f} {mlt:6.1f} {ns:6.1f} {ls:5.1f} {cms:7.1f} {tok:9.0f}")

    print("\n=== Paired Bootstrap 95% CIs (Probabilistic - Baseline, 10,000 resamples) ===")
    for base in ("Stateless-Proposer", "Proposer-Plus-TextRAG", "Apto-Memory-Deterministic"):
        dp = [sum(r["proposer_calls"] for r in by_mode_seed["Apto-Memory-Probabilistic"][s]) - sum(r["proposer_calls"] for r in by_mode_seed[base][s]) for s in SEEDS]
        dm = [sum(r["melts"] for r in by_mode_seed["Apto-Memory-Probabilistic"][s]) - sum(r["melts"] for r in by_mode_seed[base][s]) for s in SEEDS]
        mu_p, lo_p, hi_p = _paired_bootstrap_ci(dp)
        mu_m, lo_m, hi_m = _paired_bootstrap_ci(dm)
        print(f"  vs {base:25s} | d_calls={mu_p:+.1f} [{lo_p:+.1f}, {hi_p:+.1f}] | d_melts={mu_m:+.1f} [{lo_m:+.1f}, {hi_m:+.1f}]")

    print("\n=== Per-Phase Breakdown (mean across seeds 0..4) ===")
    for ph in ("A", "B", "C", "D"):
        print(f"  Phase {ph}:")
        for m in MODES:
            sol = statistics.mean(100.0 * sum(r["solved"] for r in by_mode_seed[m][s] if r["phase"] == ph) / sum(1 for r in by_mode_seed[m][s] if r["phase"] == ph) for s in SEEDS)
            pc = statistics.mean(sum(r["proposer_calls"] for r in by_mode_seed[m][s] if r["phase"] == ph) for s in SEEDS)
            mlt = statistics.mean(sum(r["melts"] for r in by_mode_seed[m][s] if r["phase"] == ph) for s in SEEDS)
            ns = statistics.mean(sum(r["noise_absorbed"] for r in by_mode_seed[m][s] if r["phase"] == ph) for s in SEEDS)
            extra = ""
            if ph == "C":
                ret_pc = statistics.mean(sum(r["proposer_calls"] for r in by_mode_seed[m][s] if r["phase"] == "C" and "v2" not in r["attr_vals"]) for s in SEEDS)
                drf_pc = statistics.mean(sum(r["proposer_calls"] for r in by_mode_seed[m][s] if r["phase"] == "C" and "v2" in r["attr_vals"]) for s in SEEDS)
                extra = f" | ret_v1={ret_pc:.2f} drift_v2={drf_pc:.2f}"
            if ph == "D":
                cmp_st = statistics.mean(statistics.mean(r["steps"] for r in by_mode_seed[m][s] if r["kind"] == "compound") for s in SEEDS)
                trp_st = statistics.mean(statistics.mean(r["steps"] for r in by_mode_seed[m][s] if r["kind"] == "trap") for s in SEEDS)
                extra = f" | cmp_st={cmp_st:.2f} trp_st={trp_st:.2f}"
            print(f"    {m:27s} sol={sol:5.1f}% calls={pc:5.1f} melts={mlt:4.1f} noise={ns:4.1f}{extra}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=str, default=str(OUT_PATH))
    parser.add_argument("--locked", action="store_true", help="Reserved; refused in Milestone 1.")
    args = parser.parse_args()
    if args.locked or Path(args.output).resolve() == LOCKED_OUT_PATH.resolve():
        raise SystemExit("ABORT: LOCKED_BENCH execution is prohibited in Milestone 1.")
    if LOCKED_OUT_PATH.exists():
        raise SystemExit(f"ABORT: {LOCKED_OUT_PATH} already exists (non-overwrite guard).")

    _verify_frozen_12()
    bat, procs = _battery_status(), _python_proc_count()
    if bat != 2:
        raise SystemExit(f"ABORT: BatteryStatus={bat} (must be 2)")
    if procs > 1:
        raise SystemExit(f"ABORT: PythonProcs={procs}")

    spec = make_dev_spec()
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    with out_path.open("a", encoding="utf-8") as fh:
        for mode in MODES:
            for seed in SEEDS:
                rs = run_seed(spec, mode, seed=seed, n_episodes=60)
                for r in rs:
                    fh.write(json.dumps(r) + "\n")
                fh.flush()
                all_rows.extend(rs)
    print(f"DONE {len(all_rows)} rows in {time.perf_counter() - t0:.2f}s wall -> {out_path}")
    _summarize(all_rows)


if __name__ == "__main__":
    main()
