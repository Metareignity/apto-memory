"""Self-contained kernel verification suite for the apto-memory release package."""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from apto_adapters import MockProposer, SymbolicSandboxAdapter
import apto_memory
from apto_memory import (
    ActionCall,
    AptoRuntime,
    BetaUtilityGate,
    EffectDiff,
    Fact,
    GoalSpec,
    OutcomeDist,
    PatchProposal,
    SkillCompiler,
    SkillStore,
    SymbolicState,
)
import src.apto_memory as src_apto_memory

STDLIB_FORBIDDEN = ("numpy", "torch", "openai", "anthropic", "google", "requests", "httpx", "minigrid", "arc_agi")


def test_compat_alias_identity_and_purity() -> None:
    """Top-level `apto_memory` aliases `src.apto_memory` identically; pure stdlib & zero hash()."""
    assert apto_memory.Fact is src_apto_memory.Fact
    assert apto_memory.AptoRuntime is src_apto_memory.AptoRuntime
    pkg_dir = Path(src_apto_memory.__file__).resolve().parent
    for p in sorted(pkg_dir.glob("*.py")):
        txt = p.read_text(encoding="utf-8")
        assert re.search(r"\bhash\(", txt) is None, f"hash() found in {p.name}"
        tree = ast.parse(txt)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                mods = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
                for m in mods:
                    for bad in STDLIB_FORBIDDEN:
                        assert bad not in m.lower(), f"Forbidden import {m} in {p.name}"


def test_variable_lifting_zero_call_transfer_and_persistence(tmp_path: Path) -> None:
    """Compile on alpha, persist SHA-256 JSONL, reload, solve omega at 0 proposer calls."""
    store, compiler, prop = SkillStore(), SkillCompiler(), MockProposer()
    env_a = SymbolicSandboxAdapter("alpha", extra_facts=(Fact("bg", ("noise_1",)),))
    goal_a = GoalSpec((Fact("done", ("alpha",)),), goal_id="g_alpha")
    r_a = AptoRuntime(store, compiler, prop, env_a).solve_episode(env_a.current_obs(), goal_a)
    assert r_a.solved and r_a.proposer_calls == 2 and len(r_a.compiled_skill_ids) == 1

    path = tmp_path / "skills.jsonl"
    store.save(path)
    reloaded = SkillStore()
    assert reloaded.load(path) == 1
    env_b = SymbolicSandboxAdapter("omega", extra_facts=(Fact("bg", ("noise_2",)),))
    goal_b = GoalSpec((Fact("done", ("omega",)),), goal_id="g_omega")
    r_b = AptoRuntime(reloaded, compiler, prop, env_b).solve_episode(env_b.current_obs(), goal_b)
    assert r_b.solved and r_b.proposer_calls == 0 and r_b.skill_steps == 2

    # Tampering breaks SHA-256 verification.
    raw = json.loads(path.read_text(encoding="utf-8").strip())
    raw["skill"]["origin_model"] = "tampered"
    path.write_text(json.dumps(raw) + "\n", encoding="utf-8")
    bad = SkillStore()
    try:
        bad.load(path)
    except ValueError as exc:
        assert "SHA-256" in str(exc)
    else:
        raise AssertionError("Expected ValueError on tampered SkillStore record")


def test_noise_vs_latent_split_and_surgical_melt() -> None:
    """OutcomeDist separates transient NOISE from LATENT_SPLIT; BetaUtilityGate gates low-p skills."""
    dist = OutcomeDist(decay=0.98)
    ok_d = EffectDiff((Fact("done", ("$v0",)),), ())
    err_d = EffectDiff((), ())
    for _ in range(5):
        dist.observe(ok_d)
    assert dist.classify_conflict() == "CLEAN"
    dist.observe(err_d)
    assert dist.classify_conflict() == "NOISE"
    dist.observe(err_d)
    assert dist.classify_conflict() == "LATENT_SPLIT"

    gate = BetaUtilityGate()
    assert gate.should_invoke(0.65, 10.0, 1.0)
    for _ in range(5):
        gate.record_outcome(False, 2, 0.0)
    assert not gate.should_invoke(0.65, 10.0, 1.0)


def test_dynamic_return_value_binding_in_runtime() -> None:
    """Multi-step skill binds a newly created step-0 output ID ($v1) for step-1."""
    class _DynEnv:
        def __init__(self, req_id: str, out_id: str) -> None:
            self.req_id, self.out_id = req_id, out_id
            self.st = SymbolicState((Fact("job", (req_id,)),))

        def observe(self, raw_obs: object) -> SymbolicState:
            return raw_obs if isinstance(raw_obs, SymbolicState) else self.st

        def allowed_ops(self, raw_obs: object) -> tuple[str, ...]:
            del raw_obs
            return ("spawn", "finish")

        def is_goal_met(self, raw_obs: object, goal: GoalSpec) -> bool:
            return goal.is_satisfied(self.observe(raw_obs))

        def step(self, act: ActionCall) -> SymbolicState:
            if act.op == "spawn":
                self.st = SymbolicState((Fact("spawned", (self.req_id, self.out_id)),))
            elif act.op == "finish" and act.arg_map().get("item") == self.out_id:
                self.st = SymbolicState((Fact("done", (self.req_id,)),))
            return self.st

    class _DynProp:
        model_id = "dyn-oracle"

        def propose_action(self, state: SymbolicState, goal: GoalSpec, allowed_ops: tuple[str, ...]) -> ActionCall:
            del allowed_ops
            req = goal.required_facts[0].args[0]
            for f in state.facts:
                if f.rel == "spawned":
                    return ActionCall("finish", (("item", f.args[1]),))
            return ActionCall("spawn", (("job", req),))

        def propose_patch(self, packet: object) -> PatchProposal | None:
            del packet
            return None

        def propose_goals(self, raw_obs: object) -> tuple[GoalSpec, ...]:
            del raw_obs
            return ()

        def score_state(self, raw_obs: object, goal: GoalSpec) -> float | None:
            del raw_obs, goal
            return None

    store, compiler, prop = SkillStore(), SkillCompiler(), _DynProp()
    e1 = _DynEnv("j1", "tok_111")
    r1 = AptoRuntime(store, compiler, prop, e1).solve_episode(e1.st, GoalSpec((Fact("done", ("j1",)),), goal_id="g1"))
    assert r1.solved and r1.proposer_calls == 2
    e2 = _DynEnv("j2", "tok_999")
    r2 = AptoRuntime(store, compiler, prop, e2).solve_episode(e2.st, GoalSpec((Fact("done", ("j2",)),), goal_id="g2"))
    assert r2.solved and r2.proposer_calls == 0 and r2.skill_steps == 2


def test_pythonhashseed_determinism() -> None:
    """Identical JSONL serialization across PYTHONHASHSEED=1 and 999."""
    code = (
        "from apto_adapters import MockProposer, SymbolicSandboxAdapter\n"
        "from apto_memory import AptoRuntime, Fact, GoalSpec, SkillCompiler, SkillStore\n"
        "st, cp, pr = SkillStore(), SkillCompiler(), MockProposer()\n"
        "e = SymbolicSandboxAdapter('svc')\n"
        "AptoRuntime(st, cp, pr, e).solve_episode(e.current_obs(), GoalSpec((Fact('done',('svc',)),), goal_id='g'))\n"
        "print(st.serialize_jsonl(), end='')\n"
    )
    outs = []
    for seed in ("1", "999"):
        env = dict(os.environ)
        env["PYTHONHASHSEED"] = seed
        outs.append(subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout)
    assert outs[0] == outs[1] and outs[0]
