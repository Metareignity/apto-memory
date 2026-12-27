"""Offline zero-key quickstart: cold start -> 0-call transfer -> flake -> surgical melt -> v1 retention."""

from __future__ import annotations

from pathlib import Path
import shutil
import tempfile
import time

from apto_adapters.workspace_cli_adapter import WorkspaceCLIAdapter
from apto_memory import ActionCall, AptoRuntime, ContradictionPacket, EffectDiff, Fact, GoalSpec, PatchProposal, SkillCompiler, SkillStore, SymbolicState


class _RuleOracle:
    """Deterministic zero-cost proposer illustrating any LLM/VLM/policy implementing ProposerProtocol."""

    model_id = "quickstart-oracle"

    def propose_action(self, state: SymbolicState, goal: GoalSpec, allowed_ops: tuple[str, ...]) -> ActionCall | None:
        del allowed_ops
        svc = goal.required_facts[0].args[0]
        for rel, op in (("lock_present", "remove_lock"), ("env_unset", "set_env"), ("auth_missing", "add_auth_header")):
            if state.contains(Fact(rel, (svc,))):
                return ActionCall(op, (("service", svc),))
        if state.contains(Fact("schema", (svc, "v2"))) and not state.contains(Fact("migrated", (svc,))):
            return ActionCall("migrate_schema", (("service", svc),))
        return ActionCall("set_config" if state.contains(Fact("config_unset", (svc,))) else "run_healthcheck", (("service", svc),))

    def propose_patch(self, packet: ContradictionPacket) -> PatchProposal:
        svc = packet.action.arg_map()["service"]
        guard = Fact("schema", (svc, "v2"))
        return PatchProposal("branch", (guard,), (guard,), ActionCall("migrate_schema", (("service", svc),)), EffectDiff((Fact("migrated", (svc,)),), ()), "v2_migrate")

    def propose_goals(self, raw_obs: object) -> tuple[GoalSpec, ...]:
        del raw_obs
        return ()

    def score_state(self, raw_obs: object, goal: GoalSpec) -> float | None:
        del raw_obs, goal
        return None


def main() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="apto_quickstart_"))
    store, compiler, oracle = SkillStore(), SkillCompiler(), _RuleOracle()
    schedule = [
        ("Cold start", "svc_00", "v1", 0.0),
        ("Transfer", "svc_01", "v1", 0.0),
        ("Transfer", "svc_02", "v1", 0.0),
        ("Transfer", "svc_03", "v1", 0.0),
        ("Transfer", "svc_04", "v1", 0.0),
        ("Transient flake", "svc_05", "v1", 0.99),
        ("v2 surgical melt", "svc_06", "v2", 0.0),
        ("v2 replay", "svc_07", "v2", 0.0),
        ("v1 retention", "svc_08", "v1", 0.0),
    ]
    try:
        print(f"{'Phase':18s} {'Service':7s} {'Ver':3s} {'Solved':6s} {'Calls':5s} {'Steps':5s} {'Melts':5s} {'Noise':5s} {'Time(ms)':8s}")
        for label, svc, ver, p_noise in schedule:
            ad = WorkspaceCLIAdapter(svc, workspace_root=tmp, schema_version=ver, drift_active=True, p_noise=p_noise, seed=7)
            t0 = time.perf_counter()
            res = AptoRuntime(store, compiler, oracle, ad).solve_episode(ad.current_obs(), ad.goal, max_steps=16)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            ok = ad.verify_on_disk()
            print(f"{label:18s} {svc:7s} {ver:3s} {str(ok):6s} {res.proposer_calls:5d} {res.steps:5d} {res.melts:5d} {res.noise_absorbed:5d} {dt_ms:8.2f}")
            ad.cleanup()
        print(f"Compiled skills in store: {len(store)}")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
