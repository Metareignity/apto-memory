"""Minimal demo wrapping a multi-step MCP JSON-RPC 2.0 tool server with MCPToolProxy."""

from __future__ import annotations

from pathlib import Path
import tempfile

from apto_adapters.mcp_proxy import MCPToolProxy
from apto_memory import ActionCall, Fact, GoalSpec, SymbolicState


class _MockMCPServer:
    """In-memory JSON-RPC 2.0 server modeling a 3-step deploy pipeline."""

    def __init__(self) -> None:
        self.db: dict[str, dict[str, str]] = {}

    def __call__(self, req: dict) -> dict:
        method, params = req["method"], req.get("params", {})
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req["id"], "result": {"tools": [{"name": n} for n in ("build", "test", "deploy")]}}
        name, svc = params["name"], params["arguments"]["service"]
        st = self.db.setdefault(svc, {"stage": "init"})
        if name == "build" and st["stage"] == "init":
            st["stage"] = "built"
        elif name == "test" and st["stage"] == "built":
            st["stage"] = "tested"
        elif name == "deploy" and st["stage"] == "tested":
            st["stage"] = "live"
        return {"jsonrpc": "2.0", "id": req["id"], "result": {"structuredContent": {"entity": svc, "facts": {"stage": st["stage"]}}}}


class _DeployProposer:
    model_id = "demo-llm"

    def propose_action(self, state: SymbolicState, goal: GoalSpec, allowed_ops: tuple[str, ...]) -> ActionCall:
        del allowed_ops
        svc = goal.required_facts[0].args[0]
        if state.contains(Fact("stage", (svc, "init"))):
            return ActionCall("build", (("service", svc),))
        if state.contains(Fact("stage", (svc, "built"))):
            return ActionCall("test", (("service", svc),))
        return ActionCall("deploy", (("service", svc),))

    def propose_patch(self, packet: object) -> None:
        del packet
        return None

    def propose_goals(self, raw_obs: object) -> tuple[GoalSpec, ...]:
        del raw_obs
        return ()

    def score_state(self, raw_obs: object, goal: GoalSpec) -> float | None:
        del raw_obs, goal
        return None


def main() -> None:
    with tempfile.TemporaryDirectory(prefix="apto_mcp_demo_") as tmp:
        proxy = MCPToolProxy(_MockMCPServer(), skills_path=Path(tmp) / "skills.jsonl")
        proposer = _DeployProposer()
        for svc in ("api_a", "api_b", "api_c"):
            init = SymbolicState((Fact("stage", (svc, "init")),))
            goal = GoalSpec((Fact("stage", (svc, "live")),), goal_id=f"deploy_{svc}")
            res = proxy.run_workflow(init, goal, proposer)
            print(f"{svc}: solved={res.solved} llm_calls={res.proposer_calls} skill_steps={res.skill_steps} mcp_total={proxy.upstream_calls}")


if __name__ == "__main__":
    main()
