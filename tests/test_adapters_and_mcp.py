"""Offline tests for adapters, MCPToolProxy, examples, and verify_paper_numbers.py."""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from apto_adapters import HTTPModelTransport, UniversalLLMProposer, WorkspaceCLIAdapter
from apto_adapters.mcp_proxy import MCPToolProxy, main as mcp_cli_main
from apto_memory import ActionCall, Fact, GoalSpec, PatchProposal, SkillStore, SymbolicState
import src.apto_adapters as src_apto_adapters

RELEASE_ROOT = Path(__file__).resolve().parents[1]
FORBIDDEN = ("numpy", "torch", "openai", "anthropic", "google", "requests", "httpx", "minigrid", "arc_agi")


class _MockPipelineMCP:
    """In-memory JSON-RPC 2.0 MCP tool server with optional error injection."""

    def __init__(self, fail_on_entity: str = "") -> None:
        self.db: dict[str, dict[str, str]] = {}
        self.fail_on_entity = fail_on_entity

    def __call__(self, req: dict) -> dict:
        method, params = req["method"], req.get("params", {})
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": req["id"], "result": {"tools": [{"name": "prep"}, {"name": "commit"}]}}
        name = params["name"]
        ent = params["arguments"]["entity"]
        if ent == self.fail_on_entity and name == "commit":
            return {"jsonrpc": "2.0", "id": req["id"], "error": {"code": -32000, "message": "upstream_denied"}}
        st = self.db.setdefault(ent, {"state": "new"})
        if name == "prep" and st["state"] == "new":
            st["state"] = "prepped"
        elif name == "commit" and st["state"] == "prepped":
            st["state"] = "done"
        return {"jsonrpc": "2.0", "id": req["id"], "result": {"structuredContent": {"entity": ent, "facts": {"state": st["state"]}}}}


class _PipelineProposer:
    model_id = "mcp-test-llm"

    def __init__(self, *, patch_noop: bool = True) -> None:
        self.calls = 0
        self.patch_noop = patch_noop

    def propose_action(self, state: SymbolicState, goal: GoalSpec, allowed_ops: tuple[str, ...]) -> ActionCall | None:
        del allowed_ops
        self.calls += 1
        ent = goal.required_facts[0].args[0]
        if state.contains(Fact("state", (ent, "new"))):
            return ActionCall("prep", (("entity", ent),))
        if state.contains(Fact("state", (ent, "prepped"))):
            return ActionCall("commit", (("entity", ent),))
        return None

    def propose_patch(self, packet: object) -> PatchProposal | None:
        del packet
        self.calls += 1
        return PatchProposal(kind="noop") if self.patch_noop else None

    def propose_goals(self, raw_obs: object) -> tuple[GoalSpec, ...]:
        del raw_obs
        return ()

    def score_state(self, raw_obs: object, goal: GoalSpec) -> float | None:
        del raw_obs, goal
        return None


def test_adapters_pure_stdlib_and_no_hash() -> None:
    """All adapter modules (incl. mcp_proxy.py) are stdlib-only and built-in hash()-free."""
    pkg_dir = Path(src_apto_adapters.__file__).resolve().parent
    for p in sorted(pkg_dir.glob("*.py")):
        txt = p.read_text(encoding="utf-8")
        assert re.search(r"\bhash\(", txt) is None, f"hash() found in {p.name}"
        tree = ast.parse(txt)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                mods = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""]
                for m in mods:
                    for bad in FORBIDDEN:
                        assert bad not in m.lower(), f"Forbidden import {m} in {p.name}"


def test_llm_proposer_gemini_header_auth_and_firewall() -> None:
    """Gemini wire format uses x-goog-api-key header (never query string) and rejects unknown ops."""
    seen: list[dict] = []

    def _tr(req: dict) -> dict:
        seen.append(req)
        return {"candidates": [{"content": {"parts": [{"text": '{"op":"bogus_op","args":[]}'}]}}], "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 5, "totalTokenCount": 15}}

    tr = HTTPModelTransport("gemini", "https://generativelanguage.googleapis.com/v1beta", "gemini-2.5-flash", api_key="TEST_KEY", transport=_tr)
    prop = UniversalLLMProposer(tr, allowed_ops=("valid_op",))
    act = prop.propose_action(SymbolicState(), GoalSpec(), ("valid_op",))
    assert act is None and prop.rejected_proposals == 1
    assert "?key=" not in seen[0]["url"]
    assert seen[0]["headers"].get("x-goog-api-key") == "TEST_KEY"


def test_mcp_proxy_compile_and_zero_call_replay(tmp_path: Path) -> None:
    """MCPToolProxy compiles on ent_a then replays on ent_b with 0 upstream LLM calls."""
    skills_file = tmp_path / "skills.jsonl"
    proxy = MCPToolProxy(_MockPipelineMCP(), skills_path=skills_file)
    prop = _PipelineProposer()
    r1 = proxy.run_workflow(SymbolicState((Fact("state", ("ent_a", "new")),)), GoalSpec((Fact("state", ("ent_a", "done")),), goal_id="g1"), prop)
    assert r1.solved and r1.proposer_calls == 2 and len(proxy.store) == 1 and skills_file.exists()
    r2 = proxy.run_workflow(SymbolicState((Fact("state", ("ent_b", "new")),)), GoalSpec((Fact("state", ("ent_b", "done")),), goal_id="g2"), prop)
    assert r2.solved and r2.proposer_calls == 0 and r2.skill_steps == 2


def test_mcp_proxy_error_fallback_without_store_corruption(tmp_path: Path) -> None:
    """Upstream MCP error triggers safe fallback without corrupting SkillStore JSONL."""
    skills_file = tmp_path / "skills.jsonl"
    proxy = MCPToolProxy(_MockPipelineMCP(fail_on_entity="ent_bad"), skills_path=skills_file)
    prop = _PipelineProposer()
    r1 = proxy.run_workflow(SymbolicState((Fact("state", ("ent_ok", "new")),)), GoalSpec((Fact("state", ("ent_ok", "done")),), goal_id="g_ok"), prop)
    assert r1.solved and len(proxy.store) == 1
    r_bad = proxy.run_workflow(SymbolicState((Fact("state", ("ent_bad", "new")),)), GoalSpec((Fact("state", ("ent_bad", "done")),), goal_id="g_bad"), prop)
    assert not r_bad.solved and proxy.tool_errors >= 1 and r_bad.melts == 1
    reloaded = SkillStore()
    assert reloaded.load(skills_file) == len(proxy.store)


def test_mcp_proxy_jsonl_reload_portability(tmp_path: Path) -> None:
    """Skills persisted by proxy 1 reload in proxy 2 and solve a new entity at 0 LLM calls."""
    skills_file = tmp_path / "shared_skills.jsonl"
    p1 = MCPToolProxy(_MockPipelineMCP(), skills_path=skills_file)
    r1 = p1.run_workflow(SymbolicState((Fact("state", ("e1", "new")),)), GoalSpec((Fact("state", ("e1", "done")),), goal_id="g1"), _PipelineProposer())
    assert r1.solved and r1.proposer_calls == 2

    p2 = MCPToolProxy(_MockPipelineMCP(), skills_path=skills_file)
    assert len(p2.store) == 1
    r2 = p2.run_workflow(SymbolicState((Fact("state", ("e2", "new")),)), GoalSpec((Fact("state", ("e2", "done")),), goal_id="g2"), _PipelineProposer())
    assert r2.solved and r2.proposer_calls == 0 and r2.skill_steps == 2


def test_mcp_proxy_hashseed_determinism_and_rpc_router(capsys) -> None:
    """MCPToolProxy yields byte-identical skills under PYTHONHASHSEED=1 vs 999 and routes JSON-RPC."""
    code = (
        "from apto_adapters.mcp_proxy import MCPToolProxy\n"
        "from apto_memory import ActionCall, Fact, GoalSpec, SymbolicState\n"
        "class S:\n"
        "  def __init__(self): self.d={}\n"
        "  def __call__(self, r):\n"
        "    if r['method']=='tools/list': return {'jsonrpc':'2.0','id':r['id'],'result':{'tools':[{'name':'step1'}]}}\n"
        "    e=r['params']['arguments']['entity']; self.d[e]='done'\n"
        "    return {'jsonrpc':'2.0','id':r['id'],'result':{'structuredContent':{'entity':e,'facts':{'st':'done'}}}}\n"
        "class P:\n"
        "  model_id='det'\n"
        "  def propose_action(self, s, g, a): return ActionCall('step1',(('entity',g.required_facts[0].args[0]),))\n"
        "  def propose_patch(self, p): return None\n"
        "  def propose_goals(self, o): return ()\n"
        "  def score_state(self, o, g): return None\n"
        "px=MCPToolProxy(S()); px.run_workflow(SymbolicState((Fact('st',('x','new')),)),GoalSpec((Fact('st',('x','done')),),goal_id='g'),P())\n"
        "print(px.store.serialize_jsonl(), end='')\n"
    )
    outs = []
    for seed in ("1", "999"):
        env = dict(os.environ)
        env["PYTHONHASHSEED"] = seed
        outs.append(subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout)
    assert outs[0] == outs[1] and outs[0]

    proxy = MCPToolProxy(_MockPipelineMCP())
    init_r = proxy.handle_request({"jsonrpc": "2.0", "id": 1, "method": "initialize"})
    assert init_r["result"]["serverInfo"]["name"] == "apto-mcp-proxy"
    st_r = proxy.handle_request({"jsonrpc": "2.0", "id": 2, "method": "apto/status"})
    assert st_r["result"]["skills"] == 0
    assert mcp_cli_main(["--version"]) == 0
    assert "apto-mcp-proxy" in capsys.readouterr().out


def test_workspace_adapter_and_scripts_smoke(tmp_path: Path) -> None:
    """Smoke-test WorkspaceCLIAdapter, quickstart.py, mcp_proxy_demo.py, and verify_paper_numbers.py."""
    ad = WorkspaceCLIAdapter("smoke_svc", workspace_root=tmp_path, schema_version="v1")
    assert ad.observe().contains(Fact("lock_present", ("smoke_svc",)))
    ad.cleanup()
    for rel in ("examples/quickstart.py", "examples/mcp_proxy_demo.py", "scripts/verify_paper_numbers.py"):
        proc = subprocess.run([sys.executable, str(RELEASE_ROOT / rel)], capture_output=True, text=True, check=True)
        assert proc.stdout.strip()
        if rel.endswith("verify_paper_numbers.py"):
            data = json.loads(proc.stdout)
            assert data["checksums_ok"] is True
