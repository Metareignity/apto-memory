"""Lightweight pure-stdlib MCP JSON-RPC 2.0 middleware backed by frozen AptoRuntime.

Wraps any callable or stdio MCP tool server (`tools/list`, `tools/call`), projects
deterministic SymbolicState facts from JSON payloads, compiles recurring workflows
into verifiable MacroSkills, replays them at zero upstream LLM calls, and persists
SHA-256-verified JSONL skill libraries. Zero external deps, deterministic digests.
"""
from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path
import subprocess
import sys
from typing import Any, Callable

from src.apto_memory.compiler import SkillCompiler
from src.apto_memory.protocols import ProposerProtocol
from src.apto_memory.runtime import AptoRuntime, EpisodeResult
from src.apto_memory.schema import ActionCall, Fact, GoalSpec, SymbolicState
from src.apto_memory.store import SkillStore

MCPBackend = Callable[[dict[str, Any]], dict[str, Any]]
StateProjector = Callable[[dict[str, Any]], SymbolicState]


def _scalar_str(val: Any, max_len: int = 48) -> str:
    txt = ("true" if val else "false") if isinstance(val, bool) else str(val)
    return txt if len(txt) <= max_len else txt[:max_len]


def default_state_projector(payload: dict[str, Any]) -> SymbolicState:
    """Deterministically project a JSON-RPC MCP tool payload into canonical Facts."""
    if not isinstance(payload, dict):
        return SymbolicState((Fact("mcp_raw", (_scalar_str(payload),)),))
    if payload.get("error") is not None:
        err = payload["error"]
        msg = err.get("message", err) if isinstance(err, dict) else err
        return SymbolicState((Fact("mcp_error", (_scalar_str(msg),)),))
    facts: list[Fact] = []
    result = payload.get("result", payload)
    state_obj: Any = None
    if isinstance(result, dict):
        if result.get("isError"):
            facts.append(Fact("mcp_tool_error", ("true",)))
        if isinstance(result.get("structuredContent"), dict):
            state_obj = result["structuredContent"]
        elif isinstance(result.get("state"), dict):
            state_obj = result["state"]
        elif isinstance(result.get("content"), list):
            for item in result["content"]:
                if isinstance(item, dict) and item.get("type") == "text":
                    try:
                        parsed = json.loads(str(item.get("text", "")))
                        if isinstance(parsed, dict):
                            state_obj = parsed
                            break
                    except ValueError:
                        facts.append(Fact("mcp_text", (_scalar_str(item.get("text", "")),)))
    if isinstance(state_obj, dict):
        entity = _scalar_str(state_obj.get("entity", state_obj.get("id", "ctx")))
        nested = state_obj.get("facts")
        if isinstance(nested, dict):
            for k in sorted(nested):
                facts.append(Fact(str(k), (entity, _scalar_str(nested[k]))))
        else:
            for k in sorted(state_obj):
                v = state_obj[k]
                if k not in ("entity", "id") and (isinstance(v, (str, int, float, bool)) or v is None):
                    facts.append(Fact(str(k), (entity, _scalar_str(v))))
    return SymbolicState(tuple(facts) if facts else (Fact("mcp_ok", ("true",)),))


class _StdioMCPClient:
    """Minimal newline-delimited JSON-RPC 2.0 client for a stdio MCP subprocess."""

    def __init__(self, command: list[str] | tuple[str, ...]) -> None:
        self._cmd = list(command)
        self._proc: subprocess.Popen[str] | None = None

    def __call__(self, req: dict[str, Any]) -> dict[str, Any]:
        if self._proc is None or self._proc.poll() is not None:
            self._proc = subprocess.Popen(
                self._cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, text=True, encoding="utf-8",
            )
        assert self._proc.stdin is not None and self._proc.stdout is not None
        self._proc.stdin.write(json.dumps(req, sort_keys=True, separators=(",", ":")) + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            raise RuntimeError("Upstream stdio MCP server closed stdout unexpectedly.")
        return json.loads(line)

    def close(self) -> None:
        if self._proc is not None and self._proc.poll() is None:
            self._proc.terminate()
            self._proc.wait(timeout=3.0)
        self._proc = None


class _MCPStateAdapter:
    """Adapts MCPToolProxy to frozen AptoRuntime's StateAdapter protocol."""

    def __init__(self, proxy: "MCPToolProxy") -> None:
        self._proxy = proxy

    def observe(self, raw_obs: Any) -> SymbolicState:
        return raw_obs if isinstance(raw_obs, SymbolicState) else self._proxy.projector(raw_obs)

    def allowed_ops(self, raw_obs: Any) -> tuple[str, ...]:
        del raw_obs
        return self._proxy.allowed_ops()

    def is_goal_met(self, raw_obs: Any, goal: GoalSpec) -> bool:
        return goal.is_satisfied(self.observe(raw_obs))

    def step(self, action: ActionCall) -> Any:
        resp = self._proxy.tools_call(action.op, action.arg_map())
        if "error" in resp or (isinstance(resp.get("result"), dict) and resp["result"].get("isError")):
            self._proxy.tool_errors += 1
        return resp


class MCPToolProxy:
    """Drop-in MCP JSON-RPC 2.0 proxy compiling recurring tool workflows via AptoRuntime."""

    def __init__(
        self, backend: MCPBackend | list[str] | tuple[str, ...], *,
        store: SkillStore | None = None, compiler: SkillCompiler | None = None,
        skills_path: str | Path | None = None, state_projector: StateProjector | None = None,
        proposer_cost: float = 10.0, step_cost: float = 1.0, min_prob: float = 0.65,
    ) -> None:
        self._stdio: _StdioMCPClient | None = None if callable(backend) else _StdioMCPClient(backend)
        self._backend: MCPBackend = backend if callable(backend) else self._stdio  # type: ignore[assignment]
        self.store = store if store is not None else SkillStore()
        self.compiler = compiler if compiler is not None else SkillCompiler()
        self.skills_path = Path(skills_path) if skills_path is not None else None
        self.projector = state_projector if state_projector is not None else default_state_projector
        self.proposer_cost, self.step_cost, self.min_prob = float(proposer_cost), float(step_cost), float(min_prob)
        self._next_id, self.upstream_calls, self.tool_errors = 1, 0, 0
        self._tools: tuple[str, ...] = ()
        self.last_state = SymbolicState()
        if self.skills_path is not None and self.skills_path.exists():
            self.store.load(self.skills_path)

    def _rpc(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        req = {"jsonrpc": "2.0", "id": self._next_id, "method": method, "params": params or {}}
        self._next_id += 1
        self.upstream_calls += 1
        return self._backend(req)

    def tools_list(self) -> dict[str, Any]:
        resp = self._rpc("tools/list", {})
        raw = resp.get("result", {}).get("tools", []) if isinstance(resp.get("result"), dict) else []
        self._tools = tuple(sorted({str(t["name"]) for t in raw if isinstance(t, dict) and "name" in t}))
        return resp

    def allowed_ops(self) -> tuple[str, ...]:
        if not self._tools:
            self.tools_list()
        return self._tools

    def tools_call(self, name: str, arguments: dict[str, Any] | None = None) -> dict[str, Any]:
        resp = self._rpc("tools/call", {"name": str(name), "arguments": dict(arguments or {})})
        self.last_state = self.projector(resp)
        return resp

    def save_skills(self) -> None:
        if self.skills_path is not None:
            self.store.save(self.skills_path)

    def run_workflow(
        self, initial_state: SymbolicState, goal: GoalSpec, proposer: ProposerProtocol, *, max_steps: int = 20,
    ) -> EpisodeResult:
        """Execute compiled MacroSkills first, falling back safely to upstream proposer on contradiction."""
        if not self._tools:
            self.tools_list()
        self.last_state = initial_state
        rt = AptoRuntime(
            self.store, self.compiler, proposer, _MCPStateAdapter(self),
            proposer_cost=self.proposer_cost, step_cost=self.step_cost, min_prob=self.min_prob,
        )
        res = rt.solve_episode(initial_state, goal, max_steps=max_steps)
        self.last_state = res.final_state
        if res.compiled_skill_ids or res.melts > 0:
            self.save_skills()
        return res

    def handle_request(self, req: dict[str, Any]) -> dict[str, Any]:
        """Handle a single JSON-RPC 2.0 request (passthrough or apto/status inspection)."""
        rid, method = req.get("id"), str(req.get("method", ""))
        params = req.get("params") if isinstance(req.get("params"), dict) else {}
        if method == "initialize":
            return {"jsonrpc": "2.0", "id": rid, "result": {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}}, "serverInfo": {"name": "apto-mcp-proxy", "version": "1.1.0"}}}
        if method == "tools/list":
            return {"jsonrpc": "2.0", "id": rid, "result": self.tools_list().get("result", {"tools": []})}
        if method == "tools/call":
            resp = self.tools_call(str(params.get("name", "")), params.get("arguments"))
            out: dict[str, Any] = {"jsonrpc": "2.0", "id": rid}
            out["error" if "error" in resp else "result"] = resp.get("error", resp.get("result", {}))
            return out
        if method == "apto/status":
            return {"jsonrpc": "2.0", "id": rid, "result": {"skills": len(self.store), "upstream_calls": self.upstream_calls, "tool_errors": self.tool_errors}}
        return {"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": f"Method not found: {method}"}}

    def serve_stdio(self) -> None:
        """Serve newline-delimited JSON-RPC 2.0 requests from stdin to stdout."""
        for line in sys.stdin:
            if not line.strip():
                continue
            sys.stdout.write(json.dumps(self.handle_request(json.loads(line)), sort_keys=True, separators=(",", ":")) + "\n")
            sys.stdout.flush()

    def close(self) -> None:
        if self._stdio is not None:
            self._stdio.close()


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for `apto-mcp-proxy`."""
    parser = argparse.ArgumentParser(prog="apto-mcp-proxy", description="Pure-stdlib MCP JSON-RPC 2.0 proxy with Apto-Memory skill compilation.")
    parser.add_argument("--skills", default="skills.jsonl", help="Path to SHA-256-verified JSONL skill store.")
    parser.add_argument("--cmd", nargs=argparse.REMAINDER, default=None, help="Upstream stdio MCP server command.")
    parser.add_argument("--version", action="store_true", help="Print package version and exit.")
    args = parser.parse_args(argv)
    if args.version:
        try:
            ver = importlib.metadata.version("apto-memory")
        except importlib.metadata.PackageNotFoundError:
            ver = "1.1.0"
        print(f"apto-mcp-proxy {ver}")
        return 0
    if not args.cmd:
        parser.error("--cmd <upstream-mcp-command> is required when running the proxy")
    proxy = MCPToolProxy(args.cmd, skills_path=args.skills)
    try:
        proxy.serve_stdio()
    finally:
        proxy.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
