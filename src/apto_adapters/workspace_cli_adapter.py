"""Real local-filesystem workspace sandbox implementing StateAdapter (pure stdlib).

Creates isolated directories on disk under a workspace-local temp root (never system %TEMP%)
with real service.json, .env, .service.lock, and schema_version.txt files, plus optional
real Python subprocess healthcheck verification, transient I/O flake, and v1->v2 migration drift.
"""

from __future__ import annotations

import json
from pathlib import Path
import random
import shutil
import subprocess
import sys
from typing import Any

from src.apto_memory.schema import ActionCall, Fact, GoalSpec, SymbolicState

_DEFAULT_WS_ROOT = Path(__file__).resolve().parents[2] / ".pytest_cache" / "apto_workspace_sandbox"
WORKSPACE_OPS: tuple[str, ...] = (
    "add_auth_header",
    "migrate_schema",
    "remove_lock",
    "run_healthcheck",
    "set_config",
    "set_env",
)


def _read_env_file(path: Path) -> dict[str, str]:
    data: dict[str, str] = {}
    if not path.exists():
        return data
    for line in path.read_text(encoding="utf-8").splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            data[k.strip()] = v.strip()
    return data


def _write_env_file(path: Path, data: dict[str, str]) -> None:
    lines = [f"{k}={data[k]}" for k in sorted(data)]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


class WorkspaceCLIAdapter:
    """Real on-disk service-repair StateAdapter with atomic file operators and drift."""

    def __init__(
        self,
        service_name: str,
        *,
        workspace_root: Path | None = None,
        schema_version: str = "v1",
        drift_active: bool = False,
        p_noise: float = 0.0,
        seed: int = 0,
        subprocess_verify: bool = False,
        locked: bool = True,
    ) -> None:
        self.service_name = str(service_name)
        self.schema_version = str(schema_version)
        self.drift_active = bool(drift_active)
        self.p_noise = float(p_noise)
        self.subprocess_verify = bool(subprocess_verify)
        self._rng = random.Random(int(seed))
        self._flake_used: set[str] = set()
        self.root = Path(workspace_root) if workspace_root is not None else _DEFAULT_WS_ROOT
        self.service_dir = self.root / self.service_name
        if self.service_dir.exists():
            shutil.rmtree(self.service_dir, ignore_errors=True)
        self.service_dir.mkdir(parents=True, exist_ok=True)
        self._cfg_path = self.service_dir / "service.json"
        self._env_path = self.service_dir / ".env"
        self._lock_path = self.service_dir / ".service.lock"
        self._ver_path = self.service_dir / "schema_version.txt"
        self._init_disk(locked=locked)
        self.goal = GoalSpec((Fact("health_ok", (self.service_name,)),), goal_id=f"ws_healthy_{self.service_name}")

    def _init_disk(self, *, locked: bool) -> None:
        cfg = {
            "service": self.service_name,
            "schema_version": self.schema_version,
            "schema_migrated": False,
            "configured": False,
            "auth_header": False,
            "health": "degraded",
        }
        self._cfg_path.write_text(json.dumps(cfg, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        _write_env_file(self._env_path, {"ENV_READY": "false", "SERVICE_NAME": self.service_name})
        self._ver_path.write_text(self.schema_version + "\n", encoding="utf-8")
        if locked:
            self._lock_path.write_text(f"locked_by={self.service_name}\n", encoding="utf-8")

    def _read_cfg(self) -> dict[str, Any]:
        return json.loads(self._cfg_path.read_text(encoding="utf-8"))

    def _write_cfg(self, cfg: dict[str, Any]) -> None:
        self._cfg_path.write_text(json.dumps(cfg, sort_keys=True, indent=2) + "\n", encoding="utf-8")

    def observe(self, raw_obs: Any = None) -> SymbolicState:
        """Read actual files on disk and return canonical SymbolicState."""
        del raw_obs
        svc = self.service_name
        cfg = self._read_cfg()
        env = _read_env_file(self._env_path)
        ver = self._ver_path.read_text(encoding="utf-8").strip()
        base_ver = "v2" if ver.startswith("v2") else "v1"
        facts: list[Fact] = [
            Fact("schema", (svc, base_ver)),
            Fact("lock_present", (svc,)) if self._lock_path.exists() else Fact("lock_clear", (svc,)),
            Fact("config_set", (svc,)) if cfg.get("configured") else Fact("config_unset", (svc,)),
            Fact("env_set", (svc,)) if env.get("ENV_READY") == "true" else Fact("env_unset", (svc,)),
            Fact("auth_set", (svc,)) if cfg.get("auth_header") else Fact("auth_missing", (svc,)),
            Fact("health_ok", (svc,)) if cfg.get("health") == "ok" else Fact("health_bad", (svc,)),
        ]
        if cfg.get("schema_migrated"):
            facts.append(Fact("migrated", (svc,)))
        return SymbolicState(tuple(facts))

    def current_obs(self) -> SymbolicState:
        return self.observe()

    def allowed_ops(self, raw_obs: Any = None) -> tuple[str, ...]:
        del raw_obs
        return WORKSPACE_OPS

    def verify_on_disk(self) -> bool:
        """Verify actual files on disk (in-process or real Python subprocess)."""
        if not self.subprocess_verify:
            cfg = self._read_cfg()
            env = _read_env_file(self._env_path)
            ver = self._ver_path.read_text(encoding="utf-8").strip()
            mig_ok = (not ver.startswith("v2")) or bool(cfg.get("schema_migrated"))
            return (
                not self._lock_path.exists()
                and bool(cfg.get("configured"))
                and bool(cfg.get("auth_header"))
                and env.get("ENV_READY") == "true"
                and mig_ok
                and cfg.get("health") == "ok"
            )
        check_code = (
            "import json, pathlib, sys; d=pathlib.Path(sys.argv[1]); "
            "c=json.loads((d/'service.json').read_text()); "
            "e=dict(l.split('=',1) for l in (d/'.env').read_text().splitlines() if '=' in l); "
            "v=(d/'schema_version.txt').read_text().strip(); "
            "ok=(not (d/'.service.lock').exists()) and c.get('configured') and c.get('auth_header') "
            "and e.get('ENV_READY')=='true' and ((not v.startswith('v2')) or c.get('schema_migrated')) "
            "and c.get('health')=='ok'; "
            "sys.exit(0 if ok else 1)"
        )
        res = subprocess.run([sys.executable, "-c", check_code, str(self.service_dir)], capture_output=True)
        return res.returncode == 0

    def is_goal_met(self, raw_obs: Any, goal: GoalSpec) -> bool:
        return goal.is_satisfied(self.observe(raw_obs))

    def step(self, action: ActionCall) -> SymbolicState:
        """Execute one real filesystem operator against service_dir and return fresh disk state."""
        svc = action.arg_map().get("service", "")
        if svc != self.service_name:
            return self.observe()
        # Transient I/O flake: fails once per op without touching disk, succeeds on retry.
        if self.p_noise > 0.0 and action.op not in self._flake_used:
            if self._rng.random() < self.p_noise:
                self._flake_used.add(action.op)
                return self.observe()

        cfg = self._read_cfg()
        env = _read_env_file(self._env_path)
        ver = self._ver_path.read_text(encoding="utf-8").strip()
        is_v2 = ver.startswith("v2")

        if action.op == "remove_lock":
            if self._lock_path.exists():
                self._lock_path.unlink()
        elif action.op == "set_env":
            env["ENV_READY"] = "true"
            _write_env_file(self._env_path, env)
        elif action.op == "add_auth_header":
            cfg["auth_header"] = True
            self._write_cfg(cfg)
        elif action.op == "migrate_schema":
            if is_v2 and not cfg.get("schema_migrated"):
                cfg["schema_migrated"] = True
                self._write_cfg(cfg)
                self._ver_path.write_text("v2-migrated\n", encoding="utf-8")
        elif action.op == "set_config":
            if self.drift_active and is_v2 and not cfg.get("schema_migrated"):
                return self.observe()
            cfg["configured"] = True
            self._write_cfg(cfg)
        elif action.op == "run_healthcheck":
            prereq_ok = (
                not self._lock_path.exists()
                and bool(cfg.get("configured"))
                and bool(cfg.get("auth_header"))
                and env.get("ENV_READY") == "true"
                and ((not is_v2) or (not self.drift_active) or bool(cfg.get("schema_migrated")))
            )
            if prereq_ok:
                cfg["health"] = "ok"
                self._write_cfg(cfg)
        return self.observe()

    def cleanup(self) -> None:
        """Delete this service directory cleanly from disk."""
        if self.service_dir.exists():
            shutil.rmtree(self.service_dir, ignore_errors=True)
