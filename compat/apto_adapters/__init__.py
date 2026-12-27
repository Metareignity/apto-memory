"""Import alias exposing `src.apto_adapters` as top-level `apto_adapters` without altering frozen bytes."""

from __future__ import annotations

import importlib
import sys

_SUBMODULES = (
    "appworld_adapter",
    "bfcl_adapter",
    "jepa_sensor_adapter",
    "llm_proposer",
    "mcp_proxy",
    "mock_proposer",
    "vlm_goal_adapter",
    "workspace_cli_adapter",
)
_base = importlib.import_module("src.apto_adapters")
for _name in _SUBMODULES:
    _sub = importlib.import_module(f"src.apto_adapters.{_name}")
    sys.modules[f"apto_adapters.{_name}"] = _sub
sys.modules[__name__] = _base
