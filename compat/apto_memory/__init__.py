"""Import alias exposing `src.apto_memory` as top-level `apto_memory` without altering frozen bytes."""

from __future__ import annotations

import importlib
import sys

_SUBMODULES = ("schema", "belief", "protocols", "compiler", "store", "runtime")
_base = importlib.import_module("src.apto_memory")
for _name in _SUBMODULES:
    _sub = importlib.import_module(f"src.apto_memory.{_name}")
    sys.modules[f"apto_memory.{_name}"] = _sub
sys.modules[__name__] = _base
