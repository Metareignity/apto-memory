# Reproducibility Guide

Every metric, reduction percentage, and 10,000-resample paired bootstrap 95% confidence interval reported in [README.md](README.md) and [PAPER.md](PAPER.md) can be independently verified offline in under 2 seconds using only the Python standard library.

## 1. One-Command Paper Number Audit

```bash
python scripts/verify_paper_numbers.py
```

All 7 JSONL files under `benchmarks/telemetry/` are LF-normalized via `.gitattributes` so checksums match identically across Windows, Linux, and macOS (original Windows CRLF SHA-256 digests are preserved in `benchmarks/WINDOWS_CRLF_ORIG_SHA256.txt`). The full benchmark harnesses and exact prompts (`OP_DOCS`, `_SYS_ACTION`, `_SYS_PATCH`, `STREAM_12`, `CROSS_SCHEDULE`, `BenchOracleProposer`, `TextRAGMemory`) live in `experiments/`.

Dry-run examples (offline, zero API keys):

```bash
python experiments/run_apto_memory_m2_live.py --mode dry-run --output dry_ws.jsonl --skills-out dry_ws_skills.jsonl
python experiments/run_apto_memory_m2_multimodel.py --task cross-model --mode dry-run --output dry_cross.jsonl --skills-a-out dry_a.jsonl --skills-out dry_b.jsonl
```

This script:
1. Verifies SHA-256 checksums in `benchmarks/checksums.sha256` against all 7 sealed `.jsonl` artifacts inside `benchmarks/telemetry/`:
   - `apto_memory_m1_locked.jsonl`
   - `apto_memory_m2_live_gemini_3_5_flash_lite.jsonl`
   - `apto_memory_m2_live_qwen4_35b_a3b.jsonl`
   - `apto_memory_m2_live_deepseek_v4_1_flash.jsonl`
   - `apto_memory_m2_live_cross_qwen_to_deepseek.jsonl`
   - `bfcl_v4_qwen4max_dev20.jsonl`
   - `bfcl_v4_s2c_glm_5_4_dev20.jsonl`
2. Recomputes all summary metrics and paired bootstrap 95% CIs (`n_boot = 10000`, `seed = 2026`).
3. Exits non-zero on any missing file or checksum mismatch.

## 2. Offline Verification & Demos (Zero API Keys)

Install the pure-Python wheel in a fresh virtual environment:

```bash
python -m venv .venv-check
# Linux/macOS: source .venv-check/bin/activate
# Windows PowerShell: .\.venv-check\Scripts\Activate.ps1
pip install --no-deps dist/apto_memory-1.1.0-py3-none-any.whl
python -c "import importlib.metadata, apto_memory, apto_adapters; print(importlib.metadata.version('apto-memory'))"
python examples/quickstart.py
python examples/mcp_proxy_demo.py
```

To run the self-contained offline test suite:

```bash
pip install pytest
pytest -v
```

To verify CLI installation:

```bash
apto-mcp-proxy --version
apto-mcp-proxy --help
```

## 3. Running Against Live Providers (OpenAI-Compatible or Gemini)

Never commit or hardcode API keys. Pass them strictly via process environment variables:

```python
import os
from apto_adapters import HTTPModelTransport, UniversalLLMProposer, WorkspaceCLIAdapter
from apto_adapters.workspace_cli_adapter import WORKSPACE_OPS
from apto_memory import AptoRuntime, SkillCompiler, SkillStore

# Example A: Any OpenAI-compatible endpoint (OpenAI, DashScope, vLLM, etc.)
tr_oai = HTTPModelTransport(
    "openai_compat",
    "https://api.openai.com/v1",  # or compatible base URL
    "gpt-4o-mini",
    api_key=os.environ["OPENAI_API_KEY"],
)

# Example B: Google Gemini (uses x-goog-api-key HTTP header; never URL query string)
tr_gem = HTTPModelTransport(
    "gemini",
    "https://generativelanguage.googleapis.com/v1beta",
    "gemini-2.5-flash",
    api_key=os.environ["GEMINI_API_KEY"],
)

proposer = UniversalLLMProposer(tr_oai, allowed_ops=WORKSPACE_OPS)
store, compiler = SkillStore(), SkillCompiler()
env = WorkspaceCLIAdapter("svc_demo", schema_version="v1", drift_active=True)
try:
    res = AptoRuntime(store, compiler, proposer, env).solve_episode(env.current_obs(), env.goal, max_steps=16)
    print(res)
    store.save("compiled_skills.jsonl")
finally:
    env.cleanup()
```

### Loading Portable Skills Across Vendors

A `compiled_skills.jsonl` written during a run with Model A reloads directly into a runtime backed by Model B (or a zero-call stub) with SHA-256 tamper verification:

```python
from apto_memory import SkillStore
store = SkillStore()
store.load("compiled_skills.jsonl")
```

## 4. `PYTHONHASHSEED` Determinism Check

```bash
PYTHONHASHSEED=1 python -c "from apto_adapters import MockProposer, SymbolicSandboxAdapter; from apto_memory import AptoRuntime, Fact, GoalSpec, SkillCompiler, SkillStore; s,c,p=SkillStore(),SkillCompiler(),MockProposer(); e=SymbolicSandboxAdapter('x'); AptoRuntime(s,c,p,e).solve_episode(e.current_obs(), GoalSpec((Fact('done',('x',)),), goal_id='g')); print(s.serialize_jsonl())"
PYTHONHASHSEED=999 python -c "from apto_adapters import MockProposer, SymbolicSandboxAdapter; from apto_memory import AptoRuntime, Fact, GoalSpec, SkillCompiler, SkillStore; s,c,p=SkillStore(),SkillCompiler(),MockProposer(); e=SymbolicSandboxAdapter('x'); AptoRuntime(s,c,p,e).solve_episode(e.current_obs(), GoalSpec((Fact('done',('x',)),), goal_id='g')); print(s.serialize_jsonl())"
```

Both commands print byte-identical SHA-256-verified JSONL.
