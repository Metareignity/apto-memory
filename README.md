# apto-memory

`apto-memory` saves repeated LLM tool workflows as checked JSONL files so later runs can execute them without calling the model again. The core library (`src/apto_memory/`) is 1,020 lines of Python standard library with no external dependencies.

The first time an agent completes a task, `apto-memory` replaces specific IDs (like `svc_01`) with variables (`$v0`, `$v1`) and saves the tool steps, conditions, and expected state changes along with a SHA-256 hash. On later runs, it checks those conditions, calls the tools directly, and checks that each result matches what was recorded. If a step fails once after a streak of good runs, it retries once before calling the model. If the failure happens again, it calls the model once to add a new branch while keeping the old version for older inputs.

## Install and example

Install the pre-built wheel from the [v1.1.0 GitHub Release](https://github.com/Metareignity/apto-memory/releases/tag/v1.1.0) or install from source (not yet published on PyPI):

```bash
pip install .
# or: pip install https://github.com/Metareignity/apto-memory/releases/download/v1.1.0/apto_memory-1.1.0-py3-none-any.whl
```

```python
from apto_adapters import MockProposer, SymbolicSandboxAdapter
from apto_memory import AptoRuntime, Fact, GoalSpec, SkillCompiler, SkillStore

store, compiler, model = SkillStore(), SkillCompiler(), MockProposer()
for entity in ("svc_a", "svc_b"):
    env = SymbolicSandboxAdapter(entity)
    goal = GoalSpec((Fact("done", (entity,)),), goal_id=f"g_{entity}")
    res = AptoRuntime(store, compiler, model, env).solve_episode(env.current_obs(), goal)
    print(entity, res.solved, res.proposer_calls, res.skill_steps)
# svc_a True 2 0   (model solves it, workflow is saved)
# svc_b True 0 2   (runs directly on a new entity)
```

To see a full run using temp directories (first run, replay, simulated error, `v1` to `v2` change, and going back to `v1`):

```bash
python examples/quickstart.py
```

## MCP proxy

`MCPToolProxy` wraps any callable or stdio MCP JSON-RPC 2.0 server (`tools/list`, `tools/call`) and keeps saved workflows in a JSONL file across sessions:

```python
from apto_adapters.mcp_proxy import MCPToolProxy
from apto_memory import Fact, GoalSpec, SymbolicState

proxy = MCPToolProxy(mcp_server_fn, skills_path="skills.jsonl")
res = proxy.run_workflow(
    SymbolicState((Fact("stage", ("api_b", "init")),)),
    GoalSpec((Fact("stage", ("api_b", "live")),), goal_id="deploy_api_b"),
    llm_proposer,
)
```

Command line over stdio:

```bash
apto-mcp-proxy --skills skills.jsonl --cmd python your_mcp_server.py
```

## Benchmarks

Numbers are computed from the logs in `benchmarks/telemetry/` by `python scripts/verify_paper_numbers.py`.

### Filesystem task (`WorkspaceCLIAdapter`, 12 episodes)

Each episode modifies real files (`service.json`, `.env`, `.service.lock`, `schema_version.txt`). Episode 5 injects one `set_env` error, episodes 7, 8, and 11 switch to `v2` (requiring `migrate_schema`), and episodes 9 and 10 switch back to `v1`. Rate-limit sleep (`pace_sleep_ms`) is excluded from wall time.

| Model | Solved (baseline -> apto) | API calls | Tokens | Time in s | Steps replayed | Splits | Retries | Calls on v1 return |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Google `gemini-3.5-flash-lite` | 100% -> 100% | 68 -> 16 (-76.47%) | 31,428 -> 8,855 (-71.82%) | 80.7 -> 20.8 (3.88x) | 79.41% | 2 | 2 | 0 |
| Alibaba `qwen4-35b-a3b` | 100% -> 100% | 89 -> 11 (-87.64%) | 41,353 -> 5,527 (-86.63%) | 81.7 -> 11.0 (7.41x) | 89.58% | 1 | 2 | 0 |
| DeepSeek `deepseek-v4.1-flash-1214` | 8.33% -> 16.67% | 120 -> 120 (0.00%) | 66,474 -> 66,989 (+0.77%) | 105.4 -> 91.5 (1.15x) | 10.53% | 2 | 0 | 2 |

With thinking turned off, DeepSeek got stuck looping on `v1` and hit the 120-call limit in both runs. Its 13.85 s wall-time difference (`105.4 -> 91.5 s`) is API timing noise: episodes 0-7 and 11, where both sides did identical work, account for 14.27 s of that gap. After it solved `v2` on `svc_07`, the saved workflow solved `svc_08` without calling the model.

Per-call token cost was slightly higher with `apto-memory` on real APIs because repair calls include extra diff context: `553.4` vs `462.2` tokens/call on Gemini, `502.5` vs `464.6` on Qwen, and `558.2` vs `554.0` on DeepSeek.

### Synthetic scripted test (`LOCKED_BENCH`, 1,200 episodes)

Five held-out seeds (`100..104`), 60 episodes each, four phases (clean, random errors, rule changes, combined plus traps), using different names than the dev split. This benchmark uses a rule-based Python oracle (`experiments/apto_memory_bench_env.py`), not an LLM (all 1,200 rows ran in 0.28 s), and its `TextRAGMemory` injects one wrong call on the first two drifted episodes per seed. The logged `sim_tokens` column also used asymmetric per-call pricing (`395.3` vs `209.0` tok/call, omitting `15 * len(ops)` on `apto-memory`), so at equal per-call cost the saving equals the call saving (`84.91%`), not `92.02%`.

| Mode | Solved | Calls | Logged `sim_tokens` | Steps replayed | Phase B calls (splits / retries) | Phase C scripted errors | CPU ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Stateless-Proposer` | 100.0% | 1,047 | 413,860 | 0.0% | 247 (0 / 0) | 0 | 22.90 |
| `Proposer-Plus-TextRAG` | 100.0% | 1,052 | 338,432 | 0.0% | 247 (0 / 0) | 5 | 46.74 |
| `Apto-Memory-Deterministic` | 100.0% | 203 | 42,427 | 87.03% | 68 (22 / 0) | 0 | 100.74 |
| `Apto-Memory-Probabilistic` | 100.0% | 158 | 33,022 | 89.27% | 16 (5 / 17) | 0 | 95.01 |

Per-seed 95% paired bootstrap intervals (`Apto-Memory-Probabilistic - Stateless-Proposer`): calls `[-179.4, -175.8]`.

### Switching models mid-run

In `apto_memory_m2_live_cross_qwen_to_deepseek.jsonl`, `qwen4-35b-a3b` solved `svc_00` (`v1`) in 8 calls (6,909.9 ms) and saved one JSONL file. Episodes 1 through 5 ran with no model (`NONE`) in 29.0 to 36.8 ms each, including retrying through an injected `set_env` error on `svc_05` (29.7 ms, 232.3x faster than `svc_00`). Episodes 6 through 9 switched to `deepseek-v4.1-flash-1214`. All 10 episodes passed (17 calls total, 8,615 tokens), and Qwen's `v1` workflow handled `svc_08` in 27.0 ms with 0 calls.

On `svc_06`: Qwen's `v1` run had called `migrate_schema` three times without changing anything. When `svc_06` (`v2`) actually migrated, that single unexpected change came after 6 identical `v1` runs, so it retried once (seeing no change the second time) and passed in 36.8 ms with 0 calls. On `svc_07`, the second mismatch triggered a split and called DeepSeek (3 calls) to separate `v1` and `v2`.

## Where it did not help

On `bfcl-eval` (`BFCL V4`, `multi_turn_base`) with its unmodified checker:

- `qwen4-max` (`n=6` pairs): 66.67% pass in both modes, 0 saved skills used, 117 vs 97 calls (95% CI `[-10.0, 1.33]`, `p = 0.5000`).
- `glm-5.4` (`n=8` pairs): 62.50% pass in both modes, 0 saved skills used, 173 vs 146 calls (95% CI `[-7.25, 0.25]`, `p = 0.1797`).

No saved workflow ran across 243 `Apto-Memory-Live` calls. Providers already cached 92.71% to 93.86% of the prompt prefix, and parallel tool calls already bundled 2-step actions into one turn. On AppWorld dev checks, tasks needing loops, pagination, and branching across 457 APIs did not fit flat step lists.

Use it when an agent repeats multi-step stateful tasks (about 3+ steps), or when you want to record with one model and replay with another or none. Skip it for short, varied tool calls.

## Reproduce

```bash
python scripts/verify_paper_numbers.py
```

The exact benchmark harnesses and prompts (`OP_DOCS`, `_SYS_ACTION`, `_SYS_PATCH`, `STREAM_12`, `CROSS_SCHEDULE`, `BenchOracleProposer`) are in [experiments/](experiments/). Telemetry JSONLs are LF-normalized via `.gitattributes` for cross-platform checksum verification (original Windows CRLF digests are recorded in `benchmarks/WINDOWS_CRLF_ORIG_SHA256.txt`). The unreviewed preprint PDF is at [paper/apto_memory_v1_1.pdf](paper/apto_memory_v1_1.pdf) (archived on Zenodo: [10.5281/zenodo.25877379](https://doi.org/10.5281/zenodo.25877379), source in [paper/main.tex](paper/main.tex), arXiv source bundle in [paper/apto_memory_arxiv.tar.gz](paper/apto_memory_arxiv.tar.gz)). See [REPRODUCE.md](REPRODUCE.md) for offline and live runs.

## Packaging note

The wheel keeps the original `src/apto_memory` and `src/apto_adapters` files unchanged to match published SHA-256 hashes, with thin alias packages so `import apto_memory` and `import src.apto_memory` return the same objects.

## License

MIT. See [LICENSE](LICENSE).
