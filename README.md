# apto-memory

`apto-memory` saves repeated LLM tool workflows as plain Python-checked skill files so later runs do not have to call the model again. The core (`src/apto_memory/`) is 1,020 lines of Python standard library with no dependencies.

Here is the basic loop. The first time an agent finishes a task, `apto-memory` replaces specific IDs (like `svc_01`) with variables (`$v0`, `$v1`) and saves the tool steps, conditions, and expected state changes to a JSONL file with a SHA-256 hash. On the next run, it checks the conditions, runs the tools directly, and compares each result against what it recorded. If a step fails once after a steady streak of clean runs, it retries once locally. If it keeps failing, it calls the model once to patch the workflow, keeping the old version for old inputs and adding a separate branch for the new ones.

## Install and quick example

```bash
pip install apto-memory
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
# svc_a True 2 0   (model runs, skill saved)
# svc_b True 0 2   (replayed directly on a new entity)
```

To try a real temp-directory run (first run, replay, simulated tool error, `v1 -> v2` update, and going back to `v1`):

```bash
python examples/quickstart.py
```

## Using it with MCP

`MCPToolProxy` wraps any callable or stdio MCP JSON-RPC 2.0 server (`tools/list`, `tools/call`) and saves learned skills to JSONL across sessions:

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

Or run it over stdio:

```bash
apto-mcp-proxy --skills skills.jsonl --cmd python your_mcp_server.py
```

## Results

All numbers come from the JSONL logs in `benchmarks/telemetry/` and can be re-checked with `python scripts/verify_paper_numbers.py`.

### Real filesystem task (`WorkspaceCLIAdapter`, 12 episodes)

Each episode edits real files on disk (`service.json`, `.env`, `.service.lock`, `schema_version.txt`). Episode 5 injects one `set_env` error, episodes 7, 8, and 11 switch to `v2` (needing `migrate_schema` first), and episodes 9 and 10 switch back to `v1`. Rate-limit sleep (`pace_sleep_ms`) is excluded from wall time.

| Model | Solved (plain -> apto) | API calls (plain -> apto) | Tokens (plain -> apto) | Wall s (plain -> apto) | Steps replayed | Splits | Retries | v1 comeback calls |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Google `gemini-3.5-flash-lite` | 100% -> 100% | 68 -> 16 (-76.47%) | 31,428 -> 8,855 (-71.82%) | 80.7 -> 20.8 (3.88x) | 79.41% | 2 | 2 | 0 |
| Alibaba `qwen4-35b-a3b` | 100% -> 100% | 89 -> 11 (-87.64%) | 41,353 -> 5,527 (-86.63%) | 81.7 -> 11.0 (7.41x) | 89.58% | 1 | 2 | 0 |
| DeepSeek `deepseek-v4.1-flash-1214` | 8.33% -> 16.67% | 120 -> 120 (0.00%) | 66,474 -> 66,989 (+0.77%) | 105.4 -> 91.5 (1.15x) | 10.53% | 2 | 0 | 2 |

DeepSeek kept looping on `v1` with thinking turned off and hit the 120-call cap in both runs. Once it finished `v2` on `svc_07`, the saved skill finished `svc_08` without calling the model.

### Synthetic held-out test (`LOCKED_BENCH`, 1,200 episodes)

Five held-out seeds (`100..104`), 60 episodes per seed, four phases (clean, noisy, changed rules, combined plus traps), using different names from the dev split.

| Mode | Solved | Calls | Sim tokens | Steps replayed | Phase B calls (splits / retries) | Phase C stale errors | CPU ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Stateless-Proposer` | 100.0% | 1,047 | 413,860 | 0.0% | 247 (0 / 0) | 0 | 22.90 |
| `Proposer-Plus-TextRAG` | 100.0% | 1,052 | 338,432 | 0.0% | 247 (0 / 0) | 5 | 46.74 |
| `Apto-Memory-Deterministic` | 100.0% | 203 | 42,427 | 87.03% | 68 (22 / 0) | 0 | 100.74 |
| `Apto-Memory-Probabilistic` | 100.0% | 158 | 33,022 | 89.27% | 16 (5 / 17) | 0 | 95.01 |

Per-seed 95% bootstrap intervals (`Apto-Memory-Probabilistic - Stateless-Proposer`): calls `[-179.4, -175.8]`, simulated tokens `[-76,410.8, -75,878.8]`.

### Sharing one skill file across models

In `apto_memory_m2_live_cross_qwen_to_deepseek.jsonl`, `qwen4-35b-a3b` solved `svc_00` (`v1`) in 8 calls (6,909.9 ms) and wrote one skill file. Episodes 1 through 5 ran with no model loaded (`NONE`) in 29.0 to 36.8 ms each, including retrying through a `set_env` error on `svc_05` (29.7 ms, 232.3x faster than `svc_00`). Episodes 6 through 9 switched to `deepseek-v4.1-flash-1214`. All 10 episodes passed (17 calls total, 8,615 tokens), and Qwen's `v1` skill handled `svc_08` in 27.0 ms with 0 calls.

What happened on `svc_06`: Qwen's `v1` run had called `migrate_schema` three times as harmless no-ops. When `svc_06` (`v2`) actually migrated, that unexpected change came after 6 identical `v1` runs, so it hit the retry rule once (seeing no further change on the second try) and passed in 36.8 ms with 0 calls. On `svc_07`, the second mismatch triggered a split and called DeepSeek (3 calls) to separate `v1` and `v2`.

## Where it does not help

We ran `bfcl-eval` (`BFCL V4`, `multi_turn_base`) with its unmodified checker:

- `qwen4-max` (`n=6` pairs): 66.67% pass in both modes, `macro_invocations = 0`, 117 vs 97 calls (95% CI `[-10.0, 1.33]`, `p = 0.5000`).
- `glm-5.4` (`n=8` pairs): 62.50% pass in both modes, `macro_invocations = 0`, 173 vs 146 calls (95% CI `[-7.25, 0.25]`, `p = 0.1797`).

No saved skill fired across 243 `Apto-Memory-Live` calls. Providers already cached 92.71% to 93.86% of prompt prefixes, and parallel tool calls already grouped short 2-step actions into a single turn. On AppWorld dev checks, tasks needing loops, pagination, and branching across 457 APIs went past what flat step sequences can express.

In short: it helps when an agent repeats multi-step stateful tasks (about 3+ steps), or when you want to record with one model and replay with another or none. It does not help on short, varied tool calls.

## Reproduce

```bash
python scripts/verify_paper_numbers.py
```

The PDF is at [paper/apto_memory_v1_1.pdf](paper/apto_memory_v1_1.pdf) (LaTeX in [paper/main.tex](paper/main.tex), arXiv archive in [paper/apto_memory_arxiv.tar.gz](paper/apto_memory_arxiv.tar.gz)). See [REPRODUCE.md](REPRODUCE.md) for offline and live runs.

## Packaging note

The wheel keeps the original `src/apto_memory` and `src/apto_adapters` files unchanged to match published SHA-256 hashes, with thin alias packages so `import apto_memory` and `import src.apto_memory` return the same objects.

## License

MIT. See [LICENSE](LICENSE).
