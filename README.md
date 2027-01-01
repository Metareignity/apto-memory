# apto-memory

A small Python library (1,020 lines, stdlib only) that saves repeated LLM tool workflows so later runs can replay them without calling the model again.

![Overview of apto-memory v1.1](docs/overview.png)

## How it works

The first time an agent solves a task, `apto-memory` turns concrete IDs (like `svc_01`) into variables (`$v0`, `$v1`) and saves the tool steps, preconditions, and expected state changes as a SHA-256-checked JSONL file.

On later runs it checks those conditions, calls the tools directly, and verifies each output. If a step fails once after a streak of clean runs, it retries once locally. If it keeps failing, it calls the model once to add a branch for the new case while leaving the old version untouched.

## Install

Not on PyPI yet. Install the wheel from the [v1.1.0 release](https://github.com/Metareignity/apto-memory/releases/tag/v1.1.0) or from source:

```bash
pip install https://github.com/Metareignity/apto-memory/releases/download/v1.1.0/apto_memory-1.1.0-py3-none-any.whl
# or from a clone:
pip install .
```

## Example

```python
from apto_adapters import MockProposer, SymbolicSandboxAdapter
from apto_memory import AptoRuntime, Fact, GoalSpec, SkillCompiler, SkillStore

store, compiler, model = SkillStore(), SkillCompiler(), MockProposer()
for name in ("svc_a", "svc_b"):
    env = SymbolicSandboxAdapter(name)
    goal = GoalSpec((Fact("done", (name,)),), goal_id=f"g_{name}")
    res = AptoRuntime(store, compiler, model, env).solve_episode(env.current_obs(), goal)
    print(name, res.solved, res.proposer_calls, res.skill_steps)
# svc_a True 2 0   (model solves it, workflow saved)
# svc_b True 0 2   (replayed without calling the model)
```

Try the temp-directory walkthrough (replay, tool error, `v1 -> v2` change, returning to `v1`):

```bash
python examples/quickstart.py
```

## MCP proxy

Wrap any callable or stdio MCP JSON-RPC 2.0 server (`tools/list`, `tools/call`) and keep saved workflows across sessions:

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

Over stdio:

```bash
apto-mcp-proxy --skills skills.jsonl --cmd python your_mcp_server.py
```

## Summary of results

Full numbers, error analyses, and confidence intervals are in the [preprint PDF](paper/apto_memory_v1_1.pdf) and [PAPER.md](PAPER.md).

Real filesystem task (`WorkspaceCLIAdapter`, 12 episodes, rate-limit sleep excluded):

![Three-model filesystem results](docs/results.png)

| Model | Solved | API calls | Tokens | Time |
|---|---|---:|---:|---:|
| `gemini-3.5-flash-lite` | 100% -> 100% | 68 -> 16 (-76%) | 31,428 -> 8,855 (-72%) | 80.7s -> 20.8s (3.88x) |
| `qwen4-35b-a3b` | 100% -> 100% | 89 -> 11 (-88%) | 41,353 -> 5,527 (-87%) | 81.7s -> 11.0s (7.41x) |
| `deepseek-v4.1-flash-1214` | 8% -> 17% | 120 -> 120 | 66,474 -> 66,989 | 105.4s -> 91.5s (noise) |

- DeepSeek looped on `v1` with thinking disabled and hit the 120-call cap in both runs; its time gap came from API variance on identical work.
- One skill saved by `qwen4-35b-a3b` ran 5 `v1` episodes with no model loaded (29 to 37 ms each) and got DeepSeek past `v1` in 0 calls.
- On a scripted 1,200-episode test (`LOCKED_BENCH`, rule-based oracle, not an LLM), calls dropped 1,047 -> 158 (-85%).
- On `BFCL V4` `multi_turn_base` (`qwen4-max` n=6, `glm-5.4` n=8), no saved skill fired. Parallel tool calls and prompt caching already handled those short tasks.

In short: useful for repeated multi-step stateful tasks (roughly 3+ steps); skip it for short, varied tool calls.

## Reproduce and read more

```bash
python scripts/verify_paper_numbers.py
```

- Preprint PDF: [paper/apto_memory_v1_1.pdf](paper/apto_memory_v1_1.pdf) (Zenodo: [10.5281/zenodo.25877379](https://doi.org/10.5281/zenodo.25877379))
- Details and caveats: [PAPER.md](PAPER.md) and [REPRODUCE.md](REPRODUCE.md)
- Harnesses and prompts: [experiments/](experiments/)
- Telemetry logs and hashes: [benchmarks/](benchmarks/)

## License

MIT. See [LICENSE](LICENSE).
