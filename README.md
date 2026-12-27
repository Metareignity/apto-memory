# apto-memory

Pure-Python-stdlib (`1,020` non-blank LOC, `dependencies = []`) neuro-symbolic procedural memory kernel implementing a Kautz Type 2 verification firewall that compiles recurring tool trajectories into verifiable, zero-token `MacroSkill`s. It separates transient tool noise from genuine schema drift via Bayesian `OutcomeDist` classification (`NOISE` vs. `LATENT_SPLIT`), executes step-level surgical branching melts with zero forgetting, and gates skill invocation via `BetaUtilityGate`.

## Benchmark Highlights

### 3-Vendor Live Replication (Real On-Disk `WorkspaceCLIAdapter`, 12 Episodes)

Identical 12-episode schedule with real files on disk (`service.json`, `.env`, `.service.lock`, `schema_version.txt`), one transient `set_env` flake (`svc_05`), mid-stream `v1 → v2` schema drift (`svc_07`, `svc_08`, `svc_11`), and `v1` retention checks (`svc_09`, `svc_10`). Pacing/backoff sleep (`pace_sleep_ms`) is explicitly excluded from `wall_ms`.

| Vendor / Model | Solve % (`St → Ap`) | API Calls (`St → Ap`, Red %) | Total Tok (`St → Ap`, Red %) | Pure Wall ms (`St → Ap`, Speedup×) | Skill % | Melts | Noise Abs | `v1` Ret Calls | Paired 95% CI (`Ap − St`: calls / tok / wall_ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Google `gemini-3.5-flash-lite` | `100.0% → 100.0%` | `68 → 16` (**`-76.47%`**) | `31,428 → 8,855` (**`-71.82%`**) | `80,718.8 → 20,813.9` (**`3.88×`**) | `79.41%` | `2` | `2` | **`0`** | `[-5.17, -3.42]` / `[-2,328.75, -1,386.25]` / `[-7,726.38, -2,672.69]` |
| Alibaba `qwen4-35b-a3b` | `100.0% → 100.0%` | **`89 → 11` (`-87.64%`)** | **`41,353 → 5,527` (`-86.63%`)** | **`81,700.9 → 11,019.3` (`7.41×`)** | **`89.58%`** | **`1`** | `2` | **`0`** | `[-7.92, -4.75]` / `[-3,709.08, -2,100.83]` / `[-7,453.98, -4,108.02]` |
| DeepSeek `deepseek-v4.1-flash-1214` | `8.33% → 16.67%` | `120 → 120` (`0.0%`) | `66,474 → 66,989` (`-0.77%`) | `105,373.3 → 91,528.6` (`1.15×`) | `10.53%` | `2` | `0` | `2` | `[-0.5, 0.5]` / `[-202.5, 331.25]` / `[-2,085.75, -324.32]` |

### Blind `LOCKED_BENCH` (1,200 Episodes, 4 Modes, Disjoint Topology)

| Mode | Solve % | Calls (Red %) | Sim Tokens (Red %) | Skill % | Ph-B Calls | Ph-B Noise Abs | Ph-B Melts | Ph-C RAG Stale | CPU ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Stateless-Proposer` | `100.0%` | `1,047` (`0.0%`) | `413,860` (`0.0%`) | `0.0%` | `247` | `0` | `0` | `0` | `22.9` |
| `Proposer-Plus-TextRAG` | `100.0%` | `1,052` (`-0.48%`) | `338,432` (`18.23%`) | `0.0%` | `247` | `0` | `0` | `5` | `46.74` |
| `Apto-Memory-Deterministic` | `100.0%` | `203` (`80.61%`) | `42,427` (`89.75%`) | `87.03%` | `68` | `0` | `22` | `0` | `100.74` |
| **`Apto-Memory-Probabilistic`** | **`100.0%`** | **`158` (`84.91%`)** | **`33,022` (`92.02%`)** | **`89.27%`** | **`16`** | **`17`** | **`5`** | **`0`** | **`95.01`** |

Per-seed 10,000-resample paired bootstrap 95% CI (`Apto-Memory-Probabilistic − Stateless-Proposer`): calls `[-179.4, -175.8]`, simulated tokens `[-76,410.8, -75,878.8]`.

### Cross-Vendor Distillation (`qwen4-35b-a3b` → `NONE` → `deepseek-v4.1-flash-1214`)

A single SHA-256-verified JSONL skill compiled by `qwen4-35b-a3b` (`svc_00`, `8` calls, `3,760` tokens, `6,909.911 ms`) solved **`5/5` subsequent `v1` episodes with zero active model (`NONE`)** in `29.03–36.805 ms` — including absorbing a `set_env` flake on `svc_05` in `29.747 ms` (**`232.3×` faster** than cold start) — and **rescued `deepseek-v4.1-flash-1214` on `svc_08 (v1)` at `0` calls / `26.998 ms`** (`255.9×` faster than Qwen cold start), achieving **`10/10` (`100%`)** solve rate in `17` total calls (`8,615` tokens). On `svc_06 (v2)` (first `v2` episode), a harmless no-op `migrate_schema` step recorded during Qwen's `v1` compile produced its first real `migrated(svc_06)` diff; `OutcomeDist` classified that 1st mismatch as `NOISE`, auto-retried once (`added=[]`), completed the service in `0` LLM calls / `36.84 ms`, and then properly escalated to `LATENT_SPLIT` (`melts=1`, `3` DeepSeek calls) on `svc_07 (v2)`.

## Install

```bash
pip install apto-memory
```

Pure Python `>= 3.11`, zero runtime dependencies, universal `py3-none-any` wheel. Optional test runner: `pip install -e ".[dev]"`.

## 10-Line Quickstart

```python
from apto_adapters import MockProposer, SymbolicSandboxAdapter
from apto_memory import AptoRuntime, Fact, GoalSpec, SkillCompiler, SkillStore

store, compiler, proposer = SkillStore(), SkillCompiler(), MockProposer()
for entity in ("svc_a", "svc_b"):
    env = SymbolicSandboxAdapter(entity)
    goal = GoalSpec((Fact("done", (entity,)),), goal_id=f"g_{entity}")
    res = AptoRuntime(store, compiler, proposer, env).solve_episode(env.current_obs(), goal)
    print(entity, res.solved, res.proposer_calls, res.skill_steps)
# svc_a True 2 0   (cold start compiles parameterized MacroSkill)
# svc_b True 0 2   (zero-token replay on unseen entity)
```

Run the full real-disk demo (cold start → transfer → flake absorption → `v1 → v2` surgical melt → `v1` retention):

```bash
python examples/quickstart.py
```

## Drop-In `MCPToolProxy`

Wrap any callable or stdio MCP JSON-RPC 2.0 server (`tools/list`, `tools/call`) with zero-token replay and SHA-256-verified JSONL skill persistence:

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

Or run the CLI middleware over stdio:

```bash
apto-mcp-proxy --skills skills.jsonl --cmd python your_mcp_server.py
```

## When to Use vs. When NOT to Use

| Workload Profile | Recommendation | Evidence |
|---|---|---|
| Recurring `≥ 3–5`-step stateful workflows (DevOps, CLI repair, ticket/API pipelines) with occasional flakes or schema drift | **Use `apto-memory`** | `-76.47%` to `-87.64%` calls, `-71.82%` to `-86.63%` tokens, `3.88×–7.41×` speedup on Gemini & Qwen; `100%` `v1` retention; `0` calls in Phase 2 cross-vendor transfer |
| Cross-vendor distillation (strong teacher compiles once, cheap/no model replays) | **Use `apto-memory`** | `qwen4-35b-a3b → NONE → deepseek-v4.1-flash-1214`: `10/10` solved, `0` Phase-2 calls, rescued DeepSeek on `v1` (`0` calls) |
| Low-repetition `1–2`-step ad-hoc tool calls with native parallel function calling (`BFCL V4` `multi_turn_base`) | **Do NOT use (native parallel FC wins)** | `qwen4-max` (`n=6`, `66.67%` both, `macro_invocations=0`, `-17.09%` calls CI `[-10.0, 1.333]`) and `glm-5.4` (`n=8`, `62.50%` both, `macro_invocations=0`, `-15.61%` calls CI `[-7.25, 0.25]`) — both CIs span `0`, `92.71%–93.86%` prompt prefix already cached |
| Unbounded dynamic loops/conditionals over heterogeneous API schemas (`AppWorld`) | **Not yet supported** | Linear `MacroSkill`s lack control-flow loops/branches; reserved for future work |

## Verify All Published Numbers

```bash
python scripts/verify_paper_numbers.py
```

See the compiled 12-page arXiv/Zenodo preprint [paper/apto_memory_v1_1.pdf](paper/apto_memory_v1_1.pdf) (source: [paper/main.tex](paper/main.tex), archive: [paper/apto_memory_arxiv.tar.gz](paper/apto_memory_arxiv.tar.gz)), [PAPER.md](PAPER.md), and [REPRODUCE.md](REPRODUCE.md) for offline/live reproduction steps.

## Package Layout Note

To preserve byte-identical SHA-256 parity with the sealed research modules (whose internal imports use `src.apto_memory.*`), the wheel installs both `src.apto_memory`/`src.apto_adapters` and top-level alias packages `apto_memory`/`apto_adapters`. Both point to the exact same module objects (`apto_memory.Fact is src.apto_memory.Fact`).

## License

MIT License — see [LICENSE](LICENSE).
