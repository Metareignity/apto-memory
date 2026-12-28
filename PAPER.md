# apto-memory: Saving and Replaying Repeated LLM Tool Workflows

**Technical Report (v1.1.0)**

See [paper/apto_memory_v1_1.pdf](paper/apto_memory_v1_1.pdf) for the 12-page PDF with figures and per-seed/per-episode tables, or [paper/main.tex](paper/main.tex) for the LaTeX source.

## Summary

When an agent runs the same multi-step workflow across many services or records, it normally calls the LLM for every step each time. Retrieval memory saves text notes to put in later prompts, but the model still runs on every step and outdated notes can cause mistakes after a tool update.

`apto-memory` saves a finished tool trace as a plain step list (`MacroSkill`) with variable placeholders (`$v0`, `$v1`, ...) in a SHA-256-checked JSONL file. Later runs check preconditions, call the tools directly, and check each returned state change. The core (`src/apto_memory/`) is 1,020 lines of Python standard library with no external dependencies and no built-in `hash()` calls.

## How it works

1. **Variables and outputs.** `SkillCompiler.lift_single_trace` swaps concrete IDs for `$v0`, `$v1`, ... and keeps only the facts removed by the step or a later step (plus facts using IDs created earlier). During replay, `AptoRuntime._bind_diff_outputs` reads newly created IDs from a step's output so later steps can use them.
2. **Retry vs. fix (`OutcomeDist`).** Each step keeps a weighted count of seen state changes (`decay = 0.98`). After `n` identical runs and one mismatch, the mismatch share is `1 / (1 + sum_{j=1}^n 0.98^j)`. At `n = 4` that share is `0.208` (escalate to model); starting at `n = 5` it drops to `0.175` (treated as `NOISE`, retry once locally).
3. **Keeping old and new versions.** When a mismatch repeats (`LATENT_SPLIT`), the runtime sends one `ContradictionPacket` to the model. If the patch gives a distinguishing fact `g`, the old skill requires `g` to be absent and the new branch requires `g` to be present, so both cannot match the same state.
4. **Skipping broken skills (`BetaUtilityGate`).** Each skill tracks a running success rate (`Beta(2, 1)` prior) and turns off automatically if its rate drops below `0.65` or expected savings go negative.

## Results (checked with `scripts/verify_paper_numbers.py`)

### Synthetic scripted test (`LOCKED_BENCH`, 1,200 episodes, 5 seeds)

This test uses a rule-based Python oracle (`experiments/apto_memory_bench_env.py`), not an LLM (0.28 s total runtime), and a scripted `TextRAGMemory` error rule. The logged `sim_tokens` column also used asymmetric per-call pricing (`395.3` vs `209.0` tok/call, omitting `15 * len(ops)` on `apto-memory`); at equal per-call cost the saving equals the call saving (`84.91%`), not `92.02%`.

| Mode | Solved | Calls | Logged `sim_tokens` | Steps replayed | Phase B (calls/splits/retries) | Phase C (calls/splits/scripted) | CPU ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| `Stateless-Proposer` | 100.0% | 1,047 | 413,860 | 0.0% | 247/0/0 | 265/0/0 | 22.90 |
| `Proposer-Plus-TextRAG` | 100.0% | 1,052 | 338,432 | 0.0% | 247/0/0 | 270/0/5 | 46.74 |
| `Apto-Memory-Deterministic` | 100.0% | 203 | 42,427 | 87.03% | 68/22/0 | 20/5/0 | 100.74 |
| `Apto-Memory-Probabilistic` | 100.0% | 158 | 33,022 | 89.27% | 16/5/17 | 32/5/0 | 95.01 |

Per-seed 95% paired bootstrap intervals (`Apto-Memory-Probabilistic - Stateless-Proposer`): calls `[-179.4, -175.8]`. Retrying isolated errors cut Phase B calls from 68 to 16 compared to splitting on every mismatch, at the price of a one-episode delay in Phase C (32 vs 20 calls, same 5 splits).

### Real filesystem task (`WorkspaceCLIAdapter`, 12 episodes, `pace_sleep_ms` excluded)

| Model | Solved (plain -> apto) | Calls (plain -> apto) | Tokens (plain -> apto) | Wall s (plain -> apto) | Steps replayed | Splits/retries | Calls on v1 return |
|---|---|---:|---:|---:|---:|---:|---:|
| `gemini-3.5-flash-lite` | 100% -> 100% | 68 -> 16 (-76.47%) | 31,428 -> 8,855 (-71.82%) | 80.7 -> 20.8 (3.88x) | 79.41% | 2/2 | 0 |
| `qwen4-35b-a3b` | 100% -> 100% | 89 -> 11 (-87.64%) | 41,353 -> 5,527 (-86.63%) | 81.7 -> 11.0 (7.41x) | 89.58% | 1/2 | 0 |
| `deepseek-v4.1-flash-1214` | 8.33% -> 16.67% | 120 -> 120 (0.00%) | 66,474 -> 66,989 (+0.77%) | 105.4 -> 91.5 (API var.) | 10.53% | 2/0 | 2 |

DeepSeek's 13.85 s wall-time difference comes from API variance on identical-work episodes (14.27 s saved across episodes 0-7 and 11). Real per-call tokens were slightly higher with `apto-memory` (`553.4` vs `462.2` Gemini, `502.5` vs `464.6` Qwen, `558.2` vs `554.0` DeepSeek).

### Cross-model run (`qwen4-35b-a3b` -> `NONE` -> `deepseek-v4.1-flash-1214`)

All 10 episodes passed (17 total calls, 8,615 tokens). `qwen4-35b-a3b` solved `svc_00` (`v1`) in 8 calls (6,909.911 ms). Episodes 1 to 5 ran with no model (`NONE`) in 29.03 to 36.805 ms each, retrying through a `set_env` error on `svc_05` (29.747 ms, 232.3x faster than `svc_00`). On `svc_06` (`v2`), Qwen's trace had three harmless no-op `migrate_schema` calls (`expected_diff = {}`), so the first real migration result hit the retry rule (`p2 = 0.152`), retried once (returning no change), and passed in 36.84 ms with 0 calls. On `svc_07`, the second mismatch called DeepSeek (3 calls, 1,930 tokens) to split `v1` and `v2`. On `svc_08` (`v1`), Qwen's saved skill ran in 26.998 ms with 0 calls (255.9x faster than `svc_00`). On `svc_09` (`v2`), DeepSeek's mistyped `v1` condition on the new branch did not match, so it fell back to 6 normal calls and saved clean `sk_33320136ce9efa74`.

## Where it did not help

- **`BFCL V4` `multi_turn_base` (`qwen4-max`, `n=6`; `glm-5.4`, `n=8`):** Zero saved skills ran across 243 `Apto-Memory-Live` calls. Call differences (`-17.09%` and `-15.61%`) had bootstrap intervals crossing zero (`[-10.0, 1.333]` and `[-7.25, 0.25]`), and providers already cached 92.71% to 93.86% of prompt prefixes. Parallel tool calls handled 2-step pairs in one turn.
- **`AppWorld` dev checks:** Tasks needing search loops, pagination, and branching across 457 APIs need control flow that flat step sequences lack.

## Limitations

1. Harmless no-op steps from the first run (like in `svc_06`) are not stripped yet.
2. Skills are flat step lists with no loops or `if/else` blocks.
3. Live runs cover 12 episodes per model on one 6-action filesystem task; larger MCP workloads are not tested yet.
