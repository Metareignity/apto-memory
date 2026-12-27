# apto-memory: Verifiable Zero-Token Procedural Skill Compilation with Bayesian Drift Diagnosis

**Technical Report (v1.1.0)**

## Abstract

Tool-using language model agents repeatedly pay full LLM inference, prompt-token, and latency costs to rediscover identical multi-step procedures, while text-based memory systems (RAG over prose guidelines) continue injecting stale instructions into context windows without formal execution guarantees. We present **`apto-memory`**, a pure-Python-stdlib (`1,020` non-blank LOC, zero runtime dependencies) neuro-symbolic procedural memory kernel structured as a Kautz Type 2 verification firewall. Instead of retrieving text hints into prompts, `apto-memory` lifts successful tool trajectories into variable-bound, SHA-256-verified `MacroSkill` graphs with dynamic output binding, executes them deterministically at **zero LLM calls** on unseen entities, separates transient execution glitches from structural schema drift using a decayed Shannon-entropy `OutcomeDist` classifier (`NOISE` vs. `LATENT_SPLIT`), performs step-level surgical branching melts with zero catastrophic forgetting, and suppresses unreliable skills via a `BetaUtilityGate`.

Across a blind, symbol-disjoint 1,200-episode `LOCKED_BENCH` suite, `apto-memory` cuts proposer calls by **`84.91%`** (`1,047 → 158`, per-seed 95% CI `[-179.4, -175.8]`) and simulated tokens by **`92.02%`** (`413,860 → 33,022`, CI `[-76,410.8, -75,878.8]`) with `0` stale-memory errors (vs. `5` for `Proposer-Plus-TextRAG`), reducing noise-induced melts by `76.47%` (`68 → 16` Phase-B calls) relative to deterministic invalidation. On a live, real-filesystem 12-episode `WorkspaceCLIAdapter` benchmark across three model families, `apto-memory` achieves **`-76.47%` calls / `-71.82%` tokens / `3.88×` speedup** on Google `gemini-3.5-flash-lite` and **`-87.64%` calls / `-86.63%` tokens / `7.41×` speedup** on Alibaba `qwen4-35b-a3b` (`0` `v1` retention calls on both), while rescuing DeepSeek `deepseek-v4.1-flash-1214` from its `0/7` `v1` loop during live cross-vendor handoff (`10/10` solved, `0` Phase-2 calls, `232.3×–255.9×` faster than cold start). Equally importantly, we report honest empirical boundaries: on `BFCL V4` `multi_turn_base` (`qwen4-max`, `n=6`; `glm-5.4`, `n=8`), native parallel function calling saturates low-repetition 2-step sequences with `macro_invocations = 0` and bootstrap CIs spanning zero.

---

## 1. Introduction

Production tool-using agents face a structural inefficiency: executing the same recurring workflow across distinct entities (`svc_01`, `svc_02`, ..., `svc_N`) invokes autoregressive decoding on every single step. Common mitigations store natural-language "lessons" or trajectory snippets in vector stores (`TextRAG`). That approach suffers from three systemic defects:

1. **Non-zero marginal inference cost:** Retrieved prose still consumes prompt tokens and still requires full LLM decoding at every step.
2. **Stale-context poisoning:** When environment schemas drift (`v1 → v2`), unverified text tips stay retrieved and induce avoidable failures.
3. **Brittleness under noise:** Deterministic caches invalidate an entire procedure on a single transient I/O flake, triggering costly replanning.

`apto-memory` reframes procedural memory as **verified symbolic compilation**. The LLM acts strictly as a slow-path teacher and contradiction diagnostician; the runtime kernel acts as a fast-path symbolic VM that verifies every precondition, postcondition, and dynamic return-value binding against actual environment observations.

---

## 2. Architecture & Kautz Type 2 Verification Firewall

Following Kautz's taxonomy, `apto-memory` places a **Type 2 neuro-symbolic firewall** between any neural proposer $\mathcal{P}$ and tool execution: every proposed `ActionCall` and `PatchProposal` is schema-validated against currently permitted operators `allowed_ops`, and compiled skills are stored solely as pure JSON records protected by per-record SHA-256 digests (`zero pickle`, zero arbitrary code execution).

### 2.1 Variable-Bound Lifting & Dynamic Output Binding

Given a solved trajectory $\tau = \{(s_t, a_t, s_{t+1})\}_{t=0}^{T-1}$ and goal $G$, `SkillCompiler.lift_single_trace` extracts a minimal variable mapping $\sigma$ replacing concrete entity strings with canonical variables `$v0`, `$v1`, ... in deterministic sorted order. For each step $t$, preconditions `pre_facts` retain facts consumed in $\Delta_t = s_{t+1} \setminus s_t$ or later steps, plus any facts referencing dynamically bound arguments produced by earlier steps.

During replay, `AptoRuntime._bind_diff_outputs` incrementally extends the binding map $\theta$ whenever a step's observed effect diff $\Delta^{\text{obs}}_t$ matches `expected_diff_schema` containing previously unbound output variables (e.g., session tokens or newly created resource IDs). Digests use canonical sorted JSON and `hashlib.blake2b(digest_size=16)`, eliminating `PYTHONHASHSEED` drift.

### 2.2 Bayesian Drift Diagnosis (`OutcomeDist`: `NOISE` vs. `LATENT_SPLIT`)

Each skill step maintains a sparse exponentially decayed outcome distribution over canonical `EffectDiff` digests with decay factor $\gamma = 0.98$. Upon observing a new diff $d$, existing weights decay by $\gamma$ and $d$ receives weight $+1.0$:

$$w_i \leftarrow \gamma w_i + \mathbb{1}[i = d], \qquad p_i = \frac{w_i}{\sum_j w_j}, \qquad H = -\sum_i p_i \log_2 p_i.$$

Let $p_{(1)} \ge p_{(2)}$ denote the top two empirical probabilities and $W = \sum_j w_j$. Conflicts are classified as:

$$\text{classify}(p_{(1)}, p_{(2)}, H, W) = \begin{cases} \text{CLEAN} & \text{if } p_{(1)} \ge 0.95 \text{ or } |\mathcal{D}| \le 1, \\ \text{LATENT\_SPLIT} & \text{if } p_{(2)} \ge 0.20 \text{ or } (H \ge 0.75 \land W \ge 3.0), \\ \text{NOISE} & \text{if } p_{(1)} \ge 0.80 \land H < 0.75, \\ \text{LATENT\_SPLIT} & \text{otherwise.} \end{cases}$$

When classified as `NOISE`, the runtime absorbs the glitch and retries the exact step once without modifying the skill or calling the LLM. When classified as `LATENT_SPLIT`, it emits a structured `ContradictionPacket` containing the failing state, retained passing contexts, expected/observed diffs, and Shannon entropy $H$, escalating **once** to the proposer for a minimal patch.

### 2.3 Surgical Branching Melt (Zero Forgetting)

Upon receiving a `PatchProposal(kind="branch", ...)`, `SkillCompiler.surgical_melt` preserves the original skill (`sk`) by attaching negative guard `add_neg_pre_facts` at the contradicting step index $t^*$, and spawns a specialized sibling (`skb_*`) carrying positive guard `add_pre_facts` and the patched action/effect suffix. Because `v1` and `v2` paths remain strictly disjoint via positive/negative guards, `v1` retention requires zero retraining.

### 2.4 `BetaUtilityGate`

Every `MacroSkill` tracks execution reliability as a conjugate Beta posterior $(\alpha, \beta)$ initialized at $(2, 1)$ with posterior mean $\hat{p} = \alpha / (\alpha + \beta)$. A skill is invoked only when reliability and expected cost savings against proposer cost $C_{\text{prop}}$ and step cost $C_{\text{step}}$ remain positive:

$$\hat{p} \ge p_{\min} \quad \text{and} \quad \mathbb{E}[\Delta C] = \hat{p} \cdot \bar{k}_{\text{saved}} C_{\text{prop}} - (1 - \hat{p}) \cdot \bar{s}_{\text{skill}} C_{\text{step}} > 0.$$

---

## 3. Experimental Hygiene & Reproducibility Controls

1. **Frozen Kernel Hashes:** All Phase 4 experiments executed against the byte-identical v1.1 `src/apto_memory/` kernel (`1,020` nbl) verified by SHA-256 before and after every benchmark run.
2. **Disjoint `DEV` / `LOCKED` Splits:** `LOCKED_BENCH` shares zero operator names, relation names, entity prefixes, or drift attribute tokens with `DEV_BENCH`, and was executed single-shot with non-overwrite guards.
3. **Honest Wall-Clock Accounting:** Client-side rate-limit pacing and retry backoff (`pace_sleep_ms`) are recorded separately and subtracted from `wall_ms`.
4. **Statistical Uncertainty:** All deltas report `10,000`-resample paired bootstrap 95% confidence intervals (`seed = 2026`), recomputable offline via `python scripts/verify_paper_numbers.py` against SHA-256-checksummed telemetry in `benchmarks/telemetry/`.
5. **Determinism & Secret Hygiene:** Zero built-in Python `hash()` calls appear in any kernel, adapter, or middleware module; `PYTHONHASHSEED=1` vs. `999` produces byte-identical serialized JSONL skill stores. API keys are read strictly from process environment variables and never persisted.

---

## 4. Results

### 4.1 Blind `LOCKED_BENCH` (1,200 Episodes, 4 Modes)

| Mode | Solve % | Calls | Call Red % | Sim Tokens | Tok Red % | Skill % | Ph-B Calls | Ph-B Noise Abs | Ph-B Melts | Ph-C Calls | Ph-C Melts | Ph-C RAG Stale | Ph-D Calls | CPU ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Stateless-Proposer` | `100.0%` | `1,047` | `0.0%` | `413,860` | `0.0%` | `0.0%` | `247` | `0` | `0` | `265` | `0` | `0` | `310` | `22.9` |
| `Proposer-Plus-TextRAG` | `100.0%` | `1,052` | `-0.48%` | `338,432` | `18.23%` | `0.0%` | `247` | `0` | `0` | `270` | `0` | `5` | `310` | `46.74` |
| `Apto-Memory-Deterministic` | `100.0%` | `203` | `80.61%` | `42,427` | `89.75%` | `87.03%` | `68` | `0` | `22` | `20` | `5` | `0` | `70` | `100.74` |
| **`Apto-Memory-Probabilistic`** | **`100.0%`** | **`158`** | **`84.91%`** | **`33,022`** | **`92.02%`** | **`89.27%`** | **`16`** | **`17`** | **`5`** | **`32`** | **`5`** | **`0`** | **`65`** | **`95.01`** |

Per-seed paired bootstrap 95% CI (`Apto-Memory-Probabilistic − Stateless-Proposer`): `calls` mean `-177.8` `[-179.4, -175.8]`, `sim_tokens` mean `-76,167.6` `[-76,410.8, -75,878.8]`. In noisy Phase B, probabilistic classification cuts calls by **`76.47%`** vs. deterministic melting (`68 → 16`), absorbing `17` flakes with `5` melts instead of `22`. While `Proposer-Plus-TextRAG` saves `18.23%` simulated tokens via shorter prose prompts, it fails to reduce calls (`1,052` vs. `1,047`) and incurs `5` stale-memory errors during Phase-C drift.

### 4.2 3-Vendor Live Replication (Real On-Disk `WorkspaceCLIAdapter`, 12 Episodes)

| Vendor / Model | Solve % (`St → Ap`) | API Calls (`St → Ap`, Red %) | Total Tok (`St → Ap`, Red %) | Pure Wall ms (`St → Ap`, Speedup×) | Pace Sleep ms (`St / Ap`) | Skill % | Melts | Noise Abs | `v1` Ret Calls | Paired 95% CI (`Ap − St`: calls / tok / wall_ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Google `gemini-3.5-flash-lite` | `100.0% → 100.0%` | `68 → 16` (**`-76.47%`**) | `31,428 → 8,855` (**`-71.82%`**) | `80,718.8 → 20,813.9` (**`3.88×`**) | `301,500.0 / 67,500.0` | `79.41%` | `2` | `2` | **`0`** | `[-5.17, -3.42]` / `[-2,328.75, -1,386.25]` / `[-7,726.38, -2,672.69]` |
| Alibaba `qwen4-35b-a3b` | `100.0% → 100.0%` | **`89 → 11` (`-87.64%`)** | **`41,353 → 5,527` (`-86.63%`)** | **`81,700.9 → 11,019.3` (`7.41×`)** | `44,000.0 / 5,000.0` | **`89.58%`** | **`1`** | `2` | **`0`** | `[-7.92, -4.75]` / `[-3,709.08, -2,100.83]` / `[-7,453.98, -4,108.02]` |
| DeepSeek `deepseek-v4.1-flash-1214` | `8.33% → 16.67%` | `120 → 120` (`0.0%`) | `66,474 → 66,989` (`-0.77%`) | `105,373.3 → 91,528.6` (`1.15×`) | `59,500.0 / 59,500.0` | `10.53%` | `2` | `0` | `2` | `[-0.5, 0.5]` / `[-202.5, 331.25]` / `[-2,085.75, -324.32]` |

All `rejected_proposals` were `0` across all three vendors. On `qwen4-35b-a3b`, a single surgical melt (`svc_08`) mastered `svc_09`, `svc_10`, and `svc_11` in `0` calls each. On `deepseek-v4.1-flash-1214`, the base model looped on `v1` (`0/7`), exhausting the `120`-call fuse in both modes; however, `Apto-Memory-Live` compiled DeepSeek's successful `v2` solve immediately and replayed the next `v2` episode at `0` calls, doubling solve rate (`8.33% → 16.67%`).

### 4.3 Live Cross-Vendor Distillation (`qwen4-35b-a3b` → `NONE` → `deepseek-v4.1-flash-1214`)

| Ep | Phase | Service | Ver | Flake | Active Model | Solved | Calls | Tokens | Pure Wall ms | Steps | Skill Steps | Melts | Noise Abs |
|---:|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `0` | `phase1_model_a` | `svc_00` | `v1` | — | `qwen4-35b-a3b` | `1` | `8` | `3,760` | `6,909.911` | `8` | `0` | `0` | `0` |
| `1` | `phase2_no_model` | `svc_01` | `v1` | — | `NONE` | `1` | `0` | `0` | `31.5` | `8` | `8` | `0` | `0` |
| `2` | `phase2_no_model` | `svc_02` | `v1` | — | `NONE` | `1` | `0` | `0` | `36.805` | `8` | `8` | `0` | `0` |
| `3` | `phase2_no_model` | `svc_03` | `v1` | — | `NONE` | `1` | `0` | `0` | `34.595` | `8` | `8` | `0` | `0` |
| `4` | `phase2_no_model` | `svc_04` | `v1` | — | `NONE` | `1` | `0` | `0` | `29.03` | `8` | `8` | `0` | `0` |
| `5` | `phase2_no_model` | `svc_05` | `v1` | `set_env` | `NONE` | `1` | `0` | `0` | `29.747` | `9` | `9` | `0` | `1` |
| `6` | `phase3_model_b` | `svc_06` | `v2` | — | `deepseek-v4.1-flash-1214` | `1` | `0` | `0` | `36.84` | `9` | `9` | `0` | `1` |
| `7` | `phase3_model_b` | `svc_07` | `v2` | — | `deepseek-v4.1-flash-1214` | `1` | `3` | `1,930` | `2,497.578` | `6` | `4` | `1` | `0` |
| `8` | `phase3_model_b` | `svc_08` | `v1` | — | `deepseek-v4.1-flash-1214` | `1` | `0` | `0` | `26.998` | `8` | `8` | `0` | `0` |
| `9` | `phase3_model_b` | `svc_09` | `v2` | — | `deepseek-v4.1-flash-1214` | `1` | `6` | `2,925` | `4,499.741` | `6` | `0` | `0` | `0` |

Totals: **`10/10` solved**, `17` calls, `8,615` tokens, `phase2_calls = 0`, `v1_ret_calls = 0`. Phase 2 ran with `_NullProposer` (`NONE`), absorbing `set_env` flake on `svc_05` at `29.747 ms` (**`232.3×` faster** than Qwen's `6,909.911 ms` cold start). On `svc_08 (v1)`, Qwen's preserved skill rescued DeepSeek from its standalone `0/7` `v1` loop at `0` calls / `26.998 ms` (**`255.9×` faster** than cold start).

> **Forensic Note on `Ep 6 (svc_06, v2)` (`Solved=1, Calls=0, Noise Abs=1`):** Inspection of the companion skill snapshots (`sk_1301e3c66b2a6ead`) reveals that `qwen4-35b-a3b`'s `svc_00 (v1)` compile included three harmless `v1` no-op `migrate_schema` calls (`expected_diff = {added: [], removed: []}`) between `add_auth_header` and `set_config`: `['remove_lock', 'set_env', 'add_auth_header', 'migrate_schema', 'migrate_schema', 'migrate_schema', 'set_config', 'run_healthcheck']`. On `svc_06 (v2)`, step `3` (`migrate_schema`) actually migrated the `v2` schema, returning `added=[migrated(svc_06)]`. With `6` prior clean `v1` observations (`svc_00..svc_05`) in `OutcomeDist(decay=0.98)`, the *first* unexpected diff was statistically classified as `NOISE` (`noise_absorbed=1`), triggering one automatic retry (`steps=9, skill_steps=9`). On retry, `svc_06` was already migrated, so `migrate_schema` returned `added=[]` — matching the `v1` expectation — and steps `4..7` completed cleanly at `0` LLM calls / `36.84 ms`. On `svc_07 (v2)`, the *second* mismatch pushed `OutcomeDist` into `LATENT_SPLIT` (`melts=1`), escalating to `deepseek-v4.1-flash-1214` (`3` calls, `1,930` tokens). DeepSeek added the exact negative guard `neg=[('schema',['$v0','v2'])]` onto Qwen's `v1` skill (`sk_1301e3c66b2a6ead`), but emitted `'v1'` instead of `'v2'` on `skb_04f572010dad0c09`, causing `svc_09 (v2)` to fall back safely to `6` primitive calls and compile a clean `v2` skill (`sk_33320136ce9efa74`) without corrupting `v1`.

---

## 5. Empirical Scope Boundaries (`BFCL V4` & `AppWorld`)

### 5.1 `BFCL V4` `multi_turn_base` (Native Parallel Tool Calling)

Evaluated with unmodified official `multi_turn_checker` (`bfcl-eval`), paired resumable runs on `DEV_SUBSET` before hitting free-tier quota ceilings:

| Model | Pairs (`n`) | Pass % (`St / Ap`) | Calls (`St / Ap`, Red %) | Total Tok (`St / Ap`, Red %) | Cached Prompt % (`St / Ap`) | Pure Wall ms (`St / Ap`) | Macro Inv | Paired 95% CI (`Ap − St`: calls / tok / wall_ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `qwen4-max` | `6` | `66.67% / 66.67%` | `117 / 97` (`17.09%`) | `441,387 / 422,128` (`4.36%`) | `92.93% / 92.71%` | `222,144.5 / 196,028.1` | **`0`** | `[-10.0, 1.333]` / `[-31,260.167, 18,111.833]` / `[-15,381.252, 2,988.219]` |
| `glm-5.4` | `8` | `62.5% / 62.5%` | `173 / 146` (`15.61%`) | `559,286 / 472,344` (`15.55%`) | `93.38% / 93.86%` | `350,460.5 / 287,604.0` | **`0`** | `[-7.25, 0.25]` / `[-29,080.375, 5,523.125]` / `[-16,306.723, -95.546]` |

**Honest finding:** Across all `14` paired entries (`243` `Apto-Memory-Live` API calls, `0` schema rejections), `macro_invocations == 0`. Even after adding Occam's Razor selection, exploratory-probe stripping, `<= 4`-step caps, and completed-turn compaction (`glm-5.4` produced `5` clean `len 2..3` skills), call and token reduction CIs both span `0`. On low-repetition 2-step ad-hoc tool benchmarks where providers already cache `92.71%–93.86%` of prompt prefixes and models emit parallel `tool_calls`, compiled linear macros do not beat native tool calling.

### 5.2 `AppWorld` Boundary

Initial integration testing against `AppWorld`'s large multi-app API surface (parked after dev-split preflight) highlighted a complementary boundary: open-ended tasks involving iterative search, pagination loops, and conditional branching across heterogeneous app docs cannot be captured cleanly by straight-line `MacroSkill` sequences without control-flow constructs.

---

## 6. Related Work

`apto-memory` sits at the intersection of procedural skill caching and neuro-symbolic agent memory:

- **Skill crystallization & zero-token replay** (*Progressive Crystallization*, *Zero Token Architecture*, *Muscle Memory*, *Memorable*, *Stagehand*, *Recuris*, *BASM*): Share the goal of amortizing LLM reasoning into fast deterministic execution. `apto-memory` differentiates itself by pairing (i) a pure-stdlib `1,020`-LOC kernel with zero runtime dependencies, (ii) a formal Kautz Type 2 precondition/postcondition and dynamic output-binding firewall, (iii) Bayesian `NOISE` vs. `LATENT_SPLIT` triage backed by Shannon entropy, and (iv) surgical disjoint branching melts with SHA-256-verified, vendor-portable JSONL storage.
- **Semantic / conversational memory** (*Mem0*, *Letta*, *Zep*): Optimize retrieval of facts, episodes, and preferences into LLM prompts. They complement `apto-memory`: semantic memory answers *what is true about the user/world*, whereas `apto-memory` compiles *how to execute recurring state transitions at zero tokens* without prompt injection risk.

---

## 7. Limitations & Future Work

1. **Control-flow skills:** Current `MacroSkill`s represent straight-line sequences with per-step guards. Adding verified bounded loops and conditional `if/else` blocks is required for dynamic benchmarks such as `AppWorld`.
2. **Trace minimization:** As `svc_06` demonstrated, harmless no-op steps recorded during cold-start compilation (e.g., Qwen's 3 `v1` `migrate_schema` no-ops) remain inside the compiled skill unless pruned by a redundant-step elimination pass.
3. **Sample size & evaluation breadth:** Live `WorkspaceCLIAdapter` experiments tested 3 vendor families over a 12-episode schedule; larger-scale enterprise MCP workloads are needed to measure long-horizon skill-library scaling.
4. **Native gateway runtime:** While Python stdlib suits research and Python MCP servers, an optional Rust/WASM execution engine for high-throughput non-Python MCP gateways is planned for `v2.0+`.

---

## Reproducibility

Verify every checksum and recompute every metric and 10,000-resample paired bootstrap CI in this report from sealed telemetry:

```bash
python scripts/verify_paper_numbers.py
```
