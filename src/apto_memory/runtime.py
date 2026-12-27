"""Closed-loop execution runtime uniting SkillStore, SkillCompiler, Proposer, and Adapter.

Pure Python stdlib only. Zero built-in digest randomization or domain assumptions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.apto_memory.compiler import MacroSkill, SkillCompiler, TraceStep, _lift_diff, _lift_state
from src.apto_memory.protocols import ProposerProtocol, StateAdapter
from src.apto_memory.schema import (
    ActionCall,
    ContradictionPacket,
    Fact,
    GoalSpec,
    SymbolicState,
    is_var,
    match_pattern,
    substitute_action,
    substitute_diff,
    substitute_facts,
)
from src.apto_memory.store import SkillStore


@dataclass(frozen=True, slots=True)
class EpisodeResult:
    """Structured telemetry summary of one runtime episode."""

    solved: bool
    steps: int
    proposer_calls: int
    skill_steps: int
    melts: int
    compiled_skill_ids: tuple[str, ...]
    noise_absorbed: int
    latent_splits: int
    final_state: SymbolicState


class AptoRuntime:
    """Fast-path skill execution + surgical contradiction melting + slow-path compilation."""

    def __init__(
        self,
        store: SkillStore,
        compiler: SkillCompiler,
        proposer: ProposerProtocol,
        adapter: StateAdapter,
        *,
        proposer_cost: float = 10.0,
        step_cost: float = 1.0,
        min_prob: float = 0.65,
    ) -> None:
        self.store = store
        self.compiler = compiler
        self.proposer = proposer
        self.adapter = adapter
        self.proposer_cost = float(proposer_cost)
        self.step_cost = float(step_cost)
        self.min_prob = float(min_prob)

    @staticmethod
    def _bind_diff_outputs(exp_s: Any, obs_d: Any, bindings: dict[str, str]) -> dict[str, str] | None:
        if all(a in bindings for f in (*exp_s.added, *exp_s.removed) for a in f.args if is_var(a)):
            return bindings if substitute_diff(exp_s, bindings) == obs_d else None
        if len(exp_s.added) != len(obs_d.added) or len(exp_s.removed) != len(obs_d.removed):
            return None
        for cb in (match_pattern(exp_s.added, SymbolicState(obs_d.added), initial_bindings=bindings) if exp_s.added else [dict(bindings)]):
            for rb in (match_pattern(exp_s.removed, SymbolicState(obs_d.removed), initial_bindings=cb) if exp_s.removed else [cb]):
                if substitute_diff(exp_s, rb) == obs_d:
                    return rb
        return None

    @staticmethod
    def _guards_ok_from_start(steps: tuple[Any, ...], state: SymbolicState, bindings: dict[str, str]) -> bool:
        present = set(state.facts)
        added: set[Fact] = set(steps[0].expected_diff_schema.added)
        removed: set[Fact] = set(steps[0].expected_diff_schema.removed)
        for st in steps[1:]:
            for f in st.pre_facts:
                if f not in added and all(not is_var(a) or a in bindings for a in f.args) and substitute_facts((f,), bindings)[0] not in present:
                    return False
            for g in st.neg_pre_facts:
                if g not in removed and all(not is_var(a) or a in bindings for a in g.args) and substitute_facts((g,), bindings)[0] in present:
                    return False
            added.update(st.expected_diff_schema.added)
            removed.update(st.expected_diff_schema.removed)
        return True

    def _find_matching_skill(
        self, state: SymbolicState, goal: GoalSpec, excluded: set[str]
    ) -> tuple[MacroSkill, dict[str, str]] | None:
        """Select highest-coverage, highest-utility gated MacroSkill matching goal and frame guards."""
        candidates: list[tuple[tuple[int, float, int, int, str], MacroSkill, dict[str, str]]] = []
        for sk in self.store.all_skills():
            if sk.skill_id in excluded or not sk.steps:
                continue
            if not sk.gate.should_invoke(self.min_prob, self.proposer_cost, self.step_cost):
                continue
            if sk.goal_schema.required_facts:
                g_binds = match_pattern(sk.goal_schema.required_facts, SymbolicState(goal.required_facts))
                if not g_binds:
                    continue
            else:
                g_binds = [{}]
            st0 = sk.steps[0]
            for gb in g_binds:
                s_binds = match_pattern(st0.pre_facts, state, initial_bindings=gb, neg_facts=st0.neg_pre_facts)
                valid_b = next((b for b in s_binds if self._guards_ok_from_start(sk.steps, state, b)), None)
                if valid_b is not None:
                    score = (len(sk.goal_schema.required_facts), sk.gate.posterior_mean(), len(st0.pre_facts), sk.level, sk.skill_id)
                    candidates.append((score, sk, valid_b))
                    break
        if not candidates:
            return None
        candidates.sort(key=lambda t: (-t[0][0], -t[0][1], -t[0][2], -t[0][3], t[0][4]))
        return candidates[0][1], candidates[0][2]

    def solve_episode(
        self, initial_raw_obs: Any, goal: GoalSpec, max_steps: int = 50
    ) -> EpisodeResult:
        """Run fast path (0 proposer calls) with closed-loop verification, melting, and slow-path compilation."""
        raw = initial_raw_obs
        state = self.adapter.observe(raw)
        steps = proposer_calls = skill_steps = melts = noise_absorbed = latent_splits = 0
        compiled_ids: list[str] = []
        trace: list[TraceStep] = []
        excluded_skills: set[str] = set()
        solved = self.adapter.is_goal_met(raw, goal)

        while not solved and steps < int(max_steps):
            match = self._find_matching_skill(state, goal, excluded_skills)
            if match is not None:
                sk, bindings = match
                ok_skill = True
                melted_here = False
                start_step_count = steps
                for idx, st in enumerate(sk.steps):
                    if steps >= int(max_steps):
                        ok_skill = False
                        break
                    # Check negative/positive guards before executing step idx > 0.
                    if idx > 0:
                        re_b = match_pattern(
                            st.pre_facts, state, initial_bindings=bindings, neg_facts=st.neg_pre_facts
                        )
                        if not re_b:
                            ok_skill = False
                            excluded_skills.add(sk.skill_id)
                            break
                        bindings = re_b[0]
                    act = substitute_action(st.action_schema, bindings)
                    nxt_raw = self.adapter.step(act)
                    nxt_state = self.adapter.observe(nxt_raw)
                    obs_diff = state.diff(nxt_state)
                    steps += 1; skill_steps += 1; trace.append((state, act, nxt_state))
                    ext_b = self._bind_diff_outputs(st.expected_diff_schema, obs_diff, bindings)
                    matched_diff = ext_b is not None
                    bindings = ext_b if ext_b is not None else bindings
                    exp_diff = obs_diff if matched_diff else substitute_diff(st.expected_diff_schema, bindings)
                    inv = {v: k for k, v in sorted(bindings.items())}
                    st.outcome_dist.observe(st.expected_diff_schema if matched_diff else _lift_diff(obs_diff, inv))
                    if matched_diff:
                        sk.steps = (
                            sk.steps[:idx]
                            + (st.with_passing_context(_lift_state(state, inv), self.compiler.max_passing_ctx),)
                            + sk.steps[idx + 1 :]
                        )
                        raw, state = nxt_raw, nxt_state
                        if self.adapter.is_goal_met(raw, goal):
                            solved = True
                            break
                        continue

                    conflict = st.outcome_dist.classify_conflict()
                    if conflict == "NOISE":
                        # Transient glitch: absorb and retry the same step without melting.
                        noise_absorbed += 1
                        raw, state = nxt_raw, nxt_state
                        if steps < int(max_steps) and not self.adapter.is_goal_met(raw, goal):
                            r_raw = self.adapter.step(act)
                            r_state = self.adapter.observe(r_raw)
                            r_diff = state.diff(r_state)
                            steps += 1
                            skill_steps += 1
                            trace.append((state, act, r_state))
                            st.outcome_dist.observe(st.expected_diff_schema if r_diff == exp_diff else _lift_diff(r_diff, inv))
                            raw, state = r_raw, r_state
                            if r_diff == exp_diff:
                                if self.adapter.is_goal_met(raw, goal):
                                    solved = True
                                    break
                                continue
                        if self.adapter.is_goal_met(raw, goal):
                            solved = True
                            break
                        ok_skill = False
                        excluded_skills.add(sk.skill_id)
                        break

                    # LATENT_SPLIT (or genuine structural mismatch): escalate once and surgically melt.
                    latent_splits += 1
                    pkt = ContradictionPacket(
                        skill_id=sk.skill_id,
                        step_idx=idx,
                        failing_state=state,
                        passing_contexts=st.passing_contexts,
                        expected_diff=exp_diff,
                        observed_diff=obs_diff,
                        entropy=st.outcome_dist.shannon_entropy(),
                        action=act,
                        goal_id=goal.goal_id,
                    )
                    patch = self.proposer.propose_patch(pkt)
                    proposer_calls += 1
                    updated, sibling = self.compiler.surgical_melt(
                        sk, idx, state, obs_diff, bindings, patch
                    )
                    if sibling is None:
                        updated.gate.record_outcome(False, max(1, steps - start_step_count), 0.0)
                    self.store.replace_after_melt(sk.skill_id, updated, sibling)
                    if sibling is not None:
                        compiled_ids.append(sibling.skill_id)
                        if idx > 0:
                            excluded_skills.add(sibling.skill_id)
                    melts += 1; melted_here = True; excluded_skills.add(sk.skill_id)
                    raw, state = nxt_raw, nxt_state
                    if self.adapter.is_goal_met(raw, goal):
                        solved = True
                    ok_skill = False
                    break

                if solved and ok_skill:
                    sk.gate.record_outcome(True, steps - start_step_count, float(len(sk.steps)))
                    self.store.put(sk)
                    break
                if not ok_skill and not solved and not melted_here:
                    sk.gate.record_outcome(False, max(1, steps - start_step_count), 0.0)
                    self.store.put(sk)
                    continue
                if not ok_skill and not solved and melted_here:
                    continue

            # Slow path: cold-start proposer action.
            allowed = self.adapter.allowed_ops(raw)
            act = self.proposer.propose_action(state, goal, allowed)
            proposer_calls += 1
            if act is None:
                break
            nxt_raw = self.adapter.step(act)
            nxt_state = self.adapter.observe(nxt_raw)
            steps += 1
            trace.append((state, act, nxt_state))
            raw, state = nxt_raw, nxt_state
            if self.adapter.is_goal_met(raw, goal):
                solved = True
                break

        if solved and trace and skill_steps == 0 and melts == 0:
            new_sk = self.compiler.lift_single_trace(
                trace, goal, origin_model=self.proposer.model_id
            )
            self.store.put(new_sk)
            compiled_ids.append(new_sk.skill_id)

        return EpisodeResult(
            solved=solved,
            steps=steps,
            proposer_calls=proposer_calls,
            skill_steps=skill_steps,
            melts=melts,
            compiled_skill_ids=tuple(compiled_ids),
            noise_absorbed=noise_absorbed,
            latent_splits=latent_splits,
            final_state=state,
        )
