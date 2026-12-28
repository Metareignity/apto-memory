"""Continual-learning & drift stress benchmark for Fork 1 Milestone 1 (pure stdlib).

Defines two strictly disjoint task distributions:
  - DEV_BENCH:    families (F1, F2, F3), entity prefix 'dv', tier=v1/v2 drift at ep 30.
  - LOCKED_BENCH: families (G1, G2, G3), entity prefix 'lk', profile=base/alt drift at ep 30.
Zero built-in hash() calls; deterministic seeded noise; full symbol-permutation support.
"""

from __future__ import annotations

from dataclasses import dataclass
import random
from typing import Any

from src.apto_memory.schema import (
    ActionCall,
    ContradictionPacket,
    EffectDiff,
    Fact,
    GoalSpec,
    PatchProposal,
    SymbolicState,
)


@dataclass(frozen=True, slots=True)
class BenchSpec:
    """Disjoint workflow-topology & symbol specification."""

    name: str
    entity_prefix: str
    arg_name: str
    attr_rel: str
    attr_base: str
    attr_drift: str
    trap_rel: str
    trap_val: str
    noise_prob: float
    drift_start_ep: int
    families: dict[str, tuple[tuple[str, ...], tuple[str, ...], str | None, str | None]]
    # family -> (ops_seq, state_rels_seq [len = len(ops)+1], drift_prereq_op, drift_primed_rel)
    trap_alt_op: str
    trap_family: str


def make_dev_spec(rename_map: dict[str, str] | None = None) -> BenchSpec:
    """Construct DEV_BENCH (optionally scrambled by a bijective rename_map)."""
    rm = rename_map or {}
    r = lambda s: rm.get(s, s)
    return BenchSpec(
        name="DEV_BENCH",
        entity_prefix=r("dv"),
        arg_name=r("target"),
        attr_rel=r("tier"),
        attr_base=r("v1"),
        attr_drift=r("v2"),
        trap_rel=r("trap_flag"),
        trap_val=r("hot"),
        noise_prob=0.08,
        drift_start_ep=30,
        families={
            "F1": ((r("a_prep"), r("a_commit")), (r("s_a0"), r("s_a1"), r("s_a_done")), None, None),
            "F2": ((r("b_stage"), r("b_apply"), r("b_check")), (r("s_b0"), r("s_b1"), r("s_b2"), r("s_b_done")), r("b_prime"), r("s_b_primed")),
            "F3": ((r("c_fetch"), r("c_build"), r("c_pack"), r("c_ship")), (r("s_c0"), r("s_c1"), r("s_c2"), r("s_c3"), r("s_c_done")), None, None),
        },
        trap_alt_op=r("a_alt_commit"),
        trap_family="F1",
    )


def make_locked_spec() -> BenchSpec:
    """Construct strictly disjoint LOCKED_BENCH (never executed in Milestone 1)."""
    return BenchSpec(
        name="LOCKED_BENCH",
        entity_prefix="lk",
        arg_name="item",
        attr_rel="profile",
        attr_base="std",
        attr_drift="alt",
        trap_rel="degraded",
        trap_val="yes",
        noise_prob=0.10,
        drift_start_ep=30,
        families={
            "G1": (("m_init", "m_seal"), ("q_m0", "q_m1", "q_m_done"), None, None),
            "G2": (("n_open", "n_mod", "n_fin"), ("q_n0", "q_n1", "q_n2", "q_n_done"), "n_guard", "q_n_guarded"),
            "G3": (("p_read", "p_norm", "p_fuse", "p_emit"), ("q_p0", "q_p1", "q_p2", "q_p3", "q_p_done"), None, None),
        },
        trap_alt_op="m_bypass",
        trap_family="G1",
    )


@dataclass(frozen=True, slots=True)
class EpisodeTask:
    """One episode specification inside the 60-episode continual stream."""

    ep_idx: int
    phase: str  # "A" | "B" | "C" | "D"
    kind: str   # "single" | "compound" | "trap"
    family_ids: tuple[str, ...]
    entities: tuple[str, ...]
    attr_vals: tuple[str, ...]
    noise_prob: float
    drift_active: bool
    is_trap: bool = False


def build_stream(spec: BenchSpec, seed: int, n_episodes: int = 60) -> list[EpisodeTask]:
    """Generate the deterministic 60-episode 4-phase continual stream."""
    del seed
    f_keys = sorted(spec.families)  # ["F1","F2","F3"] or ["G1","G2","G3"]
    f1, f2, f3 = f_keys[0], f_keys[1], f_keys[2]
    tasks: list[EpisodeTask] = []
    for ep in range(n_episodes):
        if ep < 15:
            fam = f_keys[ep % 3]
            tasks.append(EpisodeTask(ep, "A", "single", (fam,), (f"{spec.entity_prefix}_{fam}_{ep}",), (spec.attr_base,), 0.0, False))
        elif ep < 30:
            fam = f_keys[ep % 3]
            tasks.append(EpisodeTask(ep, "B", "single", (fam,), (f"{spec.entity_prefix}_{fam}_{ep}",), (spec.attr_base,), spec.noise_prob, False))
        elif ep < 45:
            # Phase C: 8 drifted F2 (v2), 3 unchanged F2 (v1), 2 F1 (v1), 2 F3 (v1).
            slot = ep - 30
            if slot in (2, 7, 12):
                fam, av = f2, spec.attr_base
            elif slot in (4, 9):
                fam, av = f1, spec.attr_base
            elif slot in (6, 13):
                fam, av = f3, spec.attr_base
            else:
                fam, av = f2, spec.attr_drift
            tasks.append(EpisodeTask(ep, "C", "single", (fam,), (f"{spec.entity_prefix}_{fam}_{ep}",), (av,), 0.0, True))
        else:
            slot = ep - 45
            if slot < 8:
                e1 = f"{spec.entity_prefix}_{f1}_{ep}a"
                e2 = f"{spec.entity_prefix}_{f3}_{ep}b"
                tasks.append(EpisodeTask(ep, "D", "compound", (f1, f3), (e1, e2), (spec.attr_base, spec.attr_base), 0.0, True))
            else:
                e_t = f"{spec.entity_prefix}_{spec.trap_family}_{ep}t"
                tasks.append(EpisodeTask(ep, "D", "trap", (spec.trap_family,), (e_t,), (spec.attr_base,), 0.0, True, is_trap=True))
    return tasks


class ContinualBenchAdapter:
    """Pure-stdlib StateAdapter implementing chained dependencies, 8% flaky noise, drift, and trap."""

    def __init__(self, spec: BenchSpec, task: EpisodeTask, seed: int) -> None:
        self.spec = spec
        self.task = task
        self.rng = random.Random(int(seed) * 1009 + task.ep_idx * 37)
        self._flaky_used: set[tuple[str, str]] = set()
        self.facts: set[Fact] = set()
        req: list[Fact] = []
        for idx, (fam, ent, av) in enumerate(zip(task.family_ids, task.entities, task.attr_vals)):
            _, rels, _, _ = spec.families[fam]
            self.facts.add(Fact(rels[0], (ent,)))
            self.facts.add(Fact(spec.attr_rel, (ent, av)))
            req.append(Fact(rels[-1], (ent,)))
            self.facts.add(Fact(f"ctx_{idx}", (ent,)))
        self.goal = GoalSpec(tuple(req), goal_id=f"g_{spec.name}_{task.ep_idx}")

    def observe(self, raw_obs: Any) -> SymbolicState:
        return raw_obs if isinstance(raw_obs, SymbolicState) else SymbolicState(tuple(self.facts))

    def current_obs(self) -> SymbolicState:
        return SymbolicState(tuple(self.facts))

    def allowed_ops(self, raw_obs: Any) -> tuple[str, ...]:
        del raw_obs
        ops: set[str] = {self.spec.trap_alt_op}
        for _, (o_seq, _, d_op, _) in self.spec.families.items():
            ops.update(o_seq)
            if d_op:
                ops.add(d_op)
        return tuple(sorted(ops))

    def is_goal_met(self, raw_obs: Any, goal: GoalSpec) -> bool:
        return goal.is_satisfied(self.observe(raw_obs))

    def step(self, action: ActionCall) -> SymbolicState:
        tgt = action.arg_map().get(self.spec.arg_name, "")
        if tgt not in self.task.entities:
            return self.current_obs()
        # Transient flaky glitch (fails once, succeeds on retry) in Phase B.
        if self.task.noise_prob > 0.0:
            tk = (tgt, action.op)
            if tk not in self._flaky_used and self.rng.random() < self.task.noise_prob:
                self._flaky_used.add(tk)
                return self.current_obs()

        pos = self.task.entities.index(tgt)
        fam = self.task.family_ids[pos]
        av = self.task.attr_vals[pos]
        ops_seq, rels, drift_op, primed_rel = self.spec.families[fam]

        if self.task.is_trap and fam == self.spec.trap_family:
            if action.op == ops_seq[0] and Fact(rels[0], (tgt,)) in self.facts:
                self.facts.discard(Fact(rels[0], (tgt,)))
                self.facts.add(Fact(rels[1], (tgt,)))
            elif action.op == self.spec.trap_alt_op and Fact(rels[1], (tgt,)) in self.facts:
                self.facts.discard(Fact(rels[1], (tgt,)))
                self.facts.add(Fact(rels[-1], (tgt,)))
            return self.current_obs()

        if drift_op and action.op == drift_op and primed_rel and Fact(rels[1], (tgt,)) in self.facts:
            self.facts.add(Fact(primed_rel, (tgt,)))
            return self.current_obs()

        for i, op_name in enumerate(ops_seq):
            if action.op != op_name:
                continue
            cur_f = Fact(rels[i], (tgt,))
            if cur_f not in self.facts:
                return self.current_obs()
            # Phase C drift on drifted family + attr_drift requires prerequisite step before stage 1.
            if self.task.drift_active and drift_op and primed_rel and i == 1 and av == self.spec.attr_drift:
                if Fact(primed_rel, (tgt,)) not in self.facts:
                    return self.current_obs()
            self.facts.discard(cur_f)
            self.facts.add(Fact(rels[i + 1], (tgt,)))
            return self.current_obs()
        return self.current_obs()


class BenchOracleProposer:
    """Domain-generalized mock teacher matching BenchSpec (zero external APIs)."""

    def __init__(self, spec: BenchSpec, *, model_id: str = "bench-oracle-v1") -> None:
        self.spec = spec
        self.model_id = model_id
        self.patch_calls = 0

    def _next_op(self, state: SymbolicState, fam: str, ent: str, *, is_trap: bool) -> ActionCall | None:
        ops_seq, rels, drift_op, primed_rel = self.spec.families[fam]
        av_facts = [f.args[1] for f in state.facts if f.rel == self.spec.attr_rel and f.args[:1] == (ent,) and len(f.args) == 2]
        av = av_facts[0] if av_facts else self.spec.attr_base
        for i in range(len(ops_seq)):
            if state.contains(Fact(rels[i], (ent,))):
                if is_trap and fam == self.spec.trap_family and i == 1:
                    return ActionCall(self.spec.trap_alt_op, ((self.spec.arg_name, ent),))
                if drift_op and primed_rel and i == 1 and av == self.spec.attr_drift and not state.contains(Fact(primed_rel, (ent,))):
                    return ActionCall(drift_op, ((self.spec.arg_name, ent),))
                return ActionCall(ops_seq[i], ((self.spec.arg_name, ent),))
        return None

    def propose_action_for_task(self, state: SymbolicState, goal: GoalSpec, task: EpisodeTask) -> ActionCall | None:
        for req_f in goal.required_facts:
            if state.contains(req_f):
                continue
            ent = req_f.args[0]
            if ent in task.entities:
                fam = task.family_ids[task.entities.index(ent)]
                act = self._next_op(state, fam, ent, is_trap=task.is_trap)
                if act is not None:
                    return act
        return None

    def propose_action(self, state: SymbolicState, goal: GoalSpec, allowed_ops: tuple[str, ...]) -> ActionCall | None:
        del allowed_ops
        for req_f in goal.required_facts:
            if state.contains(req_f) or not req_f.args:
                continue
            ent = req_f.args[0]
            for fam, (ops_seq, rels, drift_op, primed_rel) in sorted(self.spec.families.items()):
                if req_f.rel == rels[-1]:
                    is_t = bool(getattr(self, "_cur_is_trap", False))
                    act = self._next_op(state, fam, ent, is_trap=is_t)
                    if act is not None:
                        return act
        return None

    def propose_patch(self, packet: ContradictionPacket) -> PatchProposal | None:
        self.patch_calls += 1
        tgt = packet.action.arg_map().get(self.spec.arg_name, "")
        for fam, (ops_seq, _, drift_op, primed_rel) in sorted(self.spec.families.items()):
            del fam
            if drift_op and primed_rel and packet.action.op == ops_seq[1]:
                gf = Fact(self.spec.attr_rel, (tgt, self.spec.attr_drift))
                if packet.failing_state.contains(gf):
                    return PatchProposal(
                        kind="branch",
                        add_pre_facts=(gf,),
                        add_neg_pre_facts=(gf,),
                        replacement_step_action=ActionCall(drift_op, ((self.spec.arg_name, tgt),)),
                        replacement_expected_diff=EffectDiff(added=(Fact(primed_rel, (tgt,)),)),
                        note="drift_prereq_branch",
                    )
        # Unobservable trap failure: return None so BetaUtilityGate learns to disable it.
        return None

    def propose_goals(self, raw_obs: Any) -> tuple[GoalSpec, ...]:
        del raw_obs
        return ()

    def score_state(self, raw_obs: Any, goal: GoalSpec) -> float | None:
        del raw_obs, goal
        return None


class TextRAGMemory:
    """Fair realistic LLM + Text-RAG baseline: retrieves top-k episodes by Jaccard token overlap."""

    def __init__(self, top_k: int = 3) -> None:
        self.top_k = int(top_k)
        self.records: list[tuple[frozenset[str], str, bool]] = []  # (tokens, text, is_drift)

    @staticmethod
    def _tokens(state: SymbolicState, goal: GoalSpec) -> frozenset[str]:
        toks = {f.rel for f in state.facts} | {f.rel for f in goal.required_facts}
        for f in state.facts:
            if len(f.args) == 2:
                toks.add(f"{f.rel}={f.args[1]}")
        return frozenset(toks)

    def retrieve(self, state: SymbolicState, goal: GoalSpec) -> list[tuple[frozenset[str], str, bool]]:
        q = self._tokens(state, goal)
        if not q or not self.records:
            return []
        scored: list[tuple[float, int, tuple[frozenset[str], str, bool]]] = []
        for idx, rec in enumerate(self.records):
            tks = rec[0]
            j = len(q & tks) / float(max(1, len(q | tks)))
            scored.append((-j, -idx, rec))
        scored.sort()
        return [r for _, _, r in scored[: self.top_k]]

    def store_episode(self, state0: SymbolicState, goal: GoalSpec, ops_used: list[str], *, is_drift: bool) -> None:
        tks = self._tokens(state0, goal)
        self.records.append((tks, " -> ".join(ops_used), is_drift))
