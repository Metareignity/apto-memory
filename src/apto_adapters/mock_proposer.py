"""Deterministic symbolic sandbox adapter and MockProposer for offline tests.

Pure Python stdlib only. Zero external dependencies or built-in digest randomization.
"""

from __future__ import annotations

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


class SymbolicSandboxAdapter:
    """Configurable multi-fault symbolic environment with noise and Type-B rule shifts."""

    def __init__(
        self,
        entity: str,
        *,
        entity_kind: str = "type_a",
        rel_names: dict[str, str] | None = None,
        op_names: dict[str, str] | None = None,
        arg_name: str = "target",
        noise_prob: float = 0.0,
        rule_shift_type_b: bool = False,
        extra_facts: tuple[Fact, ...] = (),
        seed: int = 0,
    ) -> None:
        self.entity = entity
        self.entity_kind = entity_kind
        self.rels = rel_names or {
            "fault": "fault",
            "ready": "ready",
            "done": "done",
            "kind": "kind",
            "primed": "primed",
        }
        self.ops = op_names or {
            "repair": "repair",
            "prime": "prime",
            "verify": "verify",
        }
        self.arg_name = arg_name
        self.noise_prob = float(noise_prob)
        self.rule_shift_type_b = bool(rule_shift_type_b)
        self.rng = random.Random(int(seed))
        self.facts: set[Fact] = {
            Fact(self.rels["fault"], (entity,)),
            Fact(self.rels["kind"], (entity, entity_kind)),
            *extra_facts,
        }

    def observe(self, raw_obs: Any) -> SymbolicState:
        if isinstance(raw_obs, SymbolicState):
            return raw_obs
        if isinstance(raw_obs, (tuple, list)):
            return SymbolicState(tuple(raw_obs))
        return SymbolicState(tuple(self.facts))

    def allowed_ops(self, raw_obs: Any) -> tuple[str, ...]:
        del raw_obs
        return tuple(sorted(self.ops.values()))

    def is_goal_met(self, raw_obs: Any, goal: GoalSpec) -> bool:
        return goal.is_satisfied(self.observe(raw_obs))

    def current_obs(self) -> SymbolicState:
        return SymbolicState(tuple(self.facts))

    def step(self, action: ActionCall) -> SymbolicState:
        if self.noise_prob > 0.0 and self.rng.random() < self.noise_prob:
            return self.current_obs()
        target = action.arg_map().get(self.arg_name, "")
        if target != self.entity:
            return self.current_obs()
        f_fault = Fact(self.rels["fault"], (target,))
        f_ready = Fact(self.rels["ready"], (target,))
        f_primed = Fact(self.rels["primed"], (target,))
        f_done = Fact(self.rels["done"], (target,))
        needs_prime = self.rule_shift_type_b and self.entity_kind == "type_b"
        if action.op == self.ops["prime"]:
            if f_fault in self.facts:
                self.facts.add(f_primed)
        elif action.op == self.ops["repair"]:
            if f_fault in self.facts and (not needs_prime or f_primed in self.facts):
                self.facts.discard(f_fault)
                self.facts.add(f_ready)
        elif action.op == self.ops["verify"]:
            if f_ready in self.facts:
                self.facts.discard(f_ready)
                self.facts.add(f_done)
        return self.current_obs()


class MockProposer:
    """Zero-cost deterministic oracle implementing ProposerProtocol for offline verification."""

    def __init__(
        self,
        *,
        model_id: str = "mock-oracle-v1",
        rel_names: dict[str, str] | None = None,
        op_names: dict[str, str] | None = None,
        arg_name: str = "target",
    ) -> None:
        self.model_id = model_id
        self.rels = rel_names or {
            "fault": "fault",
            "ready": "ready",
            "done": "done",
            "kind": "kind",
            "primed": "primed",
        }
        self.ops = op_names or {
            "repair": "repair",
            "prime": "prime",
            "verify": "verify",
        }
        self.arg_name = arg_name
        self.action_calls = 0
        self.patch_calls = 0
        self.goal_calls = 0

    def propose_action(
        self, state: SymbolicState, goal: GoalSpec, allowed_ops: tuple[str, ...]
    ) -> ActionCall | None:
        self.action_calls += 1
        del allowed_ops
        if not goal.required_facts:
            return None
        tgt = goal.required_facts[0].args[0]
        if state.contains(Fact(self.rels["fault"], (tgt,))):
            return ActionCall(self.ops["repair"], ((self.arg_name, tgt),))
        if state.contains(Fact(self.rels["ready"], (tgt,))):
            return ActionCall(self.ops["verify"], ((self.arg_name, tgt),))
        return None

    def propose_patch(self, packet: ContradictionPacket) -> PatchProposal | None:
        self.patch_calls += 1
        tgt = packet.action.arg_map().get(self.arg_name, "")
        kind_rel = self.rels["kind"]
        kind_facts = [f for f in packet.failing_state.facts if f.rel == kind_rel and f.args[:1] == (tgt,)]
        guard = (kind_facts[0],) if kind_facts else ()
        return PatchProposal(
            kind="branch",
            add_pre_facts=guard,
            add_neg_pre_facts=guard,
            replacement_step_action=ActionCall(self.ops["prime"], ((self.arg_name, tgt),)),
            replacement_expected_diff=EffectDiff(added=(Fact(self.rels["primed"], (tgt,)),)),
            note="prime_before_repair",
        )

    def propose_goals(self, raw_obs: Any) -> tuple[GoalSpec, ...]:
        self.goal_calls += 1
        if isinstance(raw_obs, SymbolicState):
            for f in raw_obs.facts:
                if f.rel == self.rels["fault"] and f.args:
                    return (GoalSpec(required_facts=(Fact(self.rels["done"], (f.args[0],)),), goal_id=f"g_{f.args[0]}"),)
        return ()

    def score_state(self, raw_obs: Any, goal: GoalSpec) -> float | None:
        if not isinstance(raw_obs, SymbolicState) or not goal.required_facts:
            return None
        hits = sum(1 for f in goal.required_facts if raw_obs.contains(f))
        return hits / float(len(goal.required_facts))
