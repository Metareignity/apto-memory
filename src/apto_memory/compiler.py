"""Trace-lifting, anti-unification, hierarchical composition, and surgical melting.

Pure Python stdlib only. Zero built-in digest randomization or domain assumptions.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import hashlib, json
from typing import Any
from src.apto_memory.belief import BetaUtilityGate, OutcomeDist
from src.apto_memory.schema import ActionCall, EffectDiff, Fact, GoalSpec, PatchProposal, SymbolicState, is_var

TraceStep = tuple[SymbolicState, ActionCall, SymbolicState]


def _sid(prefix: str, payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return f"{prefix}_{hashlib.blake2b(raw, digest_size=8).hexdigest()}"


def _lift_fact(f: Fact, vm: dict[str, str]) -> Fact:
    return Fact(f.rel, tuple(vm.get(a, a) for a in f.args))


def _lift_action(a: ActionCall, vm: dict[str, str]) -> ActionCall:
    return ActionCall(a.op, tuple((k, vm.get(v, v)) for k, v in a.args))


def _lift_diff(d: EffectDiff, vm: dict[str, str]) -> EffectDiff:
    return EffectDiff(tuple(_lift_fact(f, vm) for f in d.added), tuple(_lift_fact(f, vm) for f in d.removed))


def _lift_state(s: SymbolicState, vm: dict[str, str]) -> SymbolicState:
    return SymbolicState(tuple(_lift_fact(f, vm) for f in s.facts))


def _select_pre(
    state: SymbolicState, act: ActionCall, diff: EffectDiff, later_rem: set[Fact], goal: GoalSpec,
    prior_added_vals: set[str] | None = None,
) -> tuple[Fact, ...]:
    del goal
    act_vals = {v for _, v in act.args}
    chosen = [f for f in state.facts if f in diff.removed or f in later_rem]
    if prior_added_vals:
        dyn = act_vals & prior_added_vals
        if dyn:
            chosen.extend(f for f in state.facts if any(a in dyn for a in f.args))
    if not chosen:
        chosen = [f for f in state.facts if act_vals and any(a in act_vals for a in f.args)] or list(state.facts[:6])
    return tuple(sorted(set(chosen), key=lambda f: f.sort_key()))


@dataclass(slots=True)
class SkillStep:
    """Single parameterized step with positive/negative guards and passing-context memory."""
    pre_facts: tuple[Fact, ...]
    neg_pre_facts: tuple[Fact, ...]
    action_schema: ActionCall
    expected_diff_schema: EffectDiff
    outcome_dist: OutcomeDist = field(default_factory=OutcomeDist)
    passing_contexts: tuple[SymbolicState, ...] = ()

    def with_passing_context(self, state: SymbolicState, max_ctx: int = 5) -> "SkillStep":
        cur = list(self.passing_contexts)
        if state.digest() not in {s.digest() for s in cur}:
            cur = (cur + [state])[-max_ctx:]
        return SkillStep(self.pre_facts, self.neg_pre_facts, self.action_schema, self.expected_diff_schema, self.outcome_dist, tuple(cur))

    def to_dict(self) -> dict[str, Any]:
        return {
            "pre_facts": [f.to_dict() for f in self.pre_facts],
            "neg_pre_facts": [f.to_dict() for f in self.neg_pre_facts],
            "action_schema": self.action_schema.to_dict(),
            "expected_diff_schema": self.expected_diff_schema.to_dict(),
            "outcome_dist": self.outcome_dist.to_dict(),
            "passing_contexts": [s.to_dict() for s in self.passing_contexts],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SkillStep":
        return cls(
            tuple(Fact.from_dict(x) for x in data.get("pre_facts", ())),
            tuple(Fact.from_dict(x) for x in data.get("neg_pre_facts", ())),
            ActionCall.from_dict(data["action_schema"]),
            EffectDiff.from_dict(data["expected_diff_schema"]),
            OutcomeDist.from_dict(data.get("outcome_dist", {})),
            tuple(SymbolicState.from_dict(x) for x in data.get("passing_contexts", ())),
        )


@dataclass(slots=True)
class MacroSkill:
    """Reusable parameterized multi-step skill with Beta utility gating."""
    skill_id: str
    level: int
    goal_schema: GoalSpec
    steps: tuple[SkillStep, ...]
    gate: BetaUtilityGate = field(default_factory=BetaUtilityGate)
    origin_model: str = "unknown"
    melted_count: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "skill_id": self.skill_id, "level": self.level, "goal_schema": self.goal_schema.to_dict(),
            "steps": [st.to_dict() for st in self.steps], "gate": self.gate.to_dict(),
            "origin_model": self.origin_model, "melted_count": self.melted_count,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MacroSkill":
        return cls(
            str(data["skill_id"]), int(data.get("level", 1)), GoalSpec.from_dict(data.get("goal_schema", {})),
            tuple(SkillStep.from_dict(x) for x in data.get("steps", ())), BetaUtilityGate.from_dict(data.get("gate", {})),
            str(data.get("origin_model", "unknown")), int(data.get("melted_count", 0)),
        )

    def digest(self) -> str:
        raw = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.blake2b(raw, digest_size=16).hexdigest()


class SkillCompiler:
    """Deterministic compiler: 1-shot lifting, anti-unification, composition, and surgical melting."""

    def __init__(self, max_passing_ctx: int = 5, decay: float = 0.98) -> None:
        self.max_passing_ctx, self.decay = int(max_passing_ctx), float(decay)

    def lift_single_trace(self, trace: list[TraceStep], goal: GoalSpec, origin_model: str = "unknown") -> MacroSkill:
        """Lift concrete entity arguments shared across action, state, and effects into $v0, $v1, ..."""
        if not trace:
            raise ValueError("Cannot compile an empty trace")
        diffs = [s0.diff(s1) for s0, _, s1 in trace]
        later_rem: list[set[Fact]] = [set() for _ in trace]
        acc_rem: set[Fact] = set()
        for i in range(len(trace) - 1, -1, -1):
            later_rem[i] = set(acc_rem); acc_rem.update(diffs[i].removed)
        init_vals = {a for f in trace[0][0].facts for a in f.args}
        pre_lists: list[tuple[Fact, ...]] = []
        prior_added_vals: set[str] = set()
        for i, (s0, act, _) in enumerate(trace):
            pre_lists.append(_select_pre(s0, act, diffs[i], later_rem[i], goal, prior_added_vals))
            prior_added_vals.update(a for f in diffs[i].added for a in f.args if a not in init_vals)
        state_vals = {a for pl, df in zip(pre_lists, diffs) for f in (*pl, *df.added, *df.removed) for a in f.args}
        state_vals.update(a for f in (*goal.required_facts, *goal.forbidden_facts) for a in f.args)
        vmap: dict[str, str] = {}
        for _, act, _ in trace:
            for _, val in act.args:
                if val in state_vals and not is_var(val) and val not in vmap:
                    vmap[val] = f"$v{len(vmap)}"
        steps: list[SkillStep] = []
        for (s0, act, _), pl, df in zip(trace, pre_lists, diffs):
            dist = OutcomeDist(decay=self.decay); l_diff = _lift_diff(df, vmap); dist.observe(l_diff)
            steps.append(SkillStep(tuple(_lift_fact(f, vmap) for f in pl), (), _lift_action(act, vmap), l_diff, dist, (_lift_state(s0, vmap),)))
        l_goal = GoalSpec(tuple(_lift_fact(f, vmap) for f in goal.required_facts), tuple(_lift_fact(f, vmap) for f in goal.forbidden_facts), goal.goal_id)
        gate = BetaUtilityGate(2.0, 1.0, float(len(steps)), float(len(steps)))
        return MacroSkill(_sid("sk", {"g": l_goal.to_dict(), "s": [s.action_schema.to_dict() for s in steps]}), 1, l_goal, tuple(steps), gate, origin_model)

    @staticmethod
    def _au_sym(sa: str, sb: str, pmap: dict[tuple[str, str], str]) -> str:
        if sa == sb:
            return sa
        pair = (sa, sb)
        if pair not in pmap:
            pmap[pair] = f"$v{len(pmap)}"
        return pmap[pair]

    def _au_facts(self, fa: tuple[Fact, ...], fb: tuple[Fact, ...], pmap: dict[tuple[str, str], str]) -> tuple[Fact, ...] | None:
        if len(fa) != len(fb):
            return None
        sa, sb = sorted(fa, key=lambda f: f.sort_key()), sorted(fb, key=lambda f: f.sort_key())
        out: list[Fact] = []
        for x, y in zip(sa, sb):
            if x.rel != y.rel or len(x.args) != len(y.args):
                return None
            out.append(Fact(x.rel, tuple(self._au_sym(ax, ay, pmap) for ax, ay in zip(x.args, y.args))))
        return tuple(sorted(set(out), key=lambda f: f.sort_key()))

    def generalize_pair(self, skill_a: MacroSkill, skill_b: MacroSkill) -> MacroSkill | None:
        """Plotkin anti-unification across two structurally aligned MacroSkills."""
        if len(skill_a.steps) != len(skill_b.steps):
            return None
        pmap: dict[tuple[str, str], str] = {}
        new_steps: list[SkillStep] = []
        for sa, sb in zip(skill_a.steps, skill_b.steps):
            if sa.action_schema.op != sb.action_schema.op or [k for k, _ in sa.action_schema.args] != [k for k, _ in sb.action_schema.args]:
                return None
            pre = self._au_facts(sa.pre_facts, sb.pre_facts, pmap)
            neg = self._au_facts(sa.neg_pre_facts, sb.neg_pre_facts, pmap)
            add = self._au_facts(sa.expected_diff_schema.added, sb.expected_diff_schema.added, pmap)
            rem = self._au_facts(sa.expected_diff_schema.removed, sb.expected_diff_schema.removed, pmap)
            if pre is None or neg is None or add is None or rem is None:
                return None
            act_args = tuple((k, self._au_sym(va, vb, pmap)) for (k, va), (_, vb) in zip(sa.action_schema.args, sb.action_schema.args))
            l_diff = EffectDiff(add, rem)
            dist = OutcomeDist(decay=self.decay); dist.observe(l_diff)
            ctx = (sa.passing_contexts + sb.passing_contexts)[-self.max_passing_ctx :]
            new_steps.append(SkillStep(pre, neg, ActionCall(sa.action_schema.op, act_args), l_diff, dist, ctx))
        g_req = self._au_facts(skill_a.goal_schema.required_facts, skill_b.goal_schema.required_facts, pmap)
        g_forb = self._au_facts(skill_a.goal_schema.forbidden_facts, skill_b.goal_schema.forbidden_facts, pmap)
        if g_req is None or g_forb is None:
            return None
        l_goal = GoalSpec(g_req, g_forb, skill_a.goal_schema.goal_id or skill_b.goal_schema.goal_id)
        gate = BetaUtilityGate(2.0, 1.0, float(len(new_steps)), float(len(new_steps)))
        return MacroSkill(_sid("skg", {"g": l_goal.to_dict(), "s": [s.action_schema.to_dict() for s in new_steps]}), max(skill_a.level, skill_b.level), l_goal, tuple(new_steps), gate, f"{skill_a.origin_model}+{skill_b.origin_model}")

    def compose_hierarchy(self, low_level_skills: list[MacroSkill], goal: GoalSpec, origin_model: str = "compiled") -> MacroSkill:
        """Compose a verified sequence of Level-k MacroSkills into a Level-(k+1) MacroSkill."""
        if not low_level_skills:
            raise ValueError("Cannot compose empty skill sequence")
        all_steps = tuple(
            SkillStep(st.pre_facts, st.neg_pre_facts, st.action_schema, st.expected_diff_schema, OutcomeDist.from_dict(st.outcome_dist.to_dict()), st.passing_contexts)
            for sk in low_level_skills for st in sk.steps
        )
        lv = max(sk.level for sk in low_level_skills) + 1
        gate = BetaUtilityGate(2.0, 1.0, float(len(all_steps)), float(len(all_steps)))
        return MacroSkill(_sid("skh", {"lv": lv, "ids": [sk.skill_id for sk in low_level_skills], "g": goal.to_dict()}), lv, goal, all_steps, gate, origin_model)

    def _infer_guard(self, failing: SymbolicState, passing: tuple[SymbolicState, ...], pre_facts: tuple[Fact, ...], bindings: dict[str, str]) -> tuple[Fact, ...]:
        inv = {val: var for var, val in sorted(bindings.items())}
        l_fail = _lift_state(failing, inv)
        pre_set = set(pre_facts)
        pass_u = {f for ps in passing for f in ps.facts}
        diff_f = [f for f in l_fail.facts if f not in pass_u and f not in pre_set]
        tied = [f for f in diff_f if any(is_var(a) for a in f.args)]
        chosen = tied[:2] if tied else diff_f[:2]
        return tuple(sorted(set(chosen), key=lambda f: f.sort_key()))

    def surgical_melt(
        self, skill: MacroSkill, step_idx: int, failing_state: SymbolicState,
        observed_diff: EffectDiff, bindings: dict[str, str], patch: PatchProposal | None = None,
    ) -> tuple[MacroSkill, MacroSkill | None]:
        """Guard or branch ONLY step_idx while preserving all other steps and working sibling."""
        st = skill.steps[step_idx]
        inv = {val: var for var, val in sorted(bindings.items())}
        pre_set = set(st.pre_facts)
        if patch is not None and (patch.add_pre_facts or patch.add_neg_pre_facts):
            add_pre = tuple(f for f in (_lift_fact(x, inv) for x in patch.add_pre_facts) if f not in pre_set)
            add_neg = tuple(f for f in (_lift_fact(x, inv) for x in (patch.add_neg_pre_facts or patch.add_pre_facts)) if f not in pre_set)
        else:
            guard = self._infer_guard(failing_state, st.passing_contexts, st.pre_facts, bindings)
            add_pre = add_neg = guard
        orig_step = SkillStep(st.pre_facts, tuple(sorted(set(st.neg_pre_facts) | set(add_neg), key=lambda f: f.sort_key())), st.action_schema, st.expected_diff_schema, st.outcome_dist, st.passing_contexts)
        patched_orig = MacroSkill(skill.skill_id, skill.level, skill.goal_schema, skill.steps[:step_idx] + (orig_step,) + skill.steps[step_idx + 1 :], skill.gate, skill.origin_model, skill.melted_count + 1)
        if not ((patch is not None and (patch.replacement_step_action is not None or patch.kind in ("branch", "replace_step"))) or add_pre):
            return patched_orig, None
        rep_act = _lift_action(patch.replacement_step_action, inv) if (patch and patch.replacement_step_action) else st.action_schema
        rep_diff = _lift_diff(patch.replacement_expected_diff, inv) if (patch and patch.replacement_expected_diff) else _lift_diff(observed_diff, inv)
        sib_dist = OutcomeDist(decay=self.decay); sib_dist.observe(rep_diff)
        sib_step = SkillStep(tuple(sorted(set(st.pre_facts) | set(add_pre), key=lambda f: f.sort_key())), st.neg_pre_facts, rep_act, rep_diff, sib_dist, (_lift_state(failing_state, inv),))
        prefix = tuple(
            SkillStep(x.pre_facts, x.neg_pre_facts, x.action_schema, x.expected_diff_schema, OutcomeDist.from_dict(x.outcome_dist.to_dict()), x.passing_contexts)
            for x in skill.steps[:step_idx]
        )
        suffix = tuple(
            SkillStep(x.pre_facts, x.neg_pre_facts, x.action_schema, x.expected_diff_schema, OutcomeDist.from_dict(x.outcome_dist.to_dict()), x.passing_contexts)
            for x in skill.steps[step_idx + 1 :]
        )
        if patch is not None and patch.kind == "branch" and patch.replacement_step_action is not None and patch.replacement_expected_diff is not None and rep_act != st.action_schema:
            guarded_next = SkillStep(tuple(sorted(set(st.pre_facts) | set(add_pre), key=lambda f: f.sort_key())), st.neg_pre_facts, st.action_schema, st.expected_diff_schema, OutcomeDist(decay=self.decay), ())
            sib_steps = prefix + (sib_step, guarded_next) + suffix
        else:
            sib_steps = prefix + (sib_step,) + suffix
        sib_id = _sid("skb", {"p": skill.skill_id, "i": step_idx, "g": [f.to_dict() for f in add_pre], "a": rep_act.to_dict()})
        sibling = MacroSkill(sib_id, skill.level, skill.goal_schema, sib_steps, BetaUtilityGate(2.0, 1.0, float(len(sib_steps)), float(len(sib_steps))), skill.origin_model, 0)
        return patched_orig, sibling
