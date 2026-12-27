"""Canonical symbolic schema, digests, escalation packets, and deterministic unifier.

Pure Python stdlib only. Zero built-in digest randomization or domain assumptions.
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from typing import Any, Literal


def _canonical_digest(payload: Any) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.blake2b(raw, digest_size=16).hexdigest()


def is_var(sym: str) -> bool:
    """Return True if symbol uses the canonical variable prefix '$v'."""
    return isinstance(sym, str) and sym.startswith("$v") and len(sym) > 2


@dataclass(frozen=True, slots=True)
class Fact:
    """Immutable atomic symbolic fact."""

    rel: str
    args: tuple[str, ...] = ()

    def sort_key(self) -> tuple[str, int, tuple[str, ...]]:
        return (self.rel, len(self.args), self.args)

    def to_dict(self) -> dict[str, Any]:
        return {"rel": self.rel, "args": list(self.args)}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Fact":
        return cls(str(data["rel"]), tuple(str(a) for a in data.get("args", ())))

    def digest(self) -> str:
        return _canonical_digest(self.to_dict())


def _canonical_facts(facts: tuple[Fact, ...] | list[Fact]) -> tuple[Fact, ...]:
    return tuple(sorted(set(facts), key=lambda f: f.sort_key()))


@dataclass(frozen=True, slots=True)
class EffectDiff:
    """Canonical difference between two SymbolicStates."""

    added: tuple[Fact, ...] = ()
    removed: tuple[Fact, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "added", _canonical_facts(self.added))
        object.__setattr__(self, "removed", _canonical_facts(self.removed))

    @property
    def is_empty(self) -> bool:
        return not self.added and not self.removed

    def apply(self, state: "SymbolicState") -> "SymbolicState":
        rem = set(self.removed)
        kept = [f for f in state.facts if f not in rem]
        kept.extend(self.added)
        return SymbolicState(tuple(kept))

    def to_dict(self) -> dict[str, Any]:
        return {
            "added": [f.to_dict() for f in self.added],
            "removed": [f.to_dict() for f in self.removed],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "EffectDiff":
        return cls(
            added=tuple(Fact.from_dict(x) for x in data.get("added", ())),
            removed=tuple(Fact.from_dict(x) for x in data.get("removed", ())),
        )

    def digest(self) -> str:
        return _canonical_digest(self.to_dict())


@dataclass(frozen=True, slots=True)
class SymbolicState:
    """Immutable sorted, deduplicated collection of atomic Facts."""

    facts: tuple[Fact, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "facts", _canonical_facts(self.facts))

    def contains(self, fact: Fact) -> bool:
        return fact in self.facts

    def query(self, pattern: Fact) -> list[dict[str, str]]:
        """Return all canonical bindings matching a single Fact pattern."""
        return match_pattern((pattern,), self)

    def diff(self, next_state: "SymbolicState") -> EffectDiff:
        prev_s = set(self.facts)
        next_s = set(next_state.facts)
        added = tuple(f for f in next_state.facts if f not in prev_s)
        removed = tuple(f for f in self.facts if f not in next_s)
        return EffectDiff(added=added, removed=removed)

    def to_dict(self) -> dict[str, Any]:
        return {"facts": [f.to_dict() for f in self.facts]}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "SymbolicState":
        return cls(tuple(Fact.from_dict(x) for x in data.get("facts", ())))

    def digest(self) -> str:
        return _canonical_digest(self.to_dict())


@dataclass(frozen=True, slots=True)
class ActionCall:
    """Canonical action with sorted key-value string arguments."""

    op: str
    args: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        norm = tuple(sorted((str(k), str(v)) for k, v in self.args))
        object.__setattr__(self, "args", norm)

    def arg_map(self) -> dict[str, str]:
        return dict(self.args)

    def to_dict(self) -> dict[str, Any]:
        return {"op": self.op, "args": [[k, v] for k, v in self.args]}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ActionCall":
        return cls(str(data["op"]), tuple((str(k), str(v)) for k, v in data.get("args", ())))

    def digest(self) -> str:
        return _canonical_digest(self.to_dict())


@dataclass(frozen=True, slots=True)
class GoalSpec:
    """Symbolic goal specification with required and forbidden facts."""

    required_facts: tuple[Fact, ...] = ()
    forbidden_facts: tuple[Fact, ...] = ()
    goal_id: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "required_facts", _canonical_facts(self.required_facts))
        object.__setattr__(self, "forbidden_facts", _canonical_facts(self.forbidden_facts))

    def is_satisfied(self, state: SymbolicState) -> bool:
        present = set(state.facts)
        if any(f not in present for f in self.required_facts):
            return False
        if any(f in present for f in self.forbidden_facts):
            return False
        return True

    def to_dict(self) -> dict[str, Any]:
        return {
            "goal_id": self.goal_id,
            "required_facts": [f.to_dict() for f in self.required_facts],
            "forbidden_facts": [f.to_dict() for f in self.forbidden_facts],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "GoalSpec":
        return cls(
            required_facts=tuple(Fact.from_dict(x) for x in data.get("required_facts", ())),
            forbidden_facts=tuple(Fact.from_dict(x) for x in data.get("forbidden_facts", ())),
            goal_id=str(data.get("goal_id", "")),
        )

    def digest(self) -> str:
        return _canonical_digest(self.to_dict())


@dataclass(frozen=True, slots=True)
class ContradictionPacket:
    """Structured diagnostic payload emitted when a compiled step contradicts reality."""

    skill_id: str
    step_idx: int
    failing_state: SymbolicState
    passing_contexts: tuple[SymbolicState, ...]
    expected_diff: EffectDiff
    observed_diff: EffectDiff
    entropy: float
    action: ActionCall
    goal_id: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "skill_id": self.skill_id,
            "step_idx": self.step_idx,
            "failing_state": self.failing_state.to_dict(),
            "passing_contexts": [s.to_dict() for s in self.passing_contexts],
            "expected_diff": self.expected_diff.to_dict(),
            "observed_diff": self.observed_diff.to_dict(),
            "entropy": self.entropy,
            "action": self.action.to_dict(),
            "goal_id": self.goal_id,
        }


@dataclass(frozen=True, slots=True)
class PatchProposal:
    """Structured single-step patch returned by a proposer upon contradiction."""

    kind: Literal["guard", "branch", "replace_step", "noop"] = "branch"
    add_pre_facts: tuple[Fact, ...] = ()
    add_neg_pre_facts: tuple[Fact, ...] = ()
    replacement_step_action: ActionCall | None = None
    replacement_expected_diff: EffectDiff | None = None
    note: str = ""


def _unify_fact(pat: Fact, ground: Fact, bindings: dict[str, str]) -> dict[str, str] | None:
    if pat.rel != ground.rel or len(pat.args) != len(ground.args):
        return None
    nxt = dict(bindings)
    for pa, ga in zip(pat.args, ground.args):
        if is_var(pa):
            bound = nxt.get(pa)
            if bound is None:
                nxt[pa] = ga
            elif bound != ga:
                return None
        elif pa != ga:
            return None
    return nxt


def substitute_facts(fact_schemas: tuple[Fact, ...], bindings: dict[str, str]) -> tuple[Fact, ...]:
    """Instantiate fact schemas with variable bindings in canonical order."""
    out = [
        Fact(f.rel, tuple(bindings.get(a, a) if is_var(a) else a for a in f.args))
        for f in fact_schemas
    ]
    return _canonical_facts(out)


def substitute_action(action_schema: ActionCall, bindings: dict[str, str]) -> ActionCall:
    """Instantiate an ActionCall schema with variable bindings."""
    args = tuple((k, bindings.get(v, v) if is_var(v) else v) for k, v in action_schema.args)
    return ActionCall(action_schema.op, args)


def substitute_diff(diff_schema: EffectDiff, bindings: dict[str, str]) -> EffectDiff:
    """Instantiate an EffectDiff schema with variable bindings."""
    return EffectDiff(
        added=substitute_facts(diff_schema.added, bindings),
        removed=substitute_facts(diff_schema.removed, bindings),
    )


def match_pattern(
    pattern_facts: tuple[Fact, ...],
    state: SymbolicState,
    initial_bindings: dict[str, str] | None = None,
    neg_facts: tuple[Fact, ...] = (),
) -> list[dict[str, str]]:
    """Deterministic backtracking unification returning canonically sorted bindings."""
    ordered = sorted(pattern_facts, key=lambda f: (sum(1 for a in f.args if is_var(a)), f.sort_key()))
    by_sig: dict[tuple[str, int], list[Fact]] = {}
    for gf in state.facts:
        by_sig.setdefault((gf.rel, len(gf.args)), []).append(gf)
    present = set(state.facts)
    results: list[dict[str, str]] = []
    seen: set[tuple[tuple[str, str], ...]] = set()

    def _bt(idx: int, cur: dict[str, str]) -> None:
        if idx == len(ordered):
            if neg_facts:
                for nf in neg_facts:
                    inst = Fact(nf.rel, tuple(cur.get(a, a) if is_var(a) else a for a in nf.args))
                    if inst in present:
                        return
            sig = tuple(sorted(cur.items()))
            if sig not in seen:
                seen.add(sig)
                results.append(dict(sig))
            return
        pf = ordered[idx]
        for gf in by_sig.get((pf.rel, len(pf.args)), ()):
            nxt = _unify_fact(pf, gf, cur)
            if nxt is not None:
                _bt(idx + 1, nxt)

    _bt(0, dict(initial_bindings) if initial_bindings else {})
    results.sort(key=lambda d: tuple(sorted(d.items())))
    return results
