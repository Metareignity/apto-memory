"""Statistical outcome tracking and Beta utility gating (Fork 1 Milestone 0).

Pure Python stdlib only. Zero built-in digest randomization or domain assumptions.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Literal

from src.apto_memory.schema import EffectDiff

ConflictClass = Literal["CLEAN", "NOISE", "LATENT_SPLIT"]


class OutcomeDist:
    """Sparse exponentially decayed distribution over canonical EffectDiff digests."""

    def __init__(self, decay: float = 0.98) -> None:
        if not (0.0 < float(decay) <= 1.0):
            raise ValueError("decay must be in (0, 1]")
        self.decay = float(decay)
        self._entries: dict[str, tuple[EffectDiff, float]] = {}

    def observe(self, diff: EffectDiff) -> None:
        """Apply exponential decay to prior weights and increment observed diff count by 1."""
        d = diff.digest()
        if self.decay < 1.0:
            self._entries = {
                k: (ef, w * self.decay)
                for k, (ef, w) in self._entries.items()
                if w * self.decay > 1e-12
            }
        prev = self._entries.get(d)
        if prev is None:
            self._entries[d] = (diff, 1.0)
        else:
            self._entries[d] = (prev[0], prev[1] + 1.0)

    def total_weight(self) -> float:
        return sum(w for _, w in self._entries.values())

    def distinct_count(self) -> int:
        return len(self._entries)

    def _ranked(self) -> list[tuple[str, EffectDiff, float]]:
        items = [(dig, ef, w) for dig, (ef, w) in self._entries.items()]
        items.sort(key=lambda t: (-t[2], t[0]))
        return items

    def dominant(self) -> tuple[EffectDiff, float]:
        """Return (most_likely_diff, probability); empty diff with 0.0 if unobserved."""
        ranked = self._ranked()
        tot = self.total_weight()
        if not ranked or tot <= 0.0:
            return (EffectDiff(), 0.0)
        _, ef, w = ranked[0]
        return (ef, w / tot)

    def shannon_entropy(self) -> float:
        """Return Shannon entropy in bits over observed outcome weights."""
        tot = self.total_weight()
        if tot <= 0.0 or len(self._entries) <= 1:
            return 0.0
        ent = 0.0
        for _, w in self._entries.values():
            p = w / tot
            if p > 0.0:
                ent -= p * math.log2(p)
        return ent

    def classify_conflict(self) -> ConflictClass:
        """Classify outcomes as CLEAN, transient NOISE, or genuine LATENT_SPLIT."""
        ranked = self._ranked()
        tot = self.total_weight()
        if len(ranked) <= 1 or tot <= 0.0:
            return "CLEAN"
        dom_p = ranked[0][2] / tot
        sec_p = ranked[1][2] / tot
        ent = self.shannon_entropy()
        if dom_p >= 0.95:
            return "CLEAN"
        if sec_p >= 0.20 or (ent >= 0.75 and tot >= 3.0):
            return "LATENT_SPLIT"
        if dom_p >= 0.80 and ent < 0.75:
            return "NOISE"
        return "LATENT_SPLIT"

    def to_dict(self) -> dict[str, Any]:
        return {
            "decay": self.decay,
            "entries": [
                {"digest": dig, "diff": ef.to_dict(), "weight": w}
                for dig, ef, w in self._ranked()
            ],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "OutcomeDist":
        dist = cls(decay=float(data.get("decay", 0.98)))
        for item in data.get("entries", ()):
            ef = EffectDiff.from_dict(item["diff"])
            dig = str(item.get("digest", ef.digest()))
            dist._entries[dig] = (ef, float(item["weight"]))
        return dist


@dataclass(slots=True)
class BetaUtilityGate:
    """Beta reliability posterior paired with expected net-cost utility gating."""

    alpha: float = 2.0
    beta: float = 1.0
    avg_skill_steps: float = 1.0
    avg_proposer_calls_saved: float = 1.0
    invocations: int = 0

    def posterior_mean(self) -> float:
        tot = self.alpha + self.beta
        return (self.alpha / tot) if tot > 0.0 else 0.5

    def lcb(self, z: float = 1.0) -> float:
        p = self.posterior_mean()
        denom = self.alpha + self.beta + 1.0
        std = math.sqrt(max(0.0, p * (1.0 - p)) / max(1.0, denom))
        return max(0.0, p - float(z) * std)

    def record_outcome(
        self, succeeded: bool, skill_steps: int = 1, proposer_calls_saved: float = 1.0
    ) -> None:
        if succeeded:
            self.alpha += 1.0
        else:
            self.beta += 1.0
        self.invocations += 1
        rate = 0.25 if self.invocations > 1 else 1.0
        self.avg_skill_steps = (1.0 - rate) * self.avg_skill_steps + rate * float(skill_steps)
        self.avg_proposer_calls_saved = (
            (1.0 - rate) * self.avg_proposer_calls_saved + rate * float(proposer_calls_saved)
        )

    def should_invoke(
        self, min_prob: float = 0.65, proposer_cost: float = 10.0, step_cost: float = 1.0
    ) -> bool:
        """Disable macros whose reliability or expected net value falls below direct proposer use."""
        p = self.posterior_mean()
        if p < float(min_prob):
            return False
        expected_saved = p * self.avg_proposer_calls_saved * float(proposer_cost)
        expected_spend = self.avg_skill_steps * float(step_cost)
        return expected_saved > expected_spend

    def to_dict(self) -> dict[str, Any]:
        return {
            "alpha": self.alpha,
            "beta": self.beta,
            "avg_skill_steps": self.avg_skill_steps,
            "avg_proposer_calls_saved": self.avg_proposer_calls_saved,
            "invocations": self.invocations,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "BetaUtilityGate":
        return cls(
            alpha=float(data.get("alpha", 2.0)),
            beta=float(data.get("beta", 1.0)),
            avg_skill_steps=float(data.get("avg_skill_steps", 1.0)),
            avg_proposer_calls_saved=float(data.get("avg_proposer_calls_saved", 1.0)),
            invocations=int(data.get("invocations", 0)),
        )
