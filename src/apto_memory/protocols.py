"""Model-agnostic adapter and proposer protocols (Fork 1 Milestone 0).

Pure Python stdlib only. Any LLM, VLM, JEPA, local model, or test oracle implements these.
"""

from __future__ import annotations

from typing import Any, Protocol, runtime_checkable

from src.apto_memory.schema import (
    ActionCall,
    ContradictionPacket,
    GoalSpec,
    PatchProposal,
    SymbolicState,
)


@runtime_checkable
class StateAdapter(Protocol):
    """Maps raw observations into canonical SymbolicState and executes ActionCalls."""

    def observe(self, raw_obs: Any) -> SymbolicState:
        """Convert a raw environment observation into a canonical SymbolicState."""
        ...

    def allowed_ops(self, raw_obs: Any) -> tuple[str, ...]:
        """Return currently permitted operator identifiers."""
        ...

    def is_goal_met(self, raw_obs: Any, goal: GoalSpec) -> bool:
        """Check whether the goal holds in the given observation."""
        ...

    def step(self, action: ActionCall) -> Any:
        """Execute one grounded ActionCall and return the next raw observation."""
        ...


@runtime_checkable
class ProposerProtocol(Protocol):
    """Uniform teacher/oracle interface for action, patch, goal, and value proposals."""

    model_id: str

    def propose_action(
        self, state: SymbolicState, goal: GoalSpec, allowed_ops: tuple[str, ...]
    ) -> ActionCall | None:
        """Propose the next grounded ActionCall when no gated skill applies."""
        ...

    def propose_patch(self, packet: ContradictionPacket) -> PatchProposal | None:
        """Propose a minimal guard/branch/replacement patch for a contradicted skill step."""
        ...

    def propose_goals(self, raw_obs: Any) -> tuple[GoalSpec, ...]:
        """Abduce candidate symbolic GoalSpecs directly from an observation."""
        ...

    def score_state(self, raw_obs: Any, goal: GoalSpec) -> float | None:
        """Optional heuristic or embedding-distance score (higher = closer to goal)."""
        ...
