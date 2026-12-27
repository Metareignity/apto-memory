"""Stdlib-only JEPA FSQ quantization, distance scoring & noise-tolerance adapter."""

from __future__ import annotations

import math
from typing import Any, Callable, Literal

from src.apto_memory.schema import (
    ActionCall,
    ContradictionPacket,
    Fact,
    GoalSpec,
    PatchProposal,
    SymbolicState,
)

DistanceMetric = Literal["l2", "cosine"]


def fsq_quantize(
    vec: tuple[float, ...],
    levels: int | tuple[int, ...] = 5,
    bounds: tuple[float, float] = (-1.0, 1.0),
) -> tuple[str, ...]:
    """Deterministic Finite Scalar Quantization mapping continuous coordinates to discrete tokens q_0..q_{L-1}."""
    lo, hi = float(bounds[0]), float(bounds[1])
    if hi <= lo:
        raise ValueError("fsq bounds must satisfy hi > lo")
    span = hi - lo
    if isinstance(levels, int):
        lv_tuple = (levels,) * len(vec)
    else:
        if len(levels) != len(vec):
            raise ValueError("fsq_levels length must match latent vector dimension")
        lv_tuple = levels
    tokens: list[str] = []
    for x, lv in zip(vec, lv_tuple):
        if int(lv) < 2:
            raise ValueError("each FSQ level must be >= 2")
        clamped = min(hi, max(lo, float(x)))
        norm = (clamped - lo) / span
        bin_idx = min(int(lv) - 1, max(0, int(math.floor(norm * float(lv)))))
        tokens.append(f"q_{bin_idx}")
    return tuple(tokens)


def embedding_distance(
    pred_vec: tuple[float, ...], obs_vec: tuple[float, ...], metric: DistanceMetric = "l2"
) -> float:
    """Compute Euclidean (L2) or cosine (1 - cos_sim) distance between two latent vectors."""
    if len(pred_vec) != len(obs_vec):
        raise ValueError("latent vector dimensions must match")
    if metric == "l2":
        return math.sqrt(sum((float(a) - float(b)) ** 2 for a, b in zip(pred_vec, obs_vec)))
    if metric == "cosine":
        na = math.sqrt(sum(float(a) * float(a) for a in pred_vec))
        nb = math.sqrt(sum(float(b) * float(b) for b in obs_vec))
        if na == 0.0 and nb == 0.0:
            return 0.0
        if na == 0.0 or nb == 0.0:
            return 1.0
        dot = sum(float(a) * float(b) for a, b in zip(pred_vec, obs_vec))
        cos_sim = max(-1.0, min(1.0, dot / (na * nb)))
        return 1.0 - cos_sim
    raise ValueError(f"Unsupported distance metric: {metric}")


def is_visual_noise(dist: float, threshold: float = 0.15) -> bool:
    """Return True when continuous prediction error sits below the discrete contradiction threshold."""
    return float(dist) < float(threshold)


class JEPASensorAdapter:
    """Bridges quantized continuous latent vectors to SymbolicState + embedding-distance scoring."""

    def __init__(
        self,
        encoder: Callable[[Any], tuple[float, ...]],
        quantizer: Callable[[tuple[float, ...]], SymbolicState] | None = None,
        goal_embeddings: dict[str, tuple[float, ...]] | None = None,
        action_fn: Callable[[SymbolicState, GoalSpec, tuple[str, ...]], ActionCall | None] | None = None,
        model_id: str = "jepa-sensor-stub",
        *,
        fsq_levels: int | tuple[int, ...] = 5,
        fsq_bounds: tuple[float, float] = (-1.0, 1.0),
        slot_rel: str = "slot",
        metric: DistanceMetric = "l2",
        noise_threshold: float = 0.15,
    ) -> None:
        self._encoder = encoder
        self._quantizer = quantizer
        self._goal_embeddings = dict(goal_embeddings or {})
        self._action_fn = action_fn
        self.model_id = str(model_id)
        self.fsq_levels = fsq_levels
        self.fsq_bounds = fsq_bounds
        self.slot_rel = str(slot_rel)
        self.metric: DistanceMetric = metric
        self.noise_threshold = float(noise_threshold)

    def fsq_state(self, vec: tuple[float, ...]) -> SymbolicState:
        """Quantize a continuous latent vector into canonical Fact(slot_rel, (idx, q_k)) facts."""
        toks = fsq_quantize(vec, levels=self.fsq_levels, bounds=self.fsq_bounds)
        return SymbolicState(tuple(Fact(self.slot_rel, (str(i), tok)) for i, tok in enumerate(toks)))

    def encode_to_state(self, raw_obs: Any) -> SymbolicState:
        vec = self._encoder(raw_obs)
        return self._quantizer(vec) if self._quantizer is not None else self.fsq_state(vec)

    def embedding_distance(
        self, pred_vec: tuple[float, ...], obs_vec: tuple[float, ...], metric: DistanceMetric | None = None
    ) -> float:
        return embedding_distance(pred_vec, obs_vec, metric=metric or self.metric)

    def is_visual_noise(self, dist: float, threshold: float | None = None) -> bool:
        return is_visual_noise(dist, threshold=self.noise_threshold if threshold is None else threshold)

    def classify_surprise(
        self, pred_vec: tuple[float, ...], obs_vec: tuple[float, ...], threshold: float | None = None
    ) -> str:
        dist = self.embedding_distance(pred_vec, obs_vec)
        return "NOISE" if self.is_visual_noise(dist, threshold=threshold) else "SURPRISE"

    def score_state(self, raw_obs: Any, goal: GoalSpec, metric: DistanceMetric | None = None) -> float | None:
        tgt = self._goal_embeddings.get(goal.goal_id)
        if tgt is None:
            return None
        vec = self._encoder(raw_obs)
        if len(vec) != len(tgt):
            return None
        return -self.embedding_distance(vec, tgt, metric=metric)

    def propose_action(self, state: SymbolicState, goal: GoalSpec, allowed_ops: tuple[str, ...]) -> ActionCall | None:
        return self._action_fn(state, goal, allowed_ops) if self._action_fn else None

    def propose_patch(self, packet: ContradictionPacket) -> PatchProposal | None:
        del packet
        return None

    def propose_goals(self, raw_obs: Any) -> tuple[GoalSpec, ...]:
        del raw_obs
        return ()
