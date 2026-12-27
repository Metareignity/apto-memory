"""Stdlib-only VLM multimodal goal abduction & verified goal-falsification adapter."""

from __future__ import annotations

import base64
import json
from typing import Any, Callable

from src.apto_adapters.llm_proposer import HTTPModelTransport, extract_json_object
from src.apto_memory.compiler import MacroSkill
from src.apto_memory.runtime import AptoRuntime, EpisodeResult
from src.apto_memory.schema import (
    ActionCall,
    ContradictionPacket,
    Fact,
    GoalSpec,
    PatchProposal,
    SymbolicState,
)
from src.apto_memory.store import SkillStore


def _encode_image_obs(raw_obs: Any) -> tuple[str | None, str, str]:
    """Extract (image_b64, mime_type, state_summary) from bytes, dict, or SymbolicState."""
    if isinstance(raw_obs, bytes):
        return base64.b64encode(raw_obs).decode("ascii"), "image/png", ""
    if isinstance(raw_obs, dict):
        img_b = raw_obs.get("image_bytes")
        b64 = base64.b64encode(img_b).decode("ascii") if isinstance(img_b, bytes) else raw_obs.get("image_b64")
        mime = str(raw_obs.get("mime_type", "image/png"))
        summary = str(raw_obs.get("state_summary", ""))
        st = raw_obs.get("state")
        if not summary and isinstance(st, SymbolicState):
            summary = json.dumps(st.to_dict(), sort_keys=True, separators=(",", ":"))
        return (str(b64) if isinstance(b64, str) else None), mime, summary
    if isinstance(raw_obs, SymbolicState):
        return None, "image/png", json.dumps(raw_obs.to_dict(), sort_keys=True, separators=(",", ":"))
    return None, "image/png", str(raw_obs)


def _parse_goal_list(obj: dict[str, Any] | None) -> tuple[GoalSpec, ...]:
    if not isinstance(obj, dict) or not isinstance(obj.get("goals"), list):
        return ()
    out: list[GoalSpec] = []
    for item in obj["goals"]:
        if not isinstance(item, dict):
            continue
        gid = item.get("goal_id", "")
        req_raw = item.get("required_facts", [])
        forb_raw = item.get("forbidden_facts", [])
        if not isinstance(gid, str) or not isinstance(req_raw, list) or not isinstance(forb_raw, list):
            continue
        req: list[Fact] = []
        forb: list[Fact] = []
        ok = True
        for dst, src in ((req, req_raw), (forb, forb_raw)):
            for fe in src:
                if not isinstance(fe, dict) or not isinstance(fe.get("rel"), str) or not isinstance(fe.get("args", []), list) or any(not isinstance(a, str) for a in fe.get("args", [])):
                    ok = False; break
                dst.append(Fact(fe["rel"], tuple(fe.get("args", []))))
        if ok and req:
            out.append(GoalSpec(tuple(req), tuple(forb), goal_id=gid))
    return tuple(out)


class VLMGoalAdapter:
    """Abduces ranked GoalSpecs via a multimodal transport or callable and retires failed goals."""

    _SYS_GOALS = (
        "Propose ranked candidate symbolic goals as strict JSON only: "
        "{\"goals\": [{\"goal_id\": str, \"required_facts\": [{\"rel\": str, \"args\": [str]}], \"forbidden_facts\": []}]}"
    )

    def __init__(
        self,
        vision_client: Callable[[Any], tuple[GoalSpec, ...]] | None = None,
        fallback_action: Callable[[SymbolicState, GoalSpec, tuple[str, ...]], ActionCall | None] | None = None,
        model_id: str = "vlm-goal-stub",
        *,
        transport: HTTPModelTransport | None = None,
    ) -> None:
        self._vision_client = vision_client
        self._transport = transport
        self._fallback_action = fallback_action
        self.model_id = str(model_id or (transport.model if transport else "vlm-goal-stub"))
        self.falsified_goal_ids: set[str] = set()
        self.api_calls = self.prompt_tokens = self.completion_tokens = self.rejected_proposals = 0

    def build_goal_request(self, raw_obs: Any, state_summary: str = "") -> dict[str, Any]:
        """Package raw image bytes / base64 frames + state summary into a provider-agnostic request."""
        if self._transport is None:
            raise ValueError("HTTPModelTransport required to build multimodal HTTP request")
        b64, mime, inferred = _encode_image_obs(raw_obs)
        text = state_summary or inferred or "Infer ranked goal specifications."
        return self._transport.build_request(self._SYS_GOALS, text, image_b64=b64, mime_type=mime)

    def propose_goals(self, raw_obs: Any) -> tuple[GoalSpec, ...]:
        if self._vision_client is not None:
            goals = self._vision_client(raw_obs)
        elif self._transport is not None:
            b64, mime, summary = _encode_image_obs(raw_obs)
            text, pt, ct, _, _ = self._transport.complete(
                self._SYS_GOALS, summary or "Infer ranked goal specifications.", image_b64=b64, mime_type=mime
            )
            self.api_calls += 1
            self.prompt_tokens += pt
            self.completion_tokens += ct
            goals = _parse_goal_list(extract_json_object(text))
            if not goals:
                self.rejected_proposals += 1
        else:
            goals = ()
        return tuple(g for g in goals if g.goal_id not in self.falsified_goal_ids)

    def falsify_goal(self, goal: GoalSpec) -> None:
        """Retire a hallucinated or unreachable candidate goal."""
        if goal.goal_id:
            self.falsified_goal_ids.add(goal.goal_id)

    def propose_action(self, state: SymbolicState, goal: GoalSpec, allowed_ops: tuple[str, ...]) -> ActionCall | None:
        return self._fallback_action(state, goal, allowed_ops) if self._fallback_action else None

    def propose_patch(self, packet: ContradictionPacket) -> PatchProposal | None:
        del packet
        return None

    def score_state(self, raw_obs: Any, goal: GoalSpec) -> float | None:
        del raw_obs, goal
        return None


class GoalFalsifier:
    """Runs ranked candidate VLM goals through an isolated store until real verifier confirms solve."""

    def __init__(self, vlm: VLMGoalAdapter | None = None) -> None:
        self.vlm = vlm
        self.falsified_goal_ids: set[str] = set()
        self.melted_goals = 0
        self.attempts = 0
        self.active_goal_id = ""

    def solve_with_goals(
        self,
        runtime: AptoRuntime,
        raw_obs: Any,
        candidate_goals: tuple[GoalSpec, ...],
        verifier: Callable[[Any], bool],
        *,
        max_steps: int = 30,
        reset_fn: Callable[[], Any] | None = None,
    ) -> tuple[GoalSpec | None, EpisodeResult | None]:
        """Try candidate goals in order; melt any goal failing verifier without polluting live SkillStore."""
        live_store = runtime.store
        last_res: EpisodeResult | None = None
        for idx, goal in enumerate(candidate_goals):
            if goal.goal_id and goal.goal_id in self.falsified_goal_ids:
                continue
            self.attempts += 1
            self.active_goal_id = goal.goal_id
            obs_k = reset_fn() if (idx > 0 and reset_fn is not None) else raw_obs
            # Stage into a cloned store so hallucinated-goal skills never pollute live SkillStore.
            staged = SkillStore()
            for sk in live_store.all_skills():
                staged.put(MacroSkill.from_dict(sk.to_dict()))
            runtime.store = staged
            try:
                res = runtime.solve_episode(obs_k, goal, max_steps=max_steps)
            finally:
                runtime.store = live_store
            last_res = res
            if res.solved and bool(verifier(res.final_state)):
                for sk in staged.all_skills():
                    live_store.put(sk)
                return goal, res
            self.melted_goals += 1
            if goal.goal_id:
                self.falsified_goal_ids.add(goal.goal_id)
            if self.vlm is not None:
                self.vlm.falsify_goal(goal)
        return None, last_res
