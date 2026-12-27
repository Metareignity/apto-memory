"""In-memory indexed SkillStore with SHA-256-verified JSONL persistence (zero pickle).

Pure Python stdlib only. Zero built-in digest randomization or domain assumptions.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from src.apto_memory.compiler import MacroSkill


def _record_sha256(payload: dict) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class SkillStore:
    """Deterministic in-memory + append-only JSONL repository for MacroSkills."""

    def __init__(self) -> None:
        self._skills: dict[str, MacroSkill] = {}
        self._order: list[str] = []

    def __len__(self) -> int:
        return len(self._skills)

    def put(self, skill: MacroSkill) -> None:
        """Insert or update a MacroSkill while preserving deterministic insertion order."""
        if skill.skill_id not in self._skills:
            self._order.append(skill.skill_id)
        self._skills[skill.skill_id] = skill

    def get(self, skill_id: str) -> MacroSkill | None:
        return self._skills.get(skill_id)

    def all_skills(self) -> list[MacroSkill]:
        return [self._skills[sid] for sid in self._order if sid in self._skills]

    def replace_after_melt(
        self, old_id: str, updated_orig: MacroSkill, sibling: MacroSkill | None = None
    ) -> None:
        """Atomically update a melted skill and optionally register its specialized sibling."""
        if old_id in self._skills and updated_orig.skill_id == old_id:
            self._skills[old_id] = updated_orig
        else:
            self.put(updated_orig)
        if sibling is not None:
            self.put(sibling)

    def serialize_jsonl(self) -> str:
        """Return canonical byte-identical JSONL string with per-record SHA-256 digests."""
        lines: list[str] = []
        for sk in self.all_skills():
            payload = sk.to_dict()
            rec = {"skill": payload, "sha256": _record_sha256(payload)}
            lines.append(json.dumps(rec, sort_keys=True, separators=(",", ":")))
        return ("\n".join(lines) + "\n") if lines else ""

    def save(self, path: str | Path, *, append: bool = False) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        mode = "a" if append else "w"
        with p.open(mode, encoding="utf-8", newline="\n") as fh:
            fh.write(self.serialize_jsonl())

    def load(self, path: str | Path) -> int:
        """Load JSONL records, verifying SHA-256 digest on every record (latest wins per id)."""
        p = Path(path)
        if not p.exists():
            return 0
        count = 0
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            payload = rec["skill"]
            expected = str(rec["sha256"])
            actual = _record_sha256(payload)
            if actual != expected:
                raise ValueError(f"SkillStore SHA-256 mismatch for {payload.get('skill_id')}: {actual} != {expected}")
            self.put(MacroSkill.from_dict(payload))
            count += 1
        return count
