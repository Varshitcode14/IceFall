"""Incremental JSON command parser for early dispatch during LLM streaming."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, List, Optional


@dataclass(frozen=True)
class ActionCommand:
    """Single executable UI action parsed from a model stream."""

    action: str
    x: Optional[int] = None
    y: Optional[int] = None
    text: Optional[str] = None
    key: Optional[str] = None
    frame_id: Optional[int] = None
    intent_version: int = 0
    raw_json: str = ""
    emitted_at: float = field(default_factory=time.monotonic)
    meta: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(
        cls,
        data: dict[str, Any],
        raw_json: str = "",
        frame_id: Optional[int] = None,
        intent_version: int = 0,
    ) -> Optional["ActionCommand"]:
        action = str(data.get("action") or data.get("type") or "").strip().lower()
        if not action:
            return None
        x = data.get("x")
        y = data.get("y")
        return cls(
            action=action,
            x=int(round(float(x))) if x is not None else None,
            y=int(round(float(y))) if y is not None else None,
            text=str(data["text"]) if data.get("text") is not None else None,
            key=str(data["key"]) if data.get("key") is not None else None,
            frame_id=data.get("frame_id", frame_id),
            intent_version=int(data.get("intent_version", intent_version)),
            raw_json=raw_json,
        )


class IncrementalCommandParser:
    """Extracts complete JSON action objects the instant their closing ``}`` arrives.

    Handles arbitrary chunk boundaries, markdown code fences, prose around JSON,
    escaped quotes, and nested braces inside string values.
    """

    def __init__(self, frame_id: Optional[int] = None, intent_version: int = 0) -> None:
        self.frame_id = frame_id
        self.intent_version = intent_version
        self._buf: List[str] = []
        self._depth: int = 0
        self._in_string: bool = False
        self._escape: bool = False

    def reset(self, frame_id: Optional[int] = None, intent_version: int = 0) -> None:
        self.frame_id = frame_id
        self.intent_version = intent_version
        self._buf.clear()
        self._depth = 0
        self._in_string = False
        self._escape = False

    def feed(self, chunk: str) -> List[ActionCommand]:
        """Feed a partial text chunk and return any newly completed ActionCommands."""
        emitted: List[ActionCommand] = []
        for ch in chunk:
            if self._depth == 0:
                if ch == "{":
                    self._buf = ["{"]
                    self._depth = 1
                    self._in_string = False
                    self._escape = False
                continue

            self._buf.append(ch)
            if self._in_string:
                if self._escape:
                    self._escape = False
                elif ch == "\\":
                    self._escape = True
                elif ch == '"':
                    self._in_string = False
                continue

            if ch == '"':
                self._in_string = True
            elif ch == "{":
                self._depth += 1
            elif ch == "}":
                self._depth -= 1
                if self._depth == 0:
                    raw = "".join(self._buf)
                    self._buf.clear()
                    try:
                        parsed = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(parsed, dict):
                        cmd = ActionCommand.from_dict(
                            parsed,
                            raw_json=raw,
                            frame_id=self.frame_id,
                            intent_version=self.intent_version,
                        )
                        if cmd is not None:
                            emitted.append(cmd)
        return emitted
