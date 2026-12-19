"""Streaming Gemini multimodal client with incremental command parsing."""

from __future__ import annotations

import asyncio
import io
import os
from pathlib import Path
from typing import AsyncIterator, Optional

import numpy as np
import yaml
from dotenv import load_dotenv
from PIL import Image

from src.inference.api_guard import ApiGuard
from src.inference.stream_parser import ActionCommand, IncrementalCommandParser

SYSTEM_INSTRUCTION = (
    "You are a fast low-latency Windows computer-use agent. "
    "The user gives a screenshot with normalized coordinates from 0 to 1000 "
    "(x=0 left, x=1000 right, y=0 top, y=1000 bottom). "
    "Respond ONLY with one or more compact JSON action objects, one per line, "
    "with no markdown or prose. Formats: "
    '{"action":"click","x":500,"y":500} or '
    '{"action":"type","text":"..."} or '
    '{"action":"key","key":"win"} or '
    '{"action":"wait"}. Output the first action immediately.'
)


def load_config(config_path: str | Path = "config.yaml") -> dict:
    p = Path(config_path)
    if not p.exists():
        raise FileNotFoundError(
            f"{p} not found. Run scripts/discover_models.py first to discover the model."
        )
    return yaml.safe_load(p.read_text(encoding="utf-8")) or {}


def encode_frame_jpeg(image: np.ndarray, quality: int = 75, max_width: int = 768) -> bytes:
    """Encode a BGR/RGB frame to compact JPEG bytes for fast multimodal streaming."""
    rgb = image[:, :, ::-1] if image.shape[-1] == 3 else image
    pil_img = Image.fromarray(rgb.astype(np.uint8))
    if pil_img.width > max_width:
        ratio = max_width / float(pil_img.width)
        pil_img = pil_img.resize((max_width, int(pil_img.height * ratio)))
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


class GeminiStreamingClient:
    """Streams action commands from Gemini using the model discovered in config.yaml."""

    def __init__(
        self,
        model: Optional[str] = None,
        config_path: str | Path = "config.yaml",
        guard: Optional[ApiGuard] = None,
    ) -> None:
        load_dotenv()
        api_key = os.environ.get("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY is not set in environment or .env")
        if model is None:
            cfg = load_config(config_path)
            model = cfg["model"]
        self.model = model
        self.guard = guard or ApiGuard(max_requests=20)
        from google import genai

        self._client = genai.Client(api_key=api_key)

    async def stream_actions(
        self,
        image: np.ndarray,
        intent: str,
        frame_id: int,
        intent_version: int,
        early_dispatch: bool = True,
    ) -> AsyncIterator[ActionCommand]:
        """Yield ActionCommands as soon as they finish streaming (or after full response)."""
        from google.genai import types

        jpeg_bytes = encode_frame_jpeg(image)
        parser = IncrementalCommandParser(frame_id=frame_id, intent_version=intent_version)
        collected: list[ActionCommand] = []

        def _start_stream():
            return self._client.models.generate_content_stream(
                model=self.model,
                contents=[
                    types.Part.from_bytes(data=jpeg_bytes, mime_type="image/jpeg"),
                    f"User intent: {intent}",
                ],
                config=types.GenerateContentConfig(
                    system_instruction=SYSTEM_INSTRUCTION,
                    temperature=0.0,
                ),
            )

        stream = await asyncio.to_thread(
            self.guard.call,
            self.model,
            f"stream_infer_v{intent_version}_f{frame_id}",
            _start_stream,
        )

        for chunk in stream:
            await asyncio.sleep(0)  # yield to event loop for cancellation checks
            text = getattr(chunk, "text", None) or ""
            if not text:
                continue
            cmds = parser.feed(text)
            for cmd in cmds:
                # Rescale normalized 0..1000 coordinates to actual screen pixels
                if cmd.action == "click" and cmd.x is not None and cmd.y is not None:
                    h, w = image.shape[:2]
                    px = max(0, min(w - 1, int(round((cmd.x / 1000.0) * w))))
                    py = max(0, min(h - 1, int(round((cmd.y / 1000.0) * h))))
                    cmd = ActionCommand(
                        action=cmd.action,
                        x=px,
                        y=py,
                        text=cmd.text,
                        key=cmd.key,
                        frame_id=cmd.frame_id,
                        intent_version=cmd.intent_version,
                        raw_json=cmd.raw_json,
                        emitted_at=cmd.emitted_at,
                    )
                if early_dispatch:
                    yield cmd
                else:
                    collected.append(cmd)

        if not early_dispatch:
            for cmd in collected:
                yield cmd
