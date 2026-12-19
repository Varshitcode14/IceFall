"""Discover available Gemini models via the API, select the fastest
image-capable Flash / Flash-Lite model, save to config.yaml, and optionally
run one tiny smoke-test call.

Never prints or logs GEMINI_API_KEY.
"""

from __future__ import annotations

import argparse
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, List, Tuple

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.inference.api_guard import ApiGuard  # noqa: E402


def _normalize_model_name(name: str) -> str:
    return name.removeprefix("models/")


def _supports_generate_content(model: Any) -> bool:
    actions = getattr(model, "supported_actions", None) or getattr(
        model, "supported_generation_methods", None
    )
    if not actions:
        return True
    return any("generatecontent" in str(a).lower() for a in actions)


def _score_model(name: str) -> Tuple[int, float, int]:
    """Lower score tuple = preferred (fastest multimodal Flash-Lite / Flash).

    Returns (tier, -version, penalty).
    """
    n = name.lower()
    # Exclude non-general / specialized models that aren't general multimodal chat/vision
    excluded = (
        "embedding",
        "imagen",
        "veo",
        "tts",
        "audio",
        "live",
        "robotics",
        "computer-use",
        "aqa",
        "learnlm",
        "gemma",
        "whisper",
    )
    if any(tok in n for tok in excluded):
        return (99, 0.0, 99)
    if "gemini" not in n:
        return (98, 0.0, 99)

    ver_match = re.search(r"gemini-(\d+(?:\.\d+)?)", n)
    version = float(ver_match.group(1)) if ver_match else 0.0

    # Prefer Flash-Lite > Flash > everything else; stable > preview/exp/latest alias
    if "flash-lite" in n:
        tier = 0
    elif "flash" in n:
        tier = 1
    else:
        tier = 5

    penalty = 0
    if "preview" in n or "exp" in n:
        penalty += 2
    if "thinking" in n:
        penalty += 3
    if "8b" in n:
        penalty += 1
    return (tier, -version, penalty)


def pick_fastest_model(models: List[Any]) -> tuple[str, List[str]]:
    candidates: List[tuple[Tuple[int, float, int], str]] = []
    for m in models:
        if not _supports_generate_content(m):
            continue
        raw_name = getattr(m, "name", "")
        if not raw_name:
            continue
        clean = _normalize_model_name(raw_name)
        score = _score_model(clean)
        if score[0] < 90:
            candidates.append((score, clean))
    candidates.sort(key=lambda item: item[0])
    ordered = [name for _, name in candidates]
    if not ordered:
        raise RuntimeError("No image-capable Gemini Flash/Flash-Lite models discovered.")
    return ordered[0], ordered


def main() -> int:
    parser = argparse.ArgumentParser(description="Discover Gemini models and run smoke test.")
    parser.add_argument("--config", default=str(ROOT / "config.yaml"))
    parser.add_argument("--max-requests", type=int, default=20)
    parser.add_argument("--smoke-test", action="store_true", help="Run 1 tiny generate_content call")
    parser.add_argument("--log-path", default=str(ROOT / "usage_log.jsonl"))
    args = parser.parse_args()

    load_dotenv(ROOT / ".env")
    if not os.environ.get("GEMINI_API_KEY"):
        print(
            "ERROR: GEMINI_API_KEY is not set in environment or .env. "
            "Copy .env.example to .env and add your key.",
            file=sys.stderr,
        )
        return 2

    from google import genai

    client = genai.Client(api_key=os.environ["GEMINI_API_KEY"])
    models = list(client.models.list())
    selected, ordered = pick_fastest_model(models)

    config_data = {
        "model": selected,
        "discovered_at": datetime.now(timezone.utc).isoformat(),
        "candidates_top5": ordered[:5],
        "api": {
            "max_requests_default": 20,
            "rpm_limit_default": 15,
            "live_video_fps": 1,
            "live_video_resolution": "768x768",
        },
        "perception": {
            "diff_threshold": 0.015,
            "target_fps": 30,
        },
        "execution": {
            "kill_switch_window_s": 0.6,
            "roi_radius_px": 32,
            "roi_diff_threshold": 0.05,
        },
    }

    config_path = Path(args.config)
    config_path.write_text(yaml.safe_dump(config_data, sort_keys=False), encoding="utf-8")
    print(f"Selected model: {selected}")
    print(f"Top 5 candidates: {ordered[:5]}")
    print(f"Wrote config to: {config_path}")

    if args.smoke_test:
        guard = ApiGuard(max_requests=args.max_requests, log_path=args.log_path)
        resp = guard.call(
            model=selected,
            purpose="phase0_smoke_test",
            fn=lambda: client.models.generate_content(
                model=selected,
                contents="Reply with the single word: OK",
            ),
        )
        text = (getattr(resp, "text", "") or "").strip()
        print(f"Smoke test response: {text!r}")
        print(f"API calls used (generate_content): {guard.request_count}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
