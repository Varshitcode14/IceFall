"""Traditional sequential computer-use loop for apples-to-apples comparison.

Capture -> Send -> Wait for full response -> Execute -> Repeat.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional

import numpy as np

from src.execution.executor import ActionExecutor
from src.inference.stream_parser import ActionCommand
from src.perception.frame_buffer import Frame


@dataclass
class SequentialResult:
    ttfa_ms: List[float] = field(default_factory=list)
    executed: int = 0
    errors: int = 0


async def run_sequential_loop(
    frame_source: Callable[[], np.ndarray],
    intent: str,
    model_fn: Callable[[np.ndarray, str, int], asyncio.Future | object],
    executor: ActionExecutor,
    steps: int = 1,
) -> SequentialResult:
    """Run ``steps`` sequential capture -> full infer -> execute iterations."""
    res = SequentialResult()
    for step in range(1, steps + 1):
        t0 = time.monotonic()
        img = frame_source()
        frame = Frame(frame_id=step, timestamp=t0, image=img)
        raw_cmds = model_fn(img, intent, step)
        if asyncio.iscoroutine(raw_cmds):
            cmds: List[ActionCommand] = await raw_cmds
        else:
            cmds = list(raw_cmds)  # type: ignore[arg-type]
        first_recorded = False
        for cmd in cmds:
            out = executor.execute_one(cmd, reference_frame=frame)
            if out.status == "executed":
                res.executed += 1
                if not first_recorded:
                    res.ttfa_ms.append((out.executed_at - t0) * 1000.0)
                    first_recorded = True
    return res
