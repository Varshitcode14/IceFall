"""Live microphone capture + lightweight RMS Energy VAD (pure NumPy + sounddevice).

Supports barge-in detection (speech_start fires immediately to cancel stale
in-flight inference) and emits compact 16kHz mono WAV bytes on utterance end.
"""

from __future__ import annotations

import asyncio
import io
import wave
from dataclasses import dataclass
from typing import Awaitable, Callable, List, Optional

import numpy as np


def pcm_to_wav_bytes(pcm: np.ndarray, sample_rate: int = 16000) -> bytes:
    """Encode 1-D int16 PCM samples into WAV bytes."""
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.astype(np.int16).tobytes())
    return buf.getvalue()


def rms_energy(chunk: np.ndarray) -> float:
    """Compute normalized RMS energy in [0.0, 1.0] for int16 or float32 PCM."""
    if chunk.size == 0:
        return 0.0
    arr = chunk.astype(np.float32)
    if chunk.dtype == np.int16:
        arr /= 32768.0
    return float(np.sqrt(np.mean(arr * arr)))


@dataclass
class VADEvent:
    kind: str  # "speech_start" | "utterance"
    wav_bytes: Optional[bytes] = None
    duration_s: float = 0.0


class EnergyVAD:
    """Simple streaming RMS energy Voice Activity Detector."""

    def __init__(
        self,
        sample_rate: int = 16000,
        energy_threshold: float = 0.02,
        silence_chunks_to_end: int = 8,
        min_speech_chunks: int = 3,
    ) -> None:
        self.sample_rate = sample_rate
        self.energy_threshold = energy_threshold
        self.silence_chunks_to_end = silence_chunks_to_end
        self.min_speech_chunks = min_speech_chunks
        self._in_speech = False
        self._silence_count = 0
        self._speech_chunks: List[np.ndarray] = []

    def feed(self, chunk: np.ndarray) -> List[VADEvent]:
        """Feed one PCM chunk (int16) and return zero or more VAD events."""
        events: List[VADEvent] = []
        energy = rms_energy(chunk)
        is_voice = energy >= self.energy_threshold

        if is_voice:
            self._silence_count = 0
            if not self._in_speech:
                self._in_speech = True
                self._speech_chunks = []
                events.append(VADEvent(kind="speech_start"))
            self._speech_chunks.append(chunk.copy())
        elif self._in_speech:
            self._speech_chunks.append(chunk.copy())
            self._silence_count += 1
            if self._silence_count >= self.silence_chunks_to_end:
                self._in_speech = False
                if len(self._speech_chunks) >= self.min_speech_chunks:
                    pcm = np.concatenate(self._speech_chunks, axis=0)
                    dur = pcm.size / float(self.sample_rate)
                    events.append(
                        VADEvent(
                            kind="utterance",
                            wav_bytes=pcm_to_wav_bytes(pcm, self.sample_rate),
                            duration_s=round(dur, 3),
                        )
                    )
                self._speech_chunks = []
                self._silence_count = 0
        return events

    def reset(self) -> None:
        self._in_speech = False
        self._silence_count = 0
        self._speech_chunks.clear()


async def mic_listen_loop(
    stop_event: asyncio.Event,
    on_speech_start: Optional[Callable[[], None]] = None,
    on_utterance: Optional[Callable[[bytes, float], Awaitable[None]]] = None,
    sample_rate: int = 16000,
    chunk_duration_s: float = 0.08,
    energy_threshold: float = 0.02,
) -> None:
    """Capture live microphone audio via ``sounddevice`` and run EnergyVAD."""
    import sounddevice as sd  # type: ignore

    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[np.ndarray] = asyncio.Queue(maxsize=32)
    vad = EnergyVAD(sample_rate=sample_rate, energy_threshold=energy_threshold)
    blocksize = int(sample_rate * chunk_duration_s)

    def _callback(indata, frames, time_info, status) -> None:
        pcm = (indata[:, 0] * 32767.0).clip(-32768, 32767).astype(np.int16)
        try:
            loop.call_soon_threadsafe(queue.put_nowait, pcm)
        except Exception:
            pass

    with sd.InputStream(
        samplerate=sample_rate,
        channels=1,
        dtype="float32",
        blocksize=blocksize,
        callback=_callback,
    ):
        while not stop_event.is_set():
            try:
                chunk = await asyncio.wait_for(queue.get(), timeout=0.1)
            except asyncio.TimeoutError:
                continue
            for ev in vad.feed(chunk):
                if ev.kind == "speech_start" and on_speech_start is not None:
                    on_speech_start()
                elif ev.kind == "utterance" and ev.wav_bytes and on_utterance is not None:
                    await on_utterance(ev.wav_bytes, ev.duration_s)
