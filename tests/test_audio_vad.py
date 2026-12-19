"""Offline unit tests for EnergyVAD and WAV encoding."""

import io
import wave

import numpy as np

from src.perception.audio_input import EnergyVAD, pcm_to_wav_bytes, rms_energy


def test_pcm_to_wav_bytes_roundtrip():
    pcm = np.zeros(1600, dtype=np.int16)
    data = pcm_to_wav_bytes(pcm, sample_rate=16000)
    with wave.open(io.BytesIO(data), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getframerate() == 16000
        assert wf.getnframes() == 1600


def test_energy_vad_detects_barge_in_and_utterance():
    vad = EnergyVAD(
        sample_rate=16000,
        energy_threshold=0.05,
        silence_chunks_to_end=2,
        min_speech_chunks=2,
        start_confirm_chunks=1,
    )
    silence = np.zeros(160, dtype=np.int16)
    loud = np.full(160, 12000, dtype=np.int16)

    assert rms_energy(silence) == 0.0
    assert vad.feed(silence) == []

    # Speech starts immediately -> emits barge-in event
    ev1 = vad.feed(loud)
    assert [e.kind for e in ev1] == ["speech_start"]
    assert vad.feed(loud) == []

    # Trailing silence closes utterance
    assert vad.feed(silence) == []
    ev_end = vad.feed(silence)
    assert len(ev_end) == 1
    assert ev_end[0].kind == "utterance"
    assert ev_end[0].wav_bytes is not None
    assert ev_end[0].duration_s > 0
