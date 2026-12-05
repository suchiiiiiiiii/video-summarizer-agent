import types

import pytest

import core.transcriber as tr
from core.llm import provider
from utils.audio_processor import AudioChunk


def test_provider_selection(monkeypatch):
    for k in ("LLM_PROVIDER", "MISTRAL_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    with pytest.raises(RuntimeError):
        provider()
    monkeypatch.setenv("GOOGLE_API_KEY", "g")
    assert provider() == "gemini"
    monkeypatch.setenv("MISTRAL_API_KEY", "m")
    assert provider() == "mistral"
    monkeypatch.setenv("LLM_PROVIDER", "Gemini")
    assert provider() == "gemini"


def test_faster_whisper_segments_are_offset(monkeypatch):
    monkeypatch.setattr(tr, "load_audio_16k", lambda path: [0.0])
    seg = types.SimpleNamespace
    fake = types.SimpleNamespace(transcribe=lambda path, **kw: (
        iter([seg(start=1.0, end=2.0, text=" hi"), seg(start=3.0, end=4.0, text=" ")]), None))
    monkeypatch.setattr(tr, "_model", fake)
    monkeypatch.setattr(tr, "_backend", "faster-whisper")
    out = tr.transcribe_chunk_whisper(AudioChunk(path="x.wav", offset=300))
    assert out == [tr.Segment(301.0, 302.0, "hi")]


def test_load_audio_16k_resamples_to_mono_float(tmp_path):
    import math
    import struct
    import wave

    path = tmp_path / "tone.wav"
    with wave.open(str(path), "wb") as w:  # 1 s, 44.1 kHz, stereo
        w.setnchannels(2)
        w.setsampwidth(2)
        w.setframerate(44100)
        frame = lambda i: struct.pack("<hh", *(2 * [int(8000 * math.sin(i / 10))]))  # noqa: E731
        w.writeframes(b"".join(frame(i) for i in range(44100)))
    audio = tr.load_audio_16k(str(path))
    assert audio.dtype.name == "float32"
    assert abs(len(audio) - 16000) <= 2
    assert 0.1 < abs(audio).max() <= 1.0


def test_short_transcript_uses_one_llm_call(monkeypatch):
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    import core.summarizer as sm

    fake = FakeListChatModel(responses=["## Summary\n- one call", "second call"])
    monkeypatch.setattr(sm, "get_llm", lambda: fake)
    assert sm.summarize("short transcript " * 50) == "## Summary\n- one call"
    assert fake.i == 1  # exactly one response consumed


def test_groq_and_ollama_are_selectable(monkeypatch):
    for k in ("LLM_PROVIDER", "MISTRAL_API_KEY", "GOOGLE_API_KEY"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("GROQ_API_KEY", "x")
    assert provider() == "groq"
    monkeypatch.setenv("LLM_PROVIDER", "ollama")
    assert provider() == "ollama"
