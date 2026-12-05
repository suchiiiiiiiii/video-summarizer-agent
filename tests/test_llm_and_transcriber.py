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
    seg = types.SimpleNamespace
    fake = types.SimpleNamespace(transcribe=lambda path, **kw: (
        iter([seg(start=1.0, end=2.0, text=" hi"), seg(start=3.0, end=4.0, text=" ")]), None))
    monkeypatch.setattr(tr, "_model", fake)
    monkeypatch.setattr(tr, "_backend", "faster-whisper")
    out = tr.transcribe_chunk_whisper(AudioChunk(path="x.wav", offset=300))
    assert out == [tr.Segment(301.0, 302.0, "hi")]
