"""Speech-to-text with absolute timestamps.

english  -> local Whisper (segment-level timestamps)
hinglish -> Sarvam speech-to-text-translate (25 s pieces, timestamp = piece start)
"""
from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass

import requests
from pydub import AudioSegment

from utils.audio_processor import AudioChunk

SARVAM_PIECE_SECONDS = 25
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")
SARVAM_URL = "https://api.sarvam.ai/speech-to-text-translate"
SARVAM_MODEL = os.getenv("SARVAM_STT_MODEL", "saaras:v2.5")

_model = None


@dataclass
class Segment:
    start: float
    end: float
    text: str

    def to_dict(self) -> dict:
        return asdict(self)


def fmt_ts(seconds: float) -> str:
    s = int(seconds)
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m:02d}:{sec:02d}"


def offset_segments(raw: list[dict], offset: float) -> list[Segment]:
    """Shift chunk-relative Whisper segments to absolute media time."""
    return [
        Segment(round(s["start"] + offset, 2), round(s["end"] + offset, 2), s["text"].strip())
        for s in raw
        if s.get("text", "").strip()
    ]


def _whisper():
    global _model
    if _model is None:
        import whisper

        _model = whisper.load_model(WHISPER_MODEL)
    return _model


def transcribe_chunk_whisper(chunk: AudioChunk) -> list[Segment]:
    result = _whisper().transcribe(chunk.path, task="transcribe")
    return offset_segments(result.get("segments", []), chunk.offset)


def _send_to_sarvam(piece_path: str) -> str:
    key = os.getenv("SARVAM_API_KEY")
    if not key:
        raise RuntimeError("SARVAM_API_KEY is not set")
    with open(piece_path, "rb") as f:
        resp = requests.post(
            SARVAM_URL,
            headers={"api-subscription-key": key},
            files={"file": (os.path.basename(piece_path), f, "audio/wav")},
            data={"model": SARVAM_MODEL},
            timeout=120,
        )
    resp.raise_for_status()
    return resp.json().get("transcript", "")


def transcribe_chunk_sarvam(chunk: AudioChunk) -> list[Segment]:
    audio = AudioSegment.from_wav(chunk.path)
    piece_ms = SARVAM_PIECE_SECONDS * 1000
    segments = []
    for i, start in enumerate(range(0, len(audio), piece_ms)):
        piece = audio[start : start + piece_ms]
        path = f"{chunk.path}_sv_{i}.wav"
        piece.export(path, format="wav")
        try:
            text = _send_to_sarvam(path).strip()
        finally:
            if os.path.exists(path):
                os.remove(path)
        if text:
            t0 = chunk.offset + start / 1000
            segments.append(Segment(round(t0, 2), round(t0 + len(piece) / 1000, 2), text))
    return segments


def transcribe_all(chunks: list[AudioChunk], language: str = "english") -> list[Segment]:
    if language.lower() == "hinglish":
        # Network-bound: transcribe chunks concurrently.
        with ThreadPoolExecutor(max_workers=4) as pool:
            parts = list(pool.map(transcribe_chunk_sarvam, chunks))
    else:
        # Local Whisper model is not thread-safe; keep it sequential.
        parts = [transcribe_chunk_whisper(c) for c in chunks]
    return sorted((s for p in parts for s in p), key=lambda s: s.start)


def segments_to_text(segments: list[Segment]) -> str:
    return " ".join(s.text for s in segments)


def segments_to_timed_text(segments: list[Segment]) -> str:
    return "\n".join(f"[{fmt_ts(s.start)}] {s.text}" for s in segments)
