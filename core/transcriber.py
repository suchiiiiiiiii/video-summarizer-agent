"""Speech-to-text with absolute timestamps.

english  -> local Whisper (segment-level timestamps)
hinglish -> Sarvam speech-to-text-translate (25 s pieces, timestamp = piece start)
"""
from __future__ import annotations

import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass

import requests
from pydub import AudioSegment

from utils.audio_processor import AudioChunk

SARVAM_PIECE_SECONDS = 25
WHISPER_MODEL = os.getenv("WHISPER_MODEL", "small")
SARVAM_URL = "https://api.sarvam.ai/speech-to-text-translate"
SARVAM_MODEL = os.getenv("SARVAM_STT_MODEL", "saaras:v2.5")

log = logging.getLogger("signa.transcriber")
_model = None
_backend = None  # "faster-whisper" or "openai-whisper"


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


def load_audio_16k(path: str):
    """Read audio with pydub and return 16 kHz mono float32 samples in [-1, 1]."""
    import numpy as np

    audio = AudioSegment.from_file(path).set_channels(1).set_frame_rate(16000).set_sample_width(2)
    return np.frombuffer(audio.raw_data, dtype=np.int16).astype(np.float32) / 32768.0


def _whisper():
    """Prefer faster-whisper (CTranslate2, int8 on CPU); fall back to openai-whisper."""
    global _model, _backend
    if _model is None:
        try:
            from faster_whisper import WhisperModel

            # CPU by default: "auto" picks CUDA when a GPU exists, which fails on machines
            # without the CUDA/cuDNN libraries installed.
            device = os.getenv("WHISPER_DEVICE", "cpu")
            compute = os.getenv("WHISPER_COMPUTE_TYPE", "int8" if device == "cpu" else "float16")
            _model = WhisperModel(WHISPER_MODEL, device=device, compute_type=compute)
            _backend = "faster-whisper"
        except ImportError:
            import whisper

            _model = whisper.load_model(WHISPER_MODEL)
            _backend = "openai-whisper"
        log.info("Loaded %s model '%s'", _backend, WHISPER_MODEL)
    return _model


def transcribe_chunk_whisper(chunk: AudioChunk) -> list[Segment]:
    model = _whisper()
    if _backend == "faster-whisper":
        # vad_filter skips silence; beam_size=1 is greedy decoding, much faster on CPU
        # Pass decoded samples, not a path: faster-whisper's own file decoding goes through
        # PyAV, whose API changes between versions break it.
        audio = load_audio_16k(chunk.path)
        try:
            segs, _info = model.transcribe(audio, beam_size=1, vad_filter=True)
            raw = [{"start": s.start, "end": s.end, "text": s.text} for s in segs]
        except RuntimeError as exc:  # e.g. missing CUDA DLLs when WHISPER_DEVICE=cuda/auto
            log.warning("faster-whisper failed (%s); retrying on CPU", exc)
            from faster_whisper import WhisperModel

            globals()["_model"] = WhisperModel(WHISPER_MODEL, device="cpu", compute_type="int8")
            segs, _info = _model.transcribe(audio, beam_size=1, vad_filter=True)
            raw = [{"start": s.start, "end": s.end, "text": s.text} for s in segs]
    else:
        raw = model.transcribe(chunk.path, task="transcribe", fp16=False).get("segments", [])
    return offset_segments(raw, chunk.offset)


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
        # One local model, chunks in order, with progress so long videos are not a black box.
        parts, t0 = [], time.perf_counter()
        for i, c in enumerate(chunks, 1):
            parts.append(transcribe_chunk_whisper(c))
            log.info("Transcribed chunk %d/%d (%.0fs elapsed)", i, len(chunks), time.perf_counter() - t0)
    return sorted((s for p in parts for s in p), key=lambda s: s.start)


def segments_to_text(segments: list[Segment]) -> str:
    return " ".join(s.text for s in segments)


def segments_to_timed_text(segments: list[Segment]) -> str:
    return "\n".join(f"[{fmt_ts(s.start)}] {s.text}" for s in segments)
