"""Audio acquisition and chunking.

Every chunk carries its start offset (seconds) so transcript segments can be
mapped back to absolute video timestamps.
"""
from __future__ import annotations

import glob
import hashlib
import os
import re
import tempfile
from dataclasses import dataclass

import yt_dlp
from pydub import AudioSegment

YOUTUBE_ID_RE = re.compile(r"(?:v=|youtu\.be/|shorts/|embed/)([A-Za-z0-9_-]{11})")


@dataclass
class AudioChunk:
    path: str
    offset: float  # seconds from the start of the media


def youtube_id(url: str) -> str | None:
    m = YOUTUBE_ID_RE.search(url or "")
    return m.group(1) if m else None


def source_key(source: str) -> str:
    """Stable key for caching: YouTube video id, or a hash of the file bytes."""
    if source.startswith(("http://", "https://")):
        vid = youtube_id(source)
        return f"yt_{vid}" if vid else "url_" + hashlib.sha256(source.encode()).hexdigest()[:16]
    h = hashlib.sha256()
    with open(source, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return "file_" + h.hexdigest()[:16]


def download_youtube_audio(url: str, workdir: str) -> str:
    opts = {
        "format": "bestaudio/best",
        "outtmpl": os.path.join(workdir, "%(id)s.%(ext)s"),
        "postprocessors": [{"key": "FFmpegExtractAudio", "preferredcodec": "wav"}],
        "quiet": True,
        "noplaylist": True,
    }
    cookies = os.getenv("YTDLP_COOKIES_FILE")  # optional, never committed
    if cookies and os.path.exists(cookies):
        opts["cookiefile"] = cookies
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
    wavs = glob.glob(os.path.join(workdir, f"{info['id']}*.wav"))
    if not wavs:
        raise RuntimeError("Audio download finished but no WAV file was produced")
    return wavs[0]


def convert_to_wav(input_path: str, workdir: str) -> str:
    out = os.path.join(workdir, "input_16k.wav")
    audio = AudioSegment.from_file(input_path).set_channels(1).set_frame_rate(16000)
    audio.export(out, format="wav")
    return out


def chunk_audio(wav_path: str, chunk_minutes: int = 5) -> list[AudioChunk]:
    # 16 kHz mono is what Whisper uses; it also makes chunks ~6x smaller than 48 kHz stereo
    audio = AudioSegment.from_wav(wav_path).set_channels(1).set_frame_rate(16000)
    chunk_ms = chunk_minutes * 60 * 1000
    chunks = []
    for i, start in enumerate(range(0, len(audio), chunk_ms)):
        path = f"{wav_path}_chunk_{i}.wav"
        audio[start : start + chunk_ms].export(path, format="wav")
        chunks.append(AudioChunk(path=path, offset=start / 1000))
    return chunks


def process_input(source: str, workdir: str | None = None) -> list[AudioChunk]:
    workdir = workdir or tempfile.mkdtemp(prefix="signa_")
    if source.startswith(("http://", "https://")):
        wav = download_youtube_audio(source, workdir)
    else:
        wav = convert_to_wav(source, workdir)
    return chunk_audio(wav)
