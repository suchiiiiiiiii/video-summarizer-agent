# Signa: Video Intelligence Agent

Signa turns a YouTube link or an uploaded recording into a timestamped transcript, a structured summary, action items, decisions and open questions, and lets you **ask questions that are answered with clickable `[mm:ss]` citations**. It handles English with local Whisper and **Hinglish** (code-mixed Hindi/English) with Sarvam speech-to-text-translate.

![CI](https://github.com/suchiiiiiiiii/video-summarizer-agent/actions/workflows/ci.yml/badge.svg)

## How it works

```mermaid
flowchart LR
    A[YouTube URL / file] --> B[yt-dlp / ffmpeg<br/>16 kHz mono, 10-min chunks]
    B --> C{Language}
    C -->|English| D[Whisper<br/>segment timestamps]
    C -->|Hinglish| E[Sarvam STT-translate<br/>parallel 25 s pieces]
    D & E --> F[Timestamped segments]
    F --> G[Title + map-reduce summary]
    F --> H[Structured extraction<br/>items with timestamps]
    F --> I[Per-video hybrid index<br/>vectors + BM25, RRF]
    I --> J[Q&A with mm:ss citations]
```

| Feature | Detail |
| --- | --- |
| Absolute timestamps | Whisper segment times are shifted by each chunk's offset, so citations point at the right moment in long videos |
| Grounded answers | Answers cite `[mm:ss]`; citations not present in the retrieved context are stripped; links jump to that second on YouTube |
| Hybrid retrieval | Multilingual embeddings in Chroma plus BM25, fused with Reciprocal Rank Fusion |
| Per-video isolation | Each video (YouTube id or file hash) has its own collection, so one video's answers never draw on another |
| Structured extraction | One schema-constrained call returns action items, decisions and open questions, each with its timestamp |
| Caching | The same video is never transcribed twice |
| Safety for a public demo | Upload size cap, per-IP rate limits, expiring sessions, same-origin by default, secrets kept out of the image |

## Run it

```bash
cp .env.example .env              # MISTRAL_API_KEY (+ SARVAM_API_KEY for Hinglish)
pip install -r requirements.txt   # needs ffmpeg, and deno for YouTube downloads
uvicorn api.server:app --reload   # http://localhost:8000
python main.py                    # CLI
pip install -r requirements-test.txt && pytest -q
```

Docker: `docker build -t signa . && docker run -p 7860:7860 --env-file .env signa`

## Roadmap

- Speaker diarization (WhisperX) and per-speaker minutes
- Evaluation set: answer correctness, faithfulness, timestamp accuracy (cited moment within ±15 s)
- Whisper vs Sarvam word-error-rate benchmark on Hinglish audio
- faster-whisper with parallel chunks and live progress
- Slide OCR and keyframe captions for visual questions
- MCP server (`process_video`, `ask_video`)
