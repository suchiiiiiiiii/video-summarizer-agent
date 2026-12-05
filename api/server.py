"""FastAPI backend for SIGNA."""
from __future__ import annotations

import asyncio
import os
import sys
import tempfile
import uuid
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, PROJECT_ROOT)

import logging  # noqa: E402

from dotenv import load_dotenv  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s", datefmt="%H:%M:%S")
for noisy in ("httpx", "huggingface_hub", "urllib3"):
    logging.getLogger(noisy).setLevel(logging.WARNING)
log = logging.getLogger("signa.api")

load_dotenv(os.path.join(PROJECT_ROOT, ".env"))

from core.rag_engine import ask_question  # noqa: E402
from core.sessions import RateLimiter, SessionStore  # noqa: E402
from main import run_pipeline  # noqa: E402

MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "200"))
ALLOWED_ORIGINS = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "").split(",") if o.strip()]

sessions = SessionStore(ttl_seconds=int(os.getenv("SESSION_TTL_SECONDS", "3600")))
process_limiter = RateLimiter(limit=int(os.getenv("PROCESS_PER_HOUR", "5")), window=3600)
ask_limiter = RateLimiter(limit=int(os.getenv("ASK_PER_MINUTE", "20")), window=60)

app = FastAPI(title="SIGNA - Video Intelligence Agent", version="2.0.0")
if ALLOWED_ORIGINS:  # same-origin by default; only open CORS when configured
    app.add_middleware(CORSMiddleware, allow_origins=ALLOWED_ORIGINS, allow_methods=["GET", "POST"],
                       allow_headers=["Content-Type"])

STATIC_DIR = os.path.join(PROJECT_ROOT, "static")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


def client_ip(request: Request) -> str:
    fwd = request.headers.get("x-forwarded-for")
    return fwd.split(",")[0].strip() if fwd else (request.client.host if request.client else "unknown")


@app.get("/")
async def root():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))


def save_upload(file: UploadFile) -> str:
    suffix = os.path.splitext(file.filename or "")[-1][:10] or ".bin"
    limit = MAX_UPLOAD_MB * 1024 * 1024
    written = 0
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        while block := file.file.read(1 << 20):
            written += len(block)
            if written > limit:
                tmp.close()
                os.remove(tmp.name)
                raise HTTPException(413, f"File is larger than {MAX_UPLOAD_MB} MB.")
            tmp.write(block)
        return tmp.name


@app.post("/api/process")
async def process(
    request: Request,
    url: Optional[str] = Form(None),
    language: str = Form("english"),
    file: Optional[UploadFile] = File(None),
):
    if not url and not file:
        raise HTTPException(400, "Provide either a YouTube URL or an audio/video file.")
    if language.lower() not in {"english", "hinglish"}:
        raise HTTPException(400, "language must be 'english' or 'hinglish'.")
    if url and not url.startswith(("http://", "https://")):
        raise HTTPException(400, "URL must start with http:// or https://")
    if not process_limiter.allow(client_ip(request)):
        raise HTTPException(429, "Too many videos from this address. Try again later.")

    tmp_path = save_upload(file) if file else None
    try:
        result = await asyncio.to_thread(run_pipeline, tmp_path or url, language)
    except HTTPException:
        raise
    except Exception as e:
        log.exception("Pipeline failed for %s", url or (file.filename if file else "?"))
        raise HTTPException(500, f"Pipeline error: {type(e).__name__}: {e}")
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)

    session_id = str(uuid.uuid4())
    sessions.put(session_id, result.pop("index"))
    return {"session_id": session_id, **result}


class AskRequest(BaseModel):
    session_id: str
    question: str = Field(min_length=1, max_length=1000)


@app.post("/api/ask")
async def ask(req: AskRequest, request: Request):
    if not ask_limiter.allow(client_ip(request)):
        raise HTTPException(429, "Too many questions. Slow down a little.")
    index = sessions.get(req.session_id)
    if index is None:
        raise HTTPException(404, "Session expired or not found. Please process the video again.")
    try:
        return await asyncio.to_thread(ask_question, index, req.question)
    except Exception as e:
        log.exception("Q&A failed")
        raise HTTPException(500, f"RAG error: {type(e).__name__}: {e}")


@app.get("/api/health")
async def health():
    from core.llm import describe
    from core.transcriber import WHISPER_MODEL

    return {"status": "ok", "sessions": len(sessions), "whisper": WHISPER_MODEL, "llm": describe()}
