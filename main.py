"""Signa pipeline: media -> timestamped transcript -> summary, insights, hybrid index."""
from __future__ import annotations

import json
import os
import shutil
import tempfile
from concurrent.futures import ThreadPoolExecutor

from dotenv import load_dotenv

load_dotenv()

from core.extractor import extract_insights  # noqa: E402
from core.rag_engine import ask_question  # noqa: E402
from core.summarizer import generate_title, summarize  # noqa: E402
from core.transcriber import Segment, segments_to_text, segments_to_timed_text, transcribe_all  # noqa: E402
from core.vector_store import VideoIndex  # noqa: E402
from utils.audio_processor import process_input, source_key, youtube_id  # noqa: E402

CACHE_DIR = os.getenv("SIGNA_CACHE_DIR", "cache")


def _cache_path(key: str, language: str) -> str:
    return os.path.join(CACHE_DIR, f"{key}_{language}.json")


def run_pipeline(source: str, language: str = "english") -> dict:
    language = language.lower()
    key = source_key(source)
    cached = _cache_path(key, language)

    if os.path.exists(cached):
        with open(cached, encoding="utf-8") as f:
            result = json.load(f)
        segments = [Segment(**s) for s in result["segments"]]
    else:
        seg_cache = os.path.join(CACHE_DIR, f"{key}_{language}_segments.json")
        if os.path.exists(seg_cache):  # transcribed before, but a later step failed
            with open(seg_cache, encoding="utf-8") as f:
                segments = [Segment(**x) for x in json.load(f)]
        else:
            workdir = tempfile.mkdtemp(prefix="signa_")
            try:
                segments = transcribe_all(process_input(source, workdir), language)
            finally:
                shutil.rmtree(workdir, ignore_errors=True)
            if not segments:
                raise ValueError("No speech was detected in this media.")
            # Save now, so an LLM failure below never costs another transcription.
            os.makedirs(CACHE_DIR, exist_ok=True)
            with open(seg_cache, "w", encoding="utf-8") as f:
                json.dump([x.to_dict() for x in segments], f, ensure_ascii=False)

        transcript = segments_to_text(segments)
        timed = segments_to_timed_text(segments)
        # Title, summary and insights are independent LLM calls: run them together.
        with ThreadPoolExecutor(max_workers=3) as pool:
            title_f = pool.submit(generate_title, transcript)
            summary_f = pool.submit(summarize, transcript)
            insights_f = pool.submit(extract_insights, timed)
            insights = insights_f.result()
            result = {
                "key": key,
                "youtube_id": youtube_id(source) if source.startswith("http") else None,
                "title": title_f.result(),
                "summary": summary_f.result(),
                "transcript": transcript,
                "segments": [s.to_dict() for s in segments],
                **insights,
            }
        os.makedirs(CACHE_DIR, exist_ok=True)
        with open(cached, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False)

    result["index"] = VideoIndex.build(f"{key}_{language}", segments)
    return result


if __name__ == "__main__":
    src = input("YouTube URL or local file path: ").strip()
    lang = input("Language (english/hinglish): ").strip() or "english"
    out = run_pipeline(src, lang)
    print(f"\n{out['title']}\n\n{out['summary']}\n")
    for name in ("action_items", "key_decisions", "open_questions"):
        print(name.replace("_", " ").title())
        for item in out[name]:
            print(f"  [{item['timestamp']}] {item['text']}")
    while (q := input("\nAsk (or 'exit'): ").strip()).lower() not in {"exit", "quit", "q"}:
        ans = ask_question(out["index"], q)
        print(ans["answer"])
