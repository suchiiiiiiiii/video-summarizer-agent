"""Per-video hybrid index: Chroma vectors + BM25, fused with Reciprocal Rank Fusion.

Each video gets its own collection, so questions about one video can never
retrieve chunks from another video or another user's upload.
"""
from __future__ import annotations

import os
import re
from functools import lru_cache

from langchain_chroma import Chroma
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from core.transcriber import Segment

CHROMA_DIR = os.getenv("CHROMA_DIR", "vector_db")
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL", "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
)
_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


@lru_cache(maxsize=1)
def get_embeddings():
    from langchain_huggingface import HuggingFaceEmbeddings

    return HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL, model_kwargs={"device": "cpu"})


def build_windows(segments: list[Segment], max_chars: int = 600) -> list[dict]:
    """Group consecutive segments into retrieval windows that keep start/end times."""
    windows, cur = [], []
    for seg in segments:
        if cur and sum(len(s.text) + 1 for s in cur) + len(seg.text) > max_chars:
            windows.append(_window(cur))
            cur = cur[-1:]  # one-segment overlap keeps context across the boundary
        cur.append(seg)
    if cur:
        windows.append(_window(cur))
    return windows


def _window(segs: list[Segment]) -> dict:
    return {"start": segs[0].start, "end": segs[-1].end, "text": " ".join(s.text for s in segs)}


def tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


def rrf(rankings: list[list[int]], k: int = 60) -> list[int]:
    """Reciprocal Rank Fusion over lists of document indices (best first)."""
    scores: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking):
            scores[idx] = scores.get(idx, 0.0) + 1.0 / (k + rank + 1)
    return sorted(scores, key=lambda i: -scores[i])


class VideoIndex:
    def __init__(self, key: str, windows: list[dict], store: Chroma):
        self.key = key
        self.windows = windows
        self.store = store
        self.bm25 = BM25Okapi([tokenize(w["text"]) for w in windows]) if windows else None

    @classmethod
    def build(cls, key: str, segments: list[Segment]) -> "VideoIndex":
        windows = build_windows(segments)
        store = Chroma(
            collection_name=f"signa_{key}",
            embedding_function=get_embeddings(),
            persist_directory=CHROMA_DIR,
        )
        if store._collection.count() == 0 and windows:
            store.add_documents(
                [Document(page_content=w["text"], metadata={"i": i, "start": w["start"], "end": w["end"]})
                 for i, w in enumerate(windows)],
                ids=[f"{key}-{i}" for i in range(len(windows))],
            )
        return cls(key, windows, store)

    def retrieve(self, question: str, k: int = 6, pool: int = 20) -> list[dict]:
        if not self.windows:
            return []
        vec = [d.metadata["i"] for d in self.store.similarity_search(question, k=min(pool, len(self.windows)))]
        scores = self.bm25.get_scores(tokenize(question))
        lex = sorted(range(len(self.windows)), key=lambda i: -scores[i])[:pool]
        fused = rrf([vec, lex])[:k]
        return sorted((self.windows[i] for i in fused), key=lambda w: w["start"])

    def delete(self) -> None:
        self.store.delete_collection()
