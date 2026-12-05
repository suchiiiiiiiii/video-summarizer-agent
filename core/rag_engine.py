"""Grounded Q&A over one video with [mm:ss] citations."""
from __future__ import annotations

import os
import re

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_mistralai import ChatMistralAI

from core.transcriber import fmt_ts
from core.vector_store import VideoIndex

CITE_RE = re.compile(r"\[(\d{1,2}:\d{2}(?::\d{2})?)\]")

PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You answer questions about a video using ONLY the transcript excerpts below. "
     "Each excerpt starts with its timestamp in [mm:ss].\n"
     "Rules:\n"
     "- Cite the timestamp of every excerpt you use, e.g. [04:12]. Only cite timestamps that appear below.\n"
     "- If the excerpts do not contain the answer, say you could not find it in the video.\n"
     "- Be concise.\n\nExcerpts:\n{context}"),
    ("human", "{question}"),
])


def get_llm():
    return ChatMistralAI(model=os.getenv("MISTRAL_MODEL", "mistral-small-latest"), temperature=0)


def format_context(windows: list[dict]) -> str:
    return "\n\n".join(f"[{fmt_ts(w['start'])}] {w['text']}" for w in windows)


def keep_valid_citations(answer: str, windows: list[dict]) -> str:
    """Drop any [mm:ss] the model cited that was not in the retrieved context."""
    allowed = {fmt_ts(w["start"]) for w in windows}
    return CITE_RE.sub(lambda m: m.group(0) if m.group(1) in allowed else "", answer)


def ask_question(index: VideoIndex, question: str) -> dict:
    windows = index.retrieve(question)
    if not windows:
        return {"answer": "I could not find this in the video.", "sources": []}
    chain = PROMPT | get_llm() | StrOutputParser()
    answer = chain.invoke({"context": format_context(windows), "question": question})
    return {
        "answer": keep_valid_citations(answer, windows),
        "sources": [{"start": w["start"], "end": w["end"], "text": w["text"][:240]} for w in windows],
    }
