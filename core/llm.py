"""Pick the chat model from the environment so Signa is not tied to one provider.

LLM_PROVIDER=mistral | gemini   (default: mistral if MISTRAL_API_KEY is set, else gemini)
MISTRAL_MODEL / GEMINI_MODEL override the model names.
"""
from __future__ import annotations

import os


def provider() -> str:
    explicit = os.getenv("LLM_PROVIDER", "").strip().lower()
    if explicit:
        return explicit
    if os.getenv("MISTRAL_API_KEY"):
        return "mistral"
    if os.getenv("GOOGLE_API_KEY"):
        return "gemini"
    raise RuntimeError("Set MISTRAL_API_KEY or GOOGLE_API_KEY (or LLM_PROVIDER) in .env")


def get_llm(temperature: float = 0.0):
    name = provider()
    if name == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(model=os.getenv("GEMINI_MODEL", "gemini-2.5-flash-lite"),
                                      temperature=temperature, max_retries=2)
    if name == "mistral":
        from langchain_mistralai import ChatMistralAI

        return ChatMistralAI(model=os.getenv("MISTRAL_MODEL", "mistral-small-latest"),
                             temperature=temperature, max_retries=2)
    raise RuntimeError(f"Unknown LLM_PROVIDER '{name}' (use mistral or gemini)")
