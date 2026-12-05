"""Pick the chat model from the environment so Signa is not tied to one provider.

LLM_PROVIDER=mistral | gemini | groq | ollama
Default: the first provider whose key is set (MISTRAL_API_KEY, GOOGLE_API_KEY, GROQ_API_KEY).
MISTRAL_MODEL / GEMINI_MODEL / GROQ_MODEL / OLLAMA_MODEL override the model names.
Ollama runs locally (no key, no quota): install it, `ollama pull llama3.1`, set LLM_PROVIDER=ollama.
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
    if os.getenv("GROQ_API_KEY"):
        return "groq"
    raise RuntimeError("Set an LLM key (MISTRAL_API_KEY, GOOGLE_API_KEY, GROQ_API_KEY) or LLM_PROVIDER=ollama in .env")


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
    if name == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(model=os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
                        temperature=temperature, max_retries=2)
    if name == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(model=os.getenv("OLLAMA_MODEL", "llama3.1"), temperature=temperature,
                          base_url=os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))
    raise RuntimeError(f"Unknown LLM_PROVIDER '{name}' (use mistral, gemini, groq or ollama)")


def describe() -> str:
    """Human-readable provider and model, for the UI status line."""
    try:
        name = provider()
    except RuntimeError:
        return "no language model configured"
    model = {
        "gemini": os.getenv("GEMINI_MODEL", "gemini-2.5-flash-lite"),
        "mistral": os.getenv("MISTRAL_MODEL", "mistral-small-latest"),
        "groq": os.getenv("GROQ_MODEL", "openai/gpt-oss-120b"),
        "ollama": os.getenv("OLLAMA_MODEL", "llama3.1"),
    }.get(name, "?")
    return f"{name.capitalize()} {model}"
