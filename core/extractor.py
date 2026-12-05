"""One structured-output call for action items, decisions and open questions.

Every item carries the timestamp where it was said, so the UI can link to it.
"""
from __future__ import annotations

import logging
import os

from langchain_core.prompts import ChatPromptTemplate
from langchain_mistralai import ChatMistralAI
from pydantic import BaseModel, Field

log = logging.getLogger(__name__)
MAX_CHARS = int(os.getenv("EXTRACT_MAX_CHARS", "120000"))


class Item(BaseModel):
    text: str = Field(description="The item, one short sentence")
    timestamp: str = Field(description="mm:ss (or h:mm:ss) of the transcript line it comes from")


class Insights(BaseModel):
    action_items: list[Item] = Field(default_factory=list, description="Tasks, recommendations, calls to action")
    key_decisions: list[Item] = Field(default_factory=list, description="Decisions, verdicts, conclusions")
    open_questions: list[Item] = Field(default_factory=list, description="Unresolved questions or follow-ups")


PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You analyse transcripts of any spoken content (meetings, tutorials, reviews, podcasts). "
     "Each line starts with its timestamp. Extract action items, key decisions and open questions. "
     "Use the timestamp of the line where each item is stated. Return empty lists when there are none. "
     "Never invent items that are not in the transcript."),
    ("human", "{transcript}"),
])


def extract_insights(timed_transcript: str) -> dict:
    llm = ChatMistralAI(model=os.getenv("MISTRAL_MODEL", "mistral-small-latest"), temperature=0)
    chain = PROMPT | llm.with_structured_output(Insights)
    try:
        result: Insights = chain.invoke({"transcript": timed_transcript[:MAX_CHARS]})
        return result.model_dump()
    except Exception as exc:  # keep the pipeline alive; surface an empty result
        log.warning("structured extraction failed: %s", exc)
        return Insights().model_dump()
