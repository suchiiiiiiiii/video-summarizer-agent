import os
from core.llm import get_llm as _get_llm
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.runnables import RunnablePassthrough, RunnableLambda


def get_llm():
    return _get_llm(temperature=0.3)


def split_transcript(transcript: str) -> list:
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=int(os.getenv("SUMMARY_CHUNK_CHARS", "24000")),  # ~25-30 min of speech
        chunk_overlap=300,
    )
    return splitter.split_text(transcript)


MAP_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a summarization expert. Summarize the following transcript excerpt concisely. "
     "The content may be a YouTube video, podcast, tutorial, product review or meeting; adapt the style. "
     "Preserve key facts, names, products and opinions."),
    ("human", "{text}"),
])

FINAL_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are an expert content summarizer. Turn the following transcript (or partial summaries of it) "
     "into one final, well-structured summary.\n\n"
     "Format:\n"
     "- Use ## for main section headings\n"
     "- Use **bold** for product names, key terms and important points\n"
     "- Use bullet points (- ) for lists\n"
     "- Informative and clear; no preamble like 'Here is the summary'\n\n"
     "Adapt the section headings to the content type (video, tutorial, review, meeting)."),
    ("human", "{text}"),
])


def summarize(transcript: str) -> str:
    """One call for short content; parallel map-reduce for long content."""
    llm = get_llm()
    final_chain = FINAL_PROMPT | llm | StrOutputParser()
    chunks = split_transcript(transcript)
    if len(chunks) <= 1:
        return final_chain.invoke({"text": transcript})
    map_chain = MAP_PROMPT | llm | StrOutputParser()
    partials = map_chain.batch([{"text": c} for c in chunks], config={"max_concurrency": 4})
    return final_chain.invoke({"text": "\n\n".join(partials)})


def generate_title(transcript: str) -> str:
    llm = get_llm()

    title_chain = (
        RunnablePassthrough()
        | RunnableLambda(lambda x: {"text": x})
        | ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "Based on the transcript excerpt, generate a short, punchy title "
                    "(maximum 8 words). The content may be a YouTube video, podcast, "
                    "tutorial, review, or meeting. Return ONLY the title — no quotes, "
                    "no punctuation at the end, nothing else.",
                ),
                ("human", "{text}"),
            ]
        )
        | llm
        | StrOutputParser()
    )

    return title_chain.invoke(transcript[:2000])
