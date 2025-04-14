"""
RAG chain using the Anthropic SDK directly with conversation memory.
Supports multi-turn conversations and returns source documents alongside answers.
"""

import os
from dataclasses import dataclass, field

import anthropic

from src.rag.prompts import SYSTEM_PROMPT, CONDENSE_QUESTION_PROMPT
from src.rag.retriever import retrieve, format_context

_client: anthropic.Anthropic | None = None


def _get_client() -> anthropic.Anthropic:
    global _client
    if _client is None:
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY environment variable is not set.")
        _client = anthropic.Anthropic(api_key=api_key)
    return _client


MODEL = os.getenv("CLAUDE_MODEL", "claude-haiku-4-5-20251001")
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "1024"))
TEMPERATURE = float(os.getenv("TEMPERATURE", "0.3"))
TOP_K_CHUNKS = int(os.getenv("TOP_K_CHUNKS", "6"))


@dataclass
class ChatMessage:
    role: str  # "user" | "assistant"
    content: str


@dataclass
class RAGResponse:
    answer: str
    sources: list[dict]
    standalone_query: str


class FootballRAGChain:
    """Stateful RAG chain with conversation memory."""

    def __init__(self) -> None:
        self.history: list[ChatMessage] = []

    def chat(self, user_query: str) -> RAGResponse:
        # Step 1: rewrite question if there is prior history
        standalone_query = self._condense_question(user_query)

        # Step 2: retrieve relevant chunks
        chunks = retrieve(standalone_query, n_results=TOP_K_CHUNKS)
        context = format_context(chunks)

        # Step 3: build messages for the LLM
        system = SYSTEM_PROMPT.format(context=context)
        messages = self._build_messages(user_query)

        # Step 4: call Claude
        response = _get_client().messages.create(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            temperature=TEMPERATURE,
            system=system,
            messages=messages,
        )
        answer = response.content[0].text

        # Step 5: update history
        self.history.append(ChatMessage(role="user", content=user_query))
        self.history.append(ChatMessage(role="assistant", content=answer))

        return RAGResponse(
            answer=answer,
            sources=chunks,
            standalone_query=standalone_query,
        )

    def reset(self) -> None:
        self.history.clear()

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    def _condense_question(self, question: str) -> str:
        """If there's history, ask Claude to rewrite the question as standalone."""
        if not self.history:
            return question

        history_text = "\n".join(
            f"{m.role.capitalize()}: {m.content}" for m in self.history[-6:]
        )
        prompt = CONDENSE_QUESTION_PROMPT.format(
            chat_history=history_text,
            question=question,
        )
        response = _get_client().messages.create(
            model=MODEL,
            max_tokens=200,
            temperature=0.0,
            messages=[{"role": "user", "content": prompt}],
        )
        return response.content[0].text.strip()

    def _build_messages(self, current_question: str) -> list[dict]:
        messages = []
        for msg in self.history[-8:]:  # keep last 4 turns in context
            messages.append({"role": msg.role, "content": msg.content})
        messages.append({"role": "user", "content": current_question})
        return messages
