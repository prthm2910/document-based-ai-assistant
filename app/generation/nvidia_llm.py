from typing import Generator

import time

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI

from app.config import settings
from app.logging_setup import get_logger

log = get_logger("generation")

# System prompt instructing the LLM to answer with grounded citations
SYSTEM_PROMPT = """You are a precise document Q&A assistant. Answer ONLY using the provided context.

Rules:
1. If the context doesn't contain enough information to answer, say so — never make up information.
2. Use the exact wording from the context when citing specific numbers or facts.
3. When referencing information from the context, cite the source number in brackets like [1], [2], etc.
4. Format your answer in clear paragraphs with proper line breaks."""


class NvidiaLLMProvider:
    """LLM provider using NVIDIA NIM (OpenAI-compatible API).

    Wraps LangChain's ChatOpenAI pointed at NVIDIA's hosted inference endpoint.
    Provides both streaming and non-streaming generation with citation formatting.
    """

    def __init__(self):
        self._llm = ChatOpenAI(
            model=settings.nvidia_model,
            base_url=settings.nvidia_base_url,
            api_key=settings.nvidia_api_key,
            temperature=0.1,
            streaming=True,
        )

    def stream(
        self,
        query: str,
        context_str: str,
        chat_history: list[dict] | None = None,
    ) -> Generator[str, None, None]:
        """Stream answer tokens for a query with given context.

        Args:
            query: The user's question.
            context_str: Formatted context with [1]...[N] citations.
            chat_history: Optional list of {"role": "user"|"assistant", "content": str}.

        Yields:
            Each token of the streaming response.
        """
        prompt = ChatPromptTemplate.from_messages([
            SystemMessage(content=SYSTEM_PROMPT),
            MessagesPlaceholder(variable_name="history"),
            ("human", "Context:\n{context}\n\nQuestion: {query}"),
        ])

        # Build history messages
        history = []
        if chat_history:
            for msg in chat_history[-6:]:  # keep last 6 for context window
                if msg["role"] == "user":
                    history.append(HumanMessage(content=msg["content"]))
                else:
                    history.append(AIMessage(content=msg["content"]))

        chain = prompt | self._llm
        t0 = time.perf_counter()
        token_count = 0
        for chunk in chain.stream({"query": query, "context": context_str, "history": history}):
            if chunk.content:
                token_count += 1
                yield chunk.content
        elapsed = int((time.perf_counter() - t0) * 1000)
        log.debug(
            "LLM generated %d tokens in %dms (%.0f tok/s, context=%d chars, query=%d chars)",
            token_count, elapsed, token_count / (elapsed / 1000) if elapsed > 0 else 0,
            len(context_str), len(query),
        )

    def generate(
        self,
        query: str,
        context_str: str,
        chat_history: list[dict] | None = None,
    ) -> str:
        """Generate a full (non-streaming) answer."""
        return "".join(self.stream(query, context_str, chat_history))
