"""Retrieve, then generate a grounded answer with Groq.

The rule for this project: the model may only use the retrieved chunks. If
retrieval finds nothing relevant - or the model cannot find the answer in the
context it was given - the answer is "I don't have that information in the
store guide." No guessing, no general knowledge, no invented prices.

Two guards, because a prompt alone is not a guarantee:

1. A relevance floor. If the best chunk scores below ``MIN_RELEVANCE_SCORE``
   the pipeline refuses before spending a token on the model.
2. A strict prompt plus a check on the reply, so a model that starts
   apologising instead of answering is reported as a refusal rather than as an
   answer.

Command line:

    python rag.py "What time do you close on Friday?"
    python rag.py "Do you sell bikes?" --top-k 3 --show-context
"""

from __future__ import annotations

import argparse
import re

import config
from vectorstore import SearchHit, VectorStore

NO_ANSWER = "I don't have that information in the store guide."

SYSTEM_PROMPT = """You are the customer service assistant for Stride Sportswear, a sportswear store.

Answer only from the CONTEXT provided in the user message. Follow these rules:
- Use only facts written in the CONTEXT. Never use outside knowledge, guesses or assumptions.
- If the CONTEXT does not contain the answer, reply exactly: "I don't have that information in the store guide."
- Never invent prices, opening hours, addresses, policies or product names.
- Keep the answer to one to three short sentences. No preamble, no repeating the question, no filler.
- Copy numbers, prices, times, addresses and product names exactly as they appear in the CONTEXT.
- Do not mention "the context", "the document" or "the sources". Answer as the store would answer a customer."""

REFUSAL_MARKERS = (
    "i don't have that information",
    "i do not have that information",
    "not in the store guide",
    "no information about",
    "the context does not",
    "not mentioned in",
)


class RagError(RuntimeError):
    """A generation problem with a message the user can act on."""


class Answer:
    """The result of one question: the text, its sources and how it was reached."""

    def __init__(
        self,
        answer: str,
        sources: list[SearchHit],
        refused: bool,
        top_score: float,
        model: str = "",
    ) -> None:
        self.answer = answer
        self.sources = sources
        self.refused = refused
        self.top_score = top_score
        self.model = model

    def to_dict(self) -> dict:
        return {
            "answer": self.answer,
            "refused": self.refused,
            "top_score": round(self.top_score, 4),
            "model": self.model,
            "sources": [hit.to_dict() for hit in self.sources],
        }

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"Answer(answer={self.answer!r}, refused={self.refused}, top_score={self.top_score:.3f})"


def build_context(hits: list[SearchHit]) -> str:
    blocks = []
    for number, hit in enumerate(hits, start=1):
        blocks.append(
            f"[{number}] {hit.chunk.section} (page {hit.chunk.page})\n{hit.chunk.text}"
        )
    return "\n\n".join(blocks)


def build_messages(question: str, hits: list[SearchHit]) -> list[dict]:
    user_prompt = (
        f"CONTEXT:\n{build_context(hits)}\n\n"
        f"QUESTION: {question}\n\n"
        "Answer using only the CONTEXT above. If the answer is not there, say you "
        "don't have that information."
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]


NUMBER_PATTERN = re.compile(r"\d[\d,]*(?:\.\d+)?")


def _numbers(text: str) -> set[str]:
    """Digit strings with thousands separators and trailing zeros normalised."""
    found = set()
    for raw in NUMBER_PATTERN.findall(text):
        value = raw.replace(",", "").rstrip(".")
        if value.endswith(".0"):
            value = value[:-2]
        found.add(value)
    return found


def unsupported_numbers(answer: str, context: str) -> list[str]:
    """Numbers in the answer that never appear in the retrieved context.

    The prompt forbids inventing facts, but a model can still slip a price into
    a sentence that sounds right. Any number that is not in the context is
    treated as a hallucination and the answer is refused.
    """
    context_numbers = _numbers(context)
    return sorted(number for number in _numbers(answer) if number not in context_numbers)


def looks_like_refusal(text: str) -> bool:
    lowered = text.lower()
    return any(marker in lowered for marker in REFUSAL_MARKERS)


class RagPipeline:
    """Retrieval + generation, sharing one vector store and one Groq client."""

    def __init__(
        self,
        store: VectorStore,
        top_k: int | None = None,
        min_score: float | None = None,
        model: str | None = None,
    ) -> None:
        self.store = store
        self.top_k = top_k or config.TOP_K
        self.min_score = config.MIN_RELEVANCE_SCORE if min_score is None else min_score
        self.model = model or config.GROQ_MODEL
        self._client = None

    @classmethod
    def from_disk(cls, **kwargs) -> "RagPipeline":
        return cls(VectorStore.load(), **kwargs)

    # --- generation --------------------------------------------------------
    def _groq_client(self):
        if self._client is None:
            try:
                from groq import Groq
            except ImportError as exc:  # pragma: no cover - install problem
                raise RagError("The groq package is not installed. Run: pip install -r requirements.txt") from exc
            self._client = Groq(api_key=config.get_groq_api_key())
        return self._client

    def _complete(self, messages: list[dict], with_reasoning_options: bool = True):
        client = self._groq_client()
        kwargs = {
            "model": self.model,
            "messages": messages,
            "temperature": config.TEMPERATURE,
            "max_completion_tokens": config.MAX_ANSWER_TOKENS,
        }
        if with_reasoning_options:
            # gpt-oss models support these; asking for a short answer keeps the
            # latency and the token bill down.
            kwargs["reasoning_effort"] = "low"
            kwargs["reasoning_format"] = "hidden"
        return client.chat.completions.create(**kwargs)

    def _generate(self, messages: list[dict]) -> str:
        import groq

        try:
            completion = self._complete(messages)
        except groq.BadRequestError as exc:
            # An older or newer API surface that does not accept the reasoning
            # options: retry once without them rather than failing the request.
            if "reasoning" in str(exc).lower():
                completion = self._complete(messages, with_reasoning_options=False)
            else:
                raise RagError(f"Groq rejected the request: {exc}") from exc
        except groq.AuthenticationError as exc:
            raise RagError(
                "Groq rejected the API key. Check the GROQ_API_KEY line in your .env file "
                "(create a free key at https://console.groq.com/keys)."
            ) from exc
        except groq.RateLimitError as exc:
            raise RagError(
                "Groq rate limit reached. Wait a few seconds and try again, or check your "
                "plan's limits at https://console.groq.com/settings/limits."
            ) from exc
        except groq.APIConnectionError as exc:
            raise RagError(f"Could not reach Groq. Check your internet connection. ({exc})") from exc
        except groq.APIStatusError as exc:
            raise RagError(f"Groq returned an error: {exc}") from exc

        message = completion.choices[0].message
        content = (message.content or "").strip()
        if not content:
            reasoning = getattr(message, "reasoning", None)
            if reasoning:
                raise RagError(
                    "The model spent its whole token budget on reasoning and returned no answer. "
                    "Try a shorter question or raise MAX_ANSWER_TOKENS in .env."
                )
            raise RagError("Groq returned an empty answer. Try again.")
        return content

    # --- public API --------------------------------------------------------
    def retrieve(self, question: str, top_k: int | None = None) -> list[SearchHit]:
        return self.store.query(question, top_k=top_k or self.top_k)

    def answer(self, question: str, top_k: int | None = None) -> Answer:
        question = (question or "").strip()
        if not question:
            raise ValueError("The question is empty.")

        hits = self.retrieve(question, top_k=top_k)
        best = hits[0].score if hits else 0.0

        if not hits or best < self.min_score:
            # Nothing in the guide is close enough: refuse instead of guessing.
            return Answer(answer=NO_ANSWER, sources=[], refused=True, top_score=best)

        text = self._generate(build_messages(question, hits))

        # Guard 2: every number in the answer must exist in the context.
        invented = unsupported_numbers(text, build_context(hits))
        if invented:
            return Answer(answer=NO_ANSWER, sources=[], refused=True, top_score=best)

        refused = looks_like_refusal(text)
        if refused and text.strip() != NO_ANSWER:
            text = NO_ANSWER
        return Answer(
            answer=text,
            sources=[] if refused else hits,
            refused=refused,
            top_score=best,
            model=self.model,
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Ask the store guide a question.")
    parser.add_argument("question", nargs="+", help="The question to ask")
    parser.add_argument("--top-k", type=int, default=config.TOP_K)
    parser.add_argument("--show-context", action="store_true", help="Print the retrieved chunks")
    args = parser.parse_args()

    question = " ".join(args.question)
    pipeline = RagPipeline.from_disk()
    hits = pipeline.retrieve(question, top_k=args.top_k)

    print(f"Question: {question}\n")
    for rank, hit in enumerate(hits, start=1):
        print(f"  {rank}. {hit.score:.3f}  {hit.chunk.section} (p.{hit.chunk.page})  [{hit.chunk.chunk_id}]")
    if args.show_context:
        print("\n--- retrieved context ---")
        print(build_context(hits))

    try:
        result = pipeline.answer(question, top_k=args.top_k)
    except config.MissingAPIKeyError as exc:
        print(f"\n{exc}")
        print("\nRetrieval works without a key; only the generated answer needs one.")
        return
    except RagError as exc:
        print(f"\nGeneration failed: {exc}")
        return

    print(f"\nAnswer: {result.answer}")
    if result.sources:
        print("\nSources:")
        for hit in result.sources:
            print(f"  - {hit.chunk.section} (p.{hit.chunk.page}), similarity {hit.score:.3f}")


if __name__ == "__main__":
    main()
