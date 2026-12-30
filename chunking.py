"""Split the cleaned document into retrieval chunks.

Why section-aware chunking, and not a fixed-size splitter?

This corpus is a short store guide made of small, self-contained sections
("Opening Hours", "Returns and Exchanges", "Delivery and Click and Collect").
A customer question almost always belongs to exactly one section, and the
answer is two or three sentences long. Two things follow:

1. Cutting every 900 characters regardless of meaning splits a section in the
   middle, so the sentence with the answer can land in a chunk that has lost
   the section heading. The embedding for "What time do you close on Friday?"
   then competes against chunks that talk about closing in other contexts.
2. Keeping whole sections keeps the heading attached to its facts, so the
   heading words themselves help the embedding match ("opening hours" in the
   question, "Opening Hours" in the chunk).

So: split on section headings first, and only fall back to a sliding window
inside a section that is too long for one chunk. The window is sentence-aware
(never cuts mid-sentence), uses a small overlap so an answer that straddles a
boundary survives, and every chunk carries its section title and page.

``python chunking.py --compare`` builds a second index from a naive fixed-size
splitter and prints both retrieval results side by side.
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass, field

import config
from ingestion import Document, is_heading

SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")
PREAMBLE_TITLE = "Store Information Guide"


@dataclass
class Chunk:
    """A retrievable unit of text plus the metadata used for citations."""

    chunk_id: str
    section: str
    page: int
    text: str
    pages: list[int] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "section": self.section,
            "page": self.page,
            "pages": self.pages,
            "text": self.text,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Chunk":
        return cls(
            chunk_id=data["chunk_id"],
            section=data["section"],
            page=data["page"],
            text=data["text"],
            pages=list(data.get("pages", [data["page"]])),
        )


@dataclass
class Section:
    title: str
    lines: list[tuple[str, int]]  # (line text, page)

    @property
    def body(self) -> str:
        return " ".join(text for text, _ in self.lines).strip()

    @property
    def pages(self) -> list[int]:
        seen: list[int] = []
        for _, page in self.lines:
            if page not in seen:
                seen.append(page)
        return seen


def split_sections(document: Document) -> list[Section]:
    """Group the cleaned lines into sections, one per heading."""
    sections: list[Section] = []
    current = Section(title=PREAMBLE_TITLE, lines=[])

    for index, line in enumerate(document.lines):
        next_text = document.lines[index + 1].text if index + 1 < len(document.lines) else None
        if is_heading(line.text, next_text):
            if current.lines:
                sections.append(current)
            current = Section(title=line.text, lines=[])
            continue
        current.lines.append((line.text, line.page))

    if current.lines:
        sections.append(current)
    return sections


def _hard_split(text: str, max_chars: int) -> list[str]:
    """Last resort for a single sentence longer than the chunk size."""
    return [text[i : i + max_chars] for i in range(0, len(text), max_chars)]


def _pack_sentences(sentences: list[str], max_chars: int, overlap_chars: int) -> list[str]:
    """Greedily pack sentences into windows of at most ``max_chars``."""
    windows: list[str] = []
    current: list[str] = []

    def size(parts: list[str]) -> int:
        return len(" ".join(parts))

    for sentence in sentences:
        if size(current + [sentence]) <= max_chars or not current:
            current.append(sentence)
            continue
        windows.append(" ".join(current))
        # Start the next window with the tail of the previous one so an answer
        # that straddles the boundary is still retrievable.
        tail: list[str] = []
        for previous in reversed(current):
            if len(" ".join([previous] + tail)) > overlap_chars:
                break
            tail.insert(0, previous)
        current = tail + [sentence]

    if current:
        windows.append(" ".join(current))
    return windows


def chunk_document(
    document: Document,
    max_chars: int | None = None,
    overlap_chars: int | None = None,
) -> list[Chunk]:
    """Turn a cleaned document into section-aware chunks."""
    max_chars = max_chars or config.CHUNK_MAX_CHARS
    overlap_chars = overlap_chars or config.CHUNK_OVERLAP_CHARS

    chunks: list[Chunk] = []
    for section in split_sections(document):
        body = section.body
        if not body:
            continue
        pieces: list[str] = []
        if len(body) <= max_chars:
            pieces = [body]
        else:
            sentences: list[str] = []
            for sentence in SENTENCE_SPLIT.split(body):
                sentence = sentence.strip()
                if not sentence:
                    continue
                sentences.extend(_hard_split(sentence, max_chars) if len(sentence) > max_chars else [sentence])
            pieces = _pack_sentences(sentences, max_chars, overlap_chars)

        for number, piece in enumerate(pieces, start=1):
            slug = re.sub(r"[^a-z0-9]+", "-", section.title.lower()).strip("-")
            chunk_id = f"{slug}-{number:02d}"
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    section=section.title,
                    page=section.pages[0],
                    pages=section.pages,
                    # The heading is part of the embedded text on purpose: it is
                    # what lets "opening hours" in a question match this chunk.
                    text=f"{section.title}\n{piece}",
                )
            )
    return chunks


def naive_fixed_chunks(text: str, max_chars: int = 900, overlap_chars: int = 150) -> list[Chunk]:
    """The dumb baseline: fixed character windows, no sections, no metadata."""
    chunks: list[Chunk] = []
    step = max(1, max_chars - overlap_chars)
    for number, start in enumerate(range(0, max(len(text), 1), step), start=1):
        piece = text[start : start + max_chars].strip()
        if not piece:
            continue
        chunks.append(
            Chunk(
                chunk_id=f"naive-{number:02d}",
                section="(no section)",
                page=0,
                pages=[],
                text=piece,
            )
        )
    return chunks


def compare(show: int = 5) -> None:
    """Retrieve the eval questions from both chunkings and print the difference."""
    from ingestion import load_document
    from eval_set import ALL_QUESTIONS
    from vectorstore import VectorStore

    document = load_document()
    smart = chunk_document(document)
    naive = naive_fixed_chunks(document.text)

    print(f"Section-aware chunks: {len(smart)}  |  naive fixed-size chunks: {len(naive)}\n")

    smart_store = VectorStore().build(smart)
    naive_store = VectorStore().build(naive)

    smart_hits = naive_hits = 0
    print(f"{'question':<52} {'section-aware':<26} {'naive fixed-size':<26}")
    print("-" * 108)
    for item in ALL_QUESTIONS:
        if item.kind != "answerable":
            continue
        a = smart_store.query(item.question, top_k=1)[0]
        b = naive_store.query(item.question, top_k=1)[0]
        a_ok = any(key.lower() in a.chunk.text.lower() for key in item.keywords)
        b_ok = any(key.lower() in b.chunk.text.lower() for key in item.keywords)
        smart_hits += a_ok
        naive_hits += b_ok
        print(
            f"{item.question[:50]:<52} "
            f"{('HIT  ' if a_ok else 'miss ') + a.chunk.section[:16]:<26} "
            f"{('HIT  ' if b_ok else 'miss ') + b.chunk.chunk_id:<26}"
        )
    print("-" * 108)
    total = sum(1 for item in ALL_QUESTIONS if item.kind == "answerable")
    print(f"Top-1 answer keyword found: section-aware {smart_hits}/{total}, naive {naive_hits}/{total}")

    if show:
        print("\nExample: what the naive splitter returns for the Friday closing time")
        hit = naive_store.query("What time does the store close on Friday?", top_k=1)[0]
        print(f"  score {hit.score:.3f} | {hit.chunk.chunk_id}")
        print("  " + hit.chunk.text[:300].replace("\n", " ") + " ...")
        hit = smart_store.query("What time does the store close on Friday?", top_k=1)[0]
        print(f"\n  section-aware: score {hit.score:.3f} | {hit.chunk.section} p.{hit.chunk.page}")
        print("  " + hit.chunk.text[:300].replace("\n", " ") + " ...")


def main() -> None:
    parser = argparse.ArgumentParser(description="Chunk the cleaned document.")
    parser.add_argument("--compare", action="store_true", help="Compare with a naive splitter")
    parser.add_argument("--max-chars", type=int, default=config.CHUNK_MAX_CHARS)
    parser.add_argument("--overlap", type=int, default=config.CHUNK_OVERLAP_CHARS)
    args = parser.parse_args()

    if args.compare:
        compare()
        return

    from ingestion import load_document

    document = load_document()
    chunks = chunk_document(document, args.max_chars, args.overlap)
    print(f"{len(chunks)} chunks (max {args.max_chars} chars, {args.overlap} char overlap)\n")
    for chunk in chunks:
        print(f"[{chunk.chunk_id}] {chunk.section} (p.{chunk.page}) - {len(chunk.text)} chars")
        print("    " + chunk.text[:160].replace("\n", " ") + (" ..." if len(chunk.text) > 160 else ""))


if __name__ == "__main__":
    main()
