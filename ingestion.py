"""Extract and clean the source PDF.

The PDF that ships in ``data/`` is a realistic export: it repeats a running
header and footer on every page, prints "Page X of Y" and a bare page number,
carries a blank page at the end, uses runs of extra spaces, breaks a sentence
with a hard line break and hyphenates one word across two lines. If that text
went into the vector store as-is, the embeddings would be full of boilerplate
and half-sentences, and answers would quote "Page 2 of 4" back to the customer.

This module turns it into clean, paragraph-level text:

1. extract the text of every page with pypdf
2. drop lines that repeat on several pages (the header and footer)
3. drop standalone page numbers
4. drop pages that have nothing left (the blank page)
5. join words hyphenated across a line break ("water-" + "proof")
6. join hard-wrapped lines back into paragraphs, but keep headings on their own
7. normalise whitespace and unicode

Run ``python ingestion.py`` to see the before/after summary and to rewrite
``data/cleaned_text.txt`` and ``data/cleaning_report.md``.
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass, field
from pathlib import Path

from pypdf import PdfReader

import config

# A line that survives digit-stripping and still appears on this many pages is
# page furniture (header, footer, URL, address block), not content.
BOILERPLATE_MIN_PAGES = 2

# Body text in this PDF wraps at roughly 100 characters. A line at or near that
# width was broken by the layout, so the next line belongs to the same sentence.
WRAP_COLUMN_GUESS = 70

PAGE_NUMBER_PATTERNS = (
    re.compile(r"^page\s+\d+\s*(of\s+\d+)?$", re.IGNORECASE),
    re.compile(r"^[-–—]?\s*\d{1,3}\s*[-–—]?$"),
)

SMALL_WORDS = {
    "a", "an", "and", "as", "at", "but", "by", "for", "from", "in", "into",
    "of", "on", "or", "the", "to", "with",
}

LIGATURES = {
    "\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl", "\ufb03": "ffi",
    "\ufb04": "ffl", "\u00ad": "", "\u2019": "'", "\u2018": "'",
    "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": "-",
    "\u00a0": " ",
}


@dataclass
class Line:
    """One cleaned line of text, with the page it came from."""

    text: str
    page: int


@dataclass
class CleanStats:
    pages_total: int = 0
    pages_dropped_blank: int = 0
    boilerplate_lines_removed: list[str] = field(default_factory=list)
    page_number_lines_removed: int = 0
    hyphen_joins: int = 0
    line_joins: int = 0
    whitespace_fixes: int = 0
    chars_before: int = 0
    chars_after: int = 0
    words_before: int = 0
    words_after: int = 0


@dataclass
class Document:
    """A cleaned document: ordered lines plus where each came from."""

    lines: list[Line]
    stats: CleanStats
    source: Path

    @property
    def text(self) -> str:
        """The whole cleaned document as one string, one line per line."""
        return "\n".join(line.text for line in self.lines)

    @property
    def sections(self) -> list[str]:
        return [line.text for line in self.lines if is_heading(line.text)]


def normalise_unicode(text: str) -> str:
    for bad, good in LIGATURES.items():
        text = text.replace(bad, good)
    return text


def collapse_spaces(text: str) -> str:
    return re.sub(r"[ \t]{2,}", " ", text).strip()


def canonical(line: str) -> str:
    """A digit-free, case-free fingerprint used to spot repeated page furniture."""
    lowered = collapse_spaces(normalise_unicode(line)).lower()
    return re.sub(r"\d+", "#", lowered)


def is_page_number(line: str) -> bool:
    stripped = line.strip()
    return any(pattern.match(stripped) for pattern in PAGE_NUMBER_PATTERNS)


def is_heading(line: str, next_line: str | None = None) -> bool:
    """A short, punctuation-free line that introduces a block of text.

    Used twice: while cleaning (so headings keep their own line) and while
    chunking (so every chunk knows its section title).
    """
    stripped = collapse_spaces(line)
    if not stripped or len(stripped) > 60:
        return False
    if stripped[-1] in ".,;:!?":
        return False
    words = stripped.split()
    if not words or len(words) > 8:
        return False
    if not (stripped.isupper() or all(w.istitle() or w.lower() in SMALL_WORDS for w in words)):
        return False
    if stripped.isupper():
        return True
    # A wrapped body line can look title-cased; a real heading is followed by a
    # line that starts a new sentence.
    if next_line is None:
        return True
    nxt = next_line.strip()
    return bool(nxt) and nxt[0].isupper()


def extract_raw_pages(pdf_path: Path) -> list[str]:
    reader = PdfReader(str(pdf_path))
    return [(page.extract_text() or "") for page in reader.pages]


def find_boilerplate(raw_pages: list[str]) -> set[str]:
    seen: dict[str, set[int]] = {}
    for page_number, raw in enumerate(raw_pages, start=1):
        for line in raw.splitlines():
            key = canonical(line)
            if not key:
                continue
            seen.setdefault(key, set()).add(page_number)
    return {key for key, pages in seen.items() if len(pages) >= BOILERPLATE_MIN_PAGES}


def clean_page(
    raw: str, page_number: int, boilerplate: set[str], stats: CleanStats
) -> list[Line]:
    raw_lines = [normalise_unicode(line).rstrip() for line in raw.splitlines()]

    kept: list[str] = []
    for line in raw_lines:
        if not line.strip():
            continue
        if is_page_number(line):
            stats.page_number_lines_removed += 1
            continue
        if canonical(line) in boilerplate:
            original = collapse_spaces(line)
            if original and original not in stats.boilerplate_lines_removed:
                stats.boilerplate_lines_removed.append(original)
            continue
        collapsed = collapse_spaces(line)
        if collapsed != line.strip():
            stats.whitespace_fixes += 1
        kept.append(collapsed)

    # Join words split across a line break: "water-" + "proof" -> "waterproof".
    merged: list[str] = []
    for line in kept:
        if (
            merged
            and merged[-1].endswith("-")
            and len(merged[-1]) > 1
            and not merged[-1].endswith("--")
            and line[:1].islower()
        ):
            merged[-1] = merged[-1][:-1] + line
            stats.hyphen_joins += 1
        else:
            merged.append(line)

    # Join hard-wrapped lines back into paragraphs. Headings stay on their own
    # line, and nothing is glued onto a heading.
    out: list[str] = []
    for index, line in enumerate(merged):
        next_line = merged[index + 1] if index + 1 < len(merged) else None
        heading = is_heading(line, next_line)
        if out and not heading:
            previous = out[-1]
            previous_is_heading = is_heading(
                previous, merged[index] if index else None
            )
            continues = previous[-1] not in ".!?" and not previous_is_heading
            # A line that runs close to the wrap column was cut by the page
            # layout, not by the writer, so it continues even if the next line
            # starts with a capital (brand names, prices, "New Balance").
            wrapped = len(previous) >= WRAP_COLUMN_GUESS
            if continues and (line[:1].islower() or wrapped):
                out[-1] = previous + " " + line
                stats.line_joins += 1
                continue
        out.append(line)

    return [Line(text=text, page=page_number) for text in out if text.strip()]


def load_document(pdf_path: Path | None = None) -> Document:
    """Extract and clean the PDF. This is the function the rest of the app uses."""
    path = Path(pdf_path) if pdf_path else config.PDF_PATH
    if not path.exists():
        raise FileNotFoundError(
            f"Source PDF not found at {path}. It should ship with the project in data/."
        )

    raw_pages = extract_raw_pages(path)
    boilerplate = find_boilerplate(raw_pages)

    stats = CleanStats(pages_total=len(raw_pages))
    stats.chars_before = sum(len(page) for page in raw_pages)
    stats.words_before = sum(len(page.split()) for page in raw_pages)

    lines: list[Line] = []
    for page_number, raw in enumerate(raw_pages, start=1):
        page_lines = clean_page(raw, page_number, boilerplate, stats)
        if not page_lines:
            stats.pages_dropped_blank += 1
            continue
        lines.extend(page_lines)

    document = Document(lines=lines, stats=stats, source=path)
    stats.chars_after = len(document.text)
    stats.words_after = len(document.text.split())
    return document


def write_outputs(document: Document) -> None:
    """Write the cleaned text and a small before/after report."""
    config.CLEANED_TEXT_PATH.parent.mkdir(parents=True, exist_ok=True)
    config.CLEANED_TEXT_PATH.write_text(document.text + "\n", encoding="utf-8")

    stats = document.stats
    removed = "\n".join(f"- `{line}`" for line in stats.boilerplate_lines_removed) or "- none"
    report = f"""# Cleaning report

Source: `{document.source.name}`

| Metric | Before | After |
| --- | --- | --- |
| Characters | {stats.chars_before:,} | {stats.chars_after:,} |
| Words | {stats.words_before:,} | {stats.words_after:,} |
| Pages | {stats.pages_total} | {stats.pages_total - stats.pages_dropped_blank} |

## What was removed or fixed

- Pages dropped as empty after cleaning: **{stats.pages_dropped_blank}**
- Repeated header/footer lines removed: **{len(stats.boilerplate_lines_removed)}**
- Standalone page-number lines removed: **{stats.page_number_lines_removed}**
- Words hyphenated across a line break, rejoined: **{stats.hyphen_joins}**
- Hard-wrapped lines joined back into sentences: **{stats.line_joins}**
- Lines with stray double spaces normalised: **{stats.whitespace_fixes}**

### Repeated lines detected as page furniture

{removed}

## Sections found in the cleaned text

{chr(10).join(f'- {title}' for title in document.sections)}
"""
    config.CLEANING_REPORT_PATH.write_text(report, encoding="utf-8")


def print_summary(document: Document) -> None:
    stats = document.stats
    print("Cleaning summary")
    print("-" * 46)
    print(f"pages            : {stats.pages_total} -> {stats.pages_total - stats.pages_dropped_blank}"
          f" ({stats.pages_dropped_blank} empty page(s) dropped)")
    print(f"characters       : {stats.chars_before:,} -> {stats.chars_after:,}")
    print(f"words            : {stats.words_before:,} -> {stats.words_after:,}")
    print(f"header/footer    : {len(stats.boilerplate_lines_removed)} repeated line(s) removed")
    print(f"page numbers     : {stats.page_number_lines_removed} line(s) removed")
    print(f"hyphen joins     : {stats.hyphen_joins}")
    print(f"wrapped lines    : {stats.line_joins} joined back into sentences")
    print(f"whitespace fixes : {stats.whitespace_fixes}")
    print(f"sections         : {len(document.sections)}")
    for title in document.sections:
        print(f"  - {title}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean the source PDF.")
    parser.add_argument("--pdf", type=Path, default=config.PDF_PATH, help="Path to the PDF")
    parser.add_argument(
        "--show", action="store_true", help="Print the cleaned text after the summary"
    )
    args = parser.parse_args()

    document = load_document(args.pdf)
    print_summary(document)
    write_outputs(document)
    print(f"\nWrote {config.CLEANED_TEXT_PATH.name} and {config.CLEANING_REPORT_PATH.name} in data/")
    if args.show:
        print("\n" + "=" * 46 + "\n" + document.text)


if __name__ == "__main__":
    main()
