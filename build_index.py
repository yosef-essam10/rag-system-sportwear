"""Build the vector index from the PDF in one command.

    python build_index.py

Cleans the PDF, chunks it, embeds every chunk and writes
``storage/index.faiss`` + ``storage/chunks.json``. Run it again whenever the
PDF or the chunking settings change.
"""

from __future__ import annotations

import time

import config
from chunking import chunk_document
from ingestion import load_document, print_summary, write_outputs
from vectorstore import VectorStore


def main() -> None:
    started = time.time()

    print("1/3  extracting and cleaning the PDF")
    document = load_document()
    write_outputs(document)
    print_summary(document)

    print("\n2/3  chunking")
    chunks = chunk_document(document)
    print(f"     {len(chunks)} chunks, average {sum(len(c.text) for c in chunks) // len(chunks)} chars")
    for chunk in chunks:
        print(f"     - {chunk.chunk_id:<28} {chunk.section} (p.{chunk.page})")

    print("\n3/3  embedding and saving the index")
    store = VectorStore().build(chunks)
    store.save()
    print(f"     model: {store.model_name}")
    print(f"     saved: {config.INDEX_PATH.name} + {config.CHUNKS_PATH.name} in storage/")
    print(f"\nDone in {time.time() - started:.1f}s. Try: python rag.py \"What time do you close on Friday?\"")


if __name__ == "__main__":
    main()
