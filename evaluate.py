"""Evaluate retrieval and the refusal rule against the labelled question set.

    python evaluate.py              # retrieval only, no API key needed
    python evaluate.py --with-llm   # full pipeline, needs GROQ_API_KEY in .env

Retrieval-only mode answers two questions:

* for every answerable question, did the fact the customer needs actually come
  back in the top-k chunks?
* for every unanswerable question, how close was the best chunk? Anything below
  the relevance floor is refused before the model is called.

Only ``--with-llm`` can confirm that the model itself refuses instead of
guessing, because that behaviour lives in the model. Without a key the script
says so instead of pretending the check passed.
"""

from __future__ import annotations

import argparse

import config
from eval_set import ALL_QUESTIONS, EvalQuestion
from rag import RagError, RagPipeline
from vectorstore import VectorStore


def _keyword_hit(item: EvalQuestion, text: str) -> bool:
    lowered = text.lower()
    return any(keyword.lower() in lowered for keyword in item.keywords)


def run(with_llm: bool = False, top_k: int | None = None, verbose: bool = False) -> int:
    top_k = top_k or config.TOP_K
    store = VectorStore.load()
    pipeline = RagPipeline(store, top_k=top_k)

    print(f"Embedding model : {store.model_name}")
    print(f"Chunks indexed  : {len(store)}")
    print(f"Top-k           : {top_k}")
    print(f"Relevance floor : {pipeline.min_score}")
    print(f"Generation      : {'Groq ' + pipeline.model if with_llm else 'not tested (no --with-llm)'}")
    print()

    header = f"{'#':<3}{'kind':<13}{'top':>6}  {'result':<28}question"
    print(header)
    print("-" * len(header) + "-" * 40)

    failures: list[str] = []
    retrieval_ok = 0
    retrieval_total = 0
    floor_refusals = 0
    unanswerable_total = 0

    for number, item in enumerate(ALL_QUESTIONS, start=1):
        hits = pipeline.retrieve(item.question, top_k=top_k)
        best = hits[0].score if hits else 0.0
        top_section = hits[0].chunk.section if hits else "-"

        if item.kind == "answerable":
            retrieval_total += 1
            found = any(_keyword_hit(item, hit.chunk.text) for hit in hits)
            retrieval_ok += found
            result = "PASS retrieved" if found else "FAIL not retrieved"
            if not found:
                failures.append(item.question)
        else:
            unanswerable_total += 1
            if best < pipeline.min_score:
                floor_refusals += 1
                result = "PASS refused (score)"
            else:
                result = "model must refuse"
        print(f"{number:<3}{item.kind:<13}{best:6.3f}  {result:<28}{item.question[:56]}")

        if verbose:
            print(f"    top section: {top_section}")
            for hit in hits[:3]:
                print(f"      {hit.score:.3f}  {hit.chunk.section} (p.{hit.chunk.page})")
            if item.note:
                print(f"    note: {item.note}")

    print("-" * (len(header) + 40))
    print(f"Retrieval: {retrieval_ok}/{retrieval_total} answerable questions had the expected fact in the top-{top_k}")
    print(
        f"Relevance floor: refused {floor_refusals}/{unanswerable_total} unanswerable questions "
        f"before calling the model"
    )

    if not with_llm:
        print(
            "\nThe other unanswerable questions score above the floor because the guide does talk "
            "about prices, contact details and services - it just does not answer that particular "
            "question. Only the model can refuse those, so run with --with-llm and a key to check."
        )
        return 1 if failures else 0

    print("\nEnd-to-end answers with Groq")
    print("-" * 60)
    try:
        for item in ALL_QUESTIONS:
            result = pipeline.answer(item.question, top_k=top_k)
            verdict = "OK"
            if item.kind == "unanswerable" and not result.refused:
                verdict = "FAIL answered an unanswerable question"
                failures.append(item.question)
            if item.kind == "answerable":
                if result.refused:
                    verdict = "FAIL refused an answerable question"
                    failures.append(item.question)
                elif item.keywords and not any(
                    keyword.lower() in result.answer.lower() for keyword in item.keywords
                ):
                    verdict = "WARN answer does not contain the expected fact"
            print(f"[{verdict}] {item.question}")
            print(f"    {result.answer}")
    except config.MissingAPIKeyError as exc:
        print(f"\n{exc}")
        print("Retrieval results above are still valid; the end-to-end check did not run.")
        return 1
    except RagError as exc:
        print(f"\nGeneration failed: {exc}")
        return 1

    print("\nAll end-to-end checks passed." if not failures else f"\n{len(failures)} problem(s): {failures}")
    return 1 if failures else 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate the RAG pipeline.")
    parser.add_argument("--with-llm", action="store_true", help="Also call Groq end to end")
    parser.add_argument("--top-k", type=int, default=config.TOP_K)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()
    raise SystemExit(run(with_llm=args.with_llm, top_k=args.top_k, verbose=args.verbose))


if __name__ == "__main__":
    main()
