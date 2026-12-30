"""Offline tests for the whole pipeline - no API key needed.

    python -m unittest discover -s tests -v

These cover the parts that must never regress: the cleaning actually removes
the PDF noise, every chunk carries its section and page, retrieval finds the
right section for known questions, and the pipeline refuses instead of guessing
when the guide cannot answer. The Groq call itself is replaced by a stub, so
the grounded-answer path is exercised without a key.
"""

from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import config  # noqa: E402
from chunking import chunk_document, naive_fixed_chunks, split_sections  # noqa: E402
from eval_set import ANSWERABLE  # noqa: E402
from ingestion import load_document  # noqa: E402
from rag import NO_ANSWER, RagPipeline, build_messages, unsupported_numbers  # noqa: E402
from vectorstore import VectorStore  # noqa: E402


class CleaningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.document = load_document()
        cls.text = cls.document.text

    def test_blank_page_dropped(self) -> None:
        self.assertEqual(self.document.stats.pages_total, 4)
        self.assertEqual(self.document.stats.pages_dropped_blank, 1)
        self.assertEqual(len({line.page for line in self.document.lines}), 3)

    def test_header_and_footer_removed(self) -> None:
        lowered = self.text.lower()
        self.assertNotIn("page 1 of 4", lowered)
        self.assertNotIn("internal store guide", lowered)
        # the footer line is gone, but the store's own email address stays
        self.assertEqual(lowered.count("hello@stride-sportswear.example"), 1)

    def test_hyphenated_word_rejoined(self) -> None:
        self.assertIn("waterproof", self.text)
        self.assertNotIn("water- proof", self.text)

    def test_broken_sentence_joined(self) -> None:
        self.assertIn("wheelchair, although", self.text)

    def test_stray_whitespace_normalised(self) -> None:
        self.assertNotIn("  ", self.text)
        self.assertNotIn("\xa0", self.text)

    def test_sections_detected(self) -> None:
        sections = [section.title for section in split_sections(self.document)]
        for expected in ("Opening Hours", "Returns and Exchanges", "Contact"):
            self.assertIn(expected, sections)


class ChunkingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.document = load_document()
        cls.chunks = chunk_document(cls.document)

    def test_every_chunk_has_metadata(self) -> None:
        for chunk in self.chunks:
            self.assertTrue(chunk.section)
            self.assertGreaterEqual(chunk.page, 1)
            self.assertTrue(chunk.text.startswith(chunk.section))
            self.assertLessEqual(len(chunk.text), config.CHUNK_MAX_CHARS + len(chunk.section) + 1)

    def test_chunk_ids_are_unique(self) -> None:
        ids = [chunk.chunk_id for chunk in self.chunks]
        self.assertEqual(len(ids), len(set(ids)))

    def test_long_section_is_split_with_overlap(self) -> None:
        small = chunk_document(self.document, max_chars=300, overlap_chars=80)
        self.assertGreater(len(small), len(self.chunks))
        opening = [chunk for chunk in small if chunk.section == "Opening Hours"]
        self.assertGreater(len(opening), 1)
        # consecutive windows share text, so a fact on the boundary survives
        self.assertTrue(set(opening[0].text.split()) & set(opening[1].text.split()))

    def test_naive_baseline_has_no_metadata(self) -> None:
        naive = naive_fixed_chunks(self.document.text)
        self.assertTrue(all(chunk.section == "(no section)" for chunk in naive))


class RetrievalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.store = VectorStore.load()
        cls.pipeline = RagPipeline(cls.store)

    def test_known_questions_hit_the_right_section(self) -> None:
        expectations = {
            "What time do you close on Friday?": "Opening Hours",
            "How much is delivery to Alexandria?": "Delivery and Click and Collect",
            "What is the store's phone number?": "Contact",
        }
        for question, section in expectations.items():
            hits = self.store.query(question, top_k=3)
            self.assertIn(section, [hit.chunk.section for hit in hits], msg=question)

    def test_every_answerable_question_retrieves_its_fact(self) -> None:
        for item in ANSWERABLE:
            hits = self.store.query(item.question, top_k=config.TOP_K)
            joined = " ".join(hit.chunk.text.lower() for hit in hits)
            self.assertTrue(
                any(keyword.lower() in joined for keyword in item.keywords),
                msg=f"fact missing for: {item.question}",
            )

    def test_nonsense_question_falls_below_the_floor(self) -> None:
        result = self.pipeline.answer("What is the capital of France?")
        self.assertTrue(result.refused)
        self.assertEqual(result.answer, NO_ANSWER)
        self.assertEqual(result.sources, [])


class GroundingTests(unittest.TestCase):
    def test_prompt_forbids_outside_knowledge(self) -> None:
        store = VectorStore.load()
        hits = store.query("What time do you close on Friday?", top_k=2)
        messages = build_messages("What time do you close on Friday?", hits)
        system = messages[0]["content"].lower()
        self.assertIn("only from the context", system)
        self.assertIn("i don't have that information", system)
        self.assertIn("CONTEXT:", messages[1]["content"])
        self.assertIn("QUESTION:", messages[1]["content"])

    def test_invented_number_is_caught(self) -> None:
        context = "Running shoes cost EGP 2,800 to EGP 6,500."
        self.assertEqual(unsupported_numbers("They cost EGP 2,800.", context), [])
        self.assertEqual(unsupported_numbers("They cost EGP 1,900.", context), ["1900"])

    def test_stubbed_model_answer_is_returned_with_sources(self) -> None:
        store = VectorStore.load()
        pipeline = RagPipeline(store)

        def fake_generate(messages):  # a well-behaved model
            return "On Friday the store is open from 14:00 to 22:00."

        pipeline._generate = fake_generate  # type: ignore[assignment]
        result = pipeline.answer("What time do you close on Friday?")
        self.assertFalse(result.refused)
        self.assertIn("14:00", result.answer)
        self.assertTrue(result.sources)

    def test_stubbed_model_refusal_is_respected(self) -> None:
        store = VectorStore.load()
        pipeline = RagPipeline(store)
        pipeline._generate = lambda messages: NO_ANSWER  # type: ignore[assignment]
        result = pipeline.answer("What time do you close on Friday?")
        self.assertTrue(result.refused)
        self.assertEqual(result.answer, NO_ANSWER)

    def test_stubbed_hallucination_is_blocked(self) -> None:
        store = VectorStore.load()
        pipeline = RagPipeline(store)
        # The model answers a competitor question with a made-up price.
        pipeline._generate = lambda messages: "Decathlon shoes cost EGP 1,750."  # type: ignore[assignment]
        result = pipeline.answer("How much does a Decathlon running shoe cost?")
        self.assertTrue(result.refused)
        self.assertEqual(result.answer, NO_ANSWER)


class ConfigTests(unittest.TestCase):
    def test_missing_key_message_is_actionable(self) -> None:
        original = os.environ.pop("GROQ_API_KEY", None)
        try:
            with self.assertRaises(config.MissingAPIKeyError) as caught:
                config.get_groq_api_key()
            self.assertIn(".env", str(caught.exception))
        finally:
            if original is not None:
                os.environ["GROQ_API_KEY"] = original


if __name__ == "__main__":
    unittest.main(verbosity=2)
