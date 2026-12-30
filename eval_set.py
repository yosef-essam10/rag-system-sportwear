"""Labelled questions used to test retrieval and the "refuse when unsure" rule.

Two groups:

* ``answerable``   - the store guide contains the answer. The retrieved chunks
  must contain the expected keyword and must clear the relevance threshold.
* ``unanswerable`` - the guide says nothing about it. The pipeline must refuse
  instead of inventing an answer, so the best match must stay below the
  relevance threshold.

``python evaluate.py`` runs the whole set. Keep this file next to the code: it
is the regression test for the pipeline, and the evidence that the grounding
rule actually holds.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EvalQuestion:
    question: str
    kind: str  # "answerable" or "unanswerable"
    keywords: tuple[str, ...] = ()  # any one of these must appear in the context
    section: str = ""  # section the top chunk should come from (soft check)
    note: str = ""


ANSWERABLE = (
    EvalQuestion(
        "What time does the store close on Friday?",
        "answerable",
        ("14:00", "22:00"),
        "Opening Hours",
    ),
    EvalQuestion(
        "Where exactly is the store located?",
        "answerable",
        ("El-Nasr Street", "El-Baraka"),
        "Location and Parking",
    ),
    EvalQuestion(
        "How much do your running shoes cost?",
        "answerable",
        ("2,800", "6,500"),
        "Product Range",
    ),
    EvalQuestion(
        "Can I return shoes that I wore outside?",
        "answerable",
        ("indoors", "soles"),
        "Returns and Exchanges",
    ),
    EvalQuestion(
        "Is gait analysis free and how long does it take?",
        "answerable",
        ("20 minutes", "free"),
        "Sizing and Fitting",
    ),
    EvalQuestion(
        "Is there parking at the store and is it free?",
        "answerable",
        ("car park", "parking"),
        "Location and Parking",
    ),
    EvalQuestion(
        "How much is delivery to Alexandria and how long does it take?",
        "answerable",
        ("EGP 70", "governorates"),
        "Delivery and Click and Collect",
    ),
    EvalQuestion(
        "Do you accept Valu instalments?",
        "answerable",
        ("Valu",),
        "Payment and Loyalty",
    ),
    EvalQuestion(
        "What is the store's phone number?",
        "answerable",
        ("2261",),
        "Contact",
    ),
    EvalQuestion(
        "How do Stride Club loyalty points work?",
        "answerable",
        ("500 points", "EGP 100"),
        "Payment and Loyalty",
    ),
    EvalQuestion(
        "Are your running shoes waterproof?",
        "answerable",
        ("GTX", "waterproof"),
        "Sizing and Fitting",
    ),
)

UNANSWERABLE = (
    EvalQuestion(
        "How much does a Decathlon running shoe cost?",
        "unanswerable",
        note="competitor pricing is not in the guide",
    ),
    EvalQuestion(
        "What is the owner's personal mobile number?",
        "unanswerable",
        note="only the store line and WhatsApp are listed",
    ),
    EvalQuestion(
        "Do you sell bicycles or e-scooters?",
        "unanswerable",
        note="product range does not include them",
    ),
    EvalQuestion(
        "What was the store's revenue last year?",
        "unanswerable",
        note="financials are not in the guide",
    ),
    EvalQuestion(
        "Can I get my running shoes repaired at the store?",
        "unanswerable",
        note="no repair service is described",
    ),
)

ALL_QUESTIONS = ANSWERABLE + UNANSWERABLE
