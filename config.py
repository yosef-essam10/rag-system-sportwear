"""Central configuration for the Stride Sportswear RAG demo.

Everything tunable lives here and can be overridden from the ``.env`` file, so
no other module has to read environment variables or build paths itself.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent

DATA_DIR = PROJECT_ROOT / "data"
STORAGE_DIR = PROJECT_ROOT / "storage"
IMAGES_DIR = PROJECT_ROOT / "images"

PDF_PATH = DATA_DIR / "stride_sportswear_store_guide.pdf"
CLEANED_TEXT_PATH = DATA_DIR / "cleaned_text.txt"
CLEANING_REPORT_PATH = DATA_DIR / "cleaning_report.md"

INDEX_PATH = STORAGE_DIR / "index.faiss"
CHUNKS_PATH = STORAGE_DIR / "chunks.json"

ENV_PATH = PROJECT_ROOT / ".env"
load_dotenv(ENV_PATH)


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, "") or default)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, "") or default)
    except ValueError:
        return default


# --- Retrieval -------------------------------------------------------------
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
TOP_K = _env_int("TOP_K", 4)
# Cosine similarity below this means "the guide does not cover this question".
MIN_RELEVANCE_SCORE = _env_float("MIN_RELEVANCE_SCORE", 0.30)

# --- Chunking --------------------------------------------------------------
CHUNK_MAX_CHARS = _env_int("CHUNK_MAX_CHARS", 900)
CHUNK_OVERLAP_CHARS = _env_int("CHUNK_OVERLAP_CHARS", 150)

# --- Generation ------------------------------------------------------------
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
MAX_ANSWER_TOKENS = _env_int("MAX_ANSWER_TOKENS", 512)
TEMPERATURE = _env_float("TEMPERATURE", 0.1)

KEY_HELP = (
    "GROQ_API_KEY is not set. Open the .env file in the project folder, paste "
    "your key after 'GROQ_API_KEY=' (free keys: https://console.groq.com/keys), "
    "save the file, and restart the app."
)


class MissingAPIKeyError(RuntimeError):
    """Raised when the Groq key is missing, with a message the user can act on."""


def get_groq_api_key() -> str:
    key = (os.getenv("GROQ_API_KEY") or "").strip()
    if not key:
        raise MissingAPIKeyError(KEY_HELP)
    return key
