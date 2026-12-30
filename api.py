"""FastAPI service for the Stride Sportswear assistant.

    uvicorn api:app --reload --port 8000

    curl -s http://localhost:8000/health
    curl -s -X POST http://localhost:8000/ask \
         -H "Content-Type: application/json" \
         -d '{"question": "What time do you close on Friday?"}'

Interactive docs: http://localhost:8000/docs
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

import config
from rag import NO_ANSWER, RagError, RagPipeline
from vectorstore import VectorStore

STATE: dict[str, object] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load the index and the embedding model once, at startup."""
    try:
        STATE["pipeline"] = RagPipeline.from_disk()
        STATE["error"] = None
    except Exception as exc:  # noqa: BLE001 - surfaced through /health instead of crashing
        STATE["pipeline"] = None
        STATE["error"] = str(exc)
    yield
    STATE.clear()


app = FastAPI(
    title="Stride Sportswear RAG API",
    description="Grounded answers about a fictional sportswear store, built from its store guide PDF.",
    version="1.0.0",
    lifespan=lifespan,
)


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, max_length=500, examples=["What time do you close on Friday?"])
    top_k: int | None = Field(default=None, ge=1, le=10, description="How many chunks to retrieve")


class Source(BaseModel):
    section: str
    page: int
    score: float
    chunk_id: str
    text: str


class AskResponse(BaseModel):
    answer: str
    refused: bool
    top_score: float
    model: str
    sources: list[Source]


class HealthResponse(BaseModel):
    status: str
    index_ready: bool
    chunks: int
    embedding_model: str
    llm_model: str
    detail: str | None = None


def _pipeline() -> RagPipeline:
    pipeline = STATE.get("pipeline")
    if pipeline is None:
        detail = STATE.get("error") or "The pipeline is not ready."
        raise HTTPException(status_code=503, detail=detail)
    return pipeline  # type: ignore[return-value]


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    pipeline = STATE.get("pipeline")
    ready = pipeline is not None
    return HealthResponse(
        status="ok" if ready else "degraded",
        index_ready=ready,
        chunks=len(pipeline.store) if ready else 0,
        embedding_model=config.EMBEDDING_MODEL,
        llm_model=config.GROQ_MODEL,
        detail=STATE.get("error") if not ready else None,
    )


@app.post("/ask", response_model=AskResponse)
def ask(request: AskRequest) -> AskResponse:
    pipeline = _pipeline()
    try:
        result = pipeline.answer(request.question, top_k=request.top_k)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except config.MissingAPIKeyError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except RagError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    return AskResponse(
        answer=result.answer or NO_ANSWER,
        refused=result.refused,
        top_score=round(result.top_score, 4),
        model=result.model or pipeline.model,
        sources=[Source(**hit.to_dict()) for hit in result.sources],
    )


@app.get("/")
def root() -> dict:
    return {
        "name": "Stride Sportswear RAG API",
        "docs": "/docs",
        "health": "/health",
        "ask": "POST /ask with {\"question\": \"...\"}",
    }
