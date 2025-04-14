"""
FastAPI application exposing the Football Analytics RAG as a REST API.

Endpoints:
  GET  /health          — liveness check
  GET  /stats           — knowledge base statistics
  POST /ingest          — (re)build the vector store from data/
  POST /chat            — main Q&A endpoint with session memory
  DELETE /session/{id}  — reset a conversation session
"""

import os
from contextlib import asynccontextmanager

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware

load_dotenv()

from src.api.models import (
    ChatRequest,
    ChatResponse,
    HealthResponse,
    IngestResponse,
    SourceDocument,
    StatsResponse,
)
from src.embeddings.vectorstore import collection_stats, ingest_chunks
from src.ingestion.chunker import build_chunks
from src.ingestion.loader import load_matches, load_player_profiles
from src.rag.chain import FootballRAGChain

# ---------------------------------------------------------------------------
# Session store — simple in-memory map of session_id → chain instance
# ---------------------------------------------------------------------------
_sessions: dict[str, FootballRAGChain] = {}


def _get_session(session_id: str) -> FootballRAGChain:
    if session_id not in _sessions:
        _sessions[session_id] = FootballRAGChain()
    return _sessions[session_id]


# ---------------------------------------------------------------------------
# App
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Auto-ingest on startup if collection is empty
    try:
        stats = collection_stats()
        if stats["total_chunks"] == 0:
            _run_ingestion()
    except Exception:
        pass
    yield


app = FastAPI(
    title="Football Analytics RAG API",
    description="RAG-powered football analytics assistant backed by Claude and ChromaDB.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.get("/health", response_model=HealthResponse, tags=["system"])
async def health():
    try:
        stats = collection_stats()
        collection_ready = stats["total_chunks"] > 0
    except Exception:
        collection_ready = False
    return HealthResponse(
        status="ok",
        model=os.getenv("CLAUDE_MODEL", "claude-haiku-4-5-20251001"),
        collection_ready=collection_ready,
    )


@app.get("/stats", response_model=StatsResponse, tags=["system"])
async def stats():
    try:
        return StatsResponse(**collection_stats())
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/ingest", response_model=IngestResponse, tags=["system"])
async def ingest():
    try:
        count = _run_ingestion()
        return IngestResponse(
            status="success",
            chunks_ingested=count,
            message=f"Successfully ingested {count} chunks into ChromaDB.",
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/chat", response_model=ChatResponse, tags=["analytics"])
async def chat(request: ChatRequest):
    if not os.getenv("ANTHROPIC_API_KEY"):
        raise HTTPException(
            status_code=503,
            detail="ANTHROPIC_API_KEY is not configured. Set it in your .env file.",
        )
    try:
        chain = _get_session(request.session_id)
        result = chain.chat(request.message)
    except ValueError as e:
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"RAG chain error: {e}")

    sources = [
        SourceDocument(
            text=chunk["text"],
            chunk_type=chunk["metadata"].get("chunk_type", "unknown"),
            match_id=chunk["metadata"].get("match_id"),
            player_name=chunk["metadata"].get("player_name"),
            date=chunk["metadata"].get("date"),
            team=chunk["metadata"].get("team"),
            distance=round(chunk.get("distance", 0.0), 4),
        )
        for chunk in result.sources
    ]

    return ChatResponse(
        answer=result.answer,
        sources=sources,
        standalone_query=result.standalone_query,
        session_id=request.session_id,
    )


@app.delete("/session/{session_id}", tags=["analytics"])
async def reset_session(session_id: str):
    if session_id in _sessions:
        _sessions[session_id].reset()
        return {"status": "reset", "session_id": session_id}
    return {"status": "not_found", "session_id": session_id}


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _run_ingestion() -> int:
    matches = load_matches()
    players = load_player_profiles()
    chunks = build_chunks(matches, players)
    return ingest_chunks(chunks)
