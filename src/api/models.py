from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000, description="User question")
    session_id: str = Field(default="default", description="Session ID for conversation memory")


class SourceDocument(BaseModel):
    text: str
    chunk_type: str
    match_id: str | None = None
    player_name: str | None = None
    date: str | None = None
    team: str | None = None
    distance: float


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceDocument]
    standalone_query: str
    session_id: str


class IngestResponse(BaseModel):
    status: str
    chunks_ingested: int
    message: str


class StatsResponse(BaseModel):
    total_chunks: int
    collection_name: str
    embed_model: str
    persist_dir: str


class HealthResponse(BaseModel):
    status: str
    model: str
    collection_ready: bool
