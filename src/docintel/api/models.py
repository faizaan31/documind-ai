from typing import Any

from pydantic import BaseModel, Field


class QueryRequest(BaseModel):
    question: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)
    alpha: float = Field(default=0.6, ge=0.0, le=1.0)


class UploadResponse(BaseModel):
    document_id: str
    filename: str
    chunks_indexed: int
    status: str


class SearchHit(BaseModel):
    content: str
    score: float
    metadata: dict[str, Any]


class QueryResponse(BaseModel):
    answer: str
    confidence: float
    sources: list[SearchHit]


class HealthResponse(BaseModel):
    status: str
    app: str
    env: str
