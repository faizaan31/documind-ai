import json
from functools import lru_cache
from typing import Optional

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status

from docintel.api.models import HealthResponse, QueryRequest, QueryResponse, SearchHit, UploadResponse
from docintel.core.auth import require_api_key
from docintel.core.config import Settings, get_settings
from docintel.services.generation import GenerationService
from docintel.services.retrieval import RetrievalService

router = APIRouter(prefix="/api/v1")


@lru_cache
def get_retrieval_service() -> RetrievalService:
    return RetrievalService(settings=get_settings())


@lru_cache
def get_generation_service() -> GenerationService:
    settings = get_settings()
    retrieval = get_retrieval_service()
    return GenerationService(settings=settings, retrieval=retrieval)


@router.get("/health", response_model=HealthResponse)
async def health(settings: Settings = Depends(get_settings)):
    return {"status": "ok", "app": settings.app_name, "env": settings.app_env}


@router.post("/documents/upload", response_model=UploadResponse, dependencies=[Depends(require_api_key)])
async def upload_document(
    file: UploadFile = File(...),
    metadata: Optional[str] = Form(default=None),
    settings: Settings = Depends(get_settings),
    retrieval: RetrievalService = Depends(get_retrieval_service),
):
    content = await file.read()
    if len(content) > settings.max_upload_size:
        raise HTTPException(status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, detail="File too large")

    metadata_obj: dict = {}
    if metadata:
        try:
            metadata_obj = json.loads(metadata)
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=400, detail="metadata must be valid JSON") from exc

    try:
        doc_id, chunk_count = await retrieval.ingest_document(
            filename=file.filename or "uploaded.txt",
            content=content,
            extra_metadata=metadata_obj,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    return {
        "document_id": doc_id,
        "filename": file.filename or "uploaded.txt",
        "chunks_indexed": chunk_count,
        "status": "indexed",
    }


@router.post("/query", response_model=QueryResponse, dependencies=[Depends(require_api_key)])
async def query_documents(
    request: QueryRequest,
    generation: GenerationService = Depends(get_generation_service),
):
    result = await generation.answer_question(
        question=request.question,
        top_k=request.top_k,
        alpha=request.alpha,
    )
    return {
        "answer": result["answer"],
        "confidence": result["confidence"],
        "sources": [SearchHit(**source) for source in result["sources"]],
    }


@router.get("/documents", dependencies=[Depends(require_api_key)])
async def list_documents(retrieval: RetrievalService = Depends(get_retrieval_service)):
    return {"documents": retrieval.list_documents()}


@router.get("/documents/{doc_id}", dependencies=[Depends(require_api_key)])
async def get_document(doc_id: str, retrieval: RetrievalService = Depends(get_retrieval_service)):
    document = retrieval.get_document(doc_id)
    if not document:
        raise HTTPException(status_code=404, detail="Document not found")
    return {"doc_id": doc_id, **document}


@router.delete("/documents/{doc_id}", dependencies=[Depends(require_api_key)])
async def delete_document(doc_id: str, retrieval: RetrievalService = Depends(get_retrieval_service)):
    if not retrieval.delete_document(doc_id):
        raise HTTPException(status_code=404, detail="Document not found")
    return {"status": "deleted", "doc_id": doc_id}


@router.delete("/documents", dependencies=[Depends(require_api_key)])
async def clear_documents(retrieval: RetrievalService = Depends(get_retrieval_service)):
    retrieval.clear_documents()
    return {"status": "cleared"}
