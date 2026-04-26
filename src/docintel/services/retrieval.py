import hashlib
import re
from typing import Any, Dict, List, Optional

from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from rank_bm25 import BM25Okapi

from docintel.core.config import Settings
from docintel.services.document_store import DocumentStore
from docintel.services.vector_store import VectorStore


class RetrievalService:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.store = DocumentStore(settings.upload_dir, settings.metadata_db_path)
        self.vector_store = VectorStore(settings)
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        )
        self._bm25_docs: List[Dict[str, Any]] = []
        self._bm25_index: Optional[BM25Okapi] = None

    async def ingest_document(
        self, filename: str, content: bytes, extra_metadata: Optional[Dict[str, Any]] = None
    ) -> tuple[str, int]:
        file_path = self.store.save_upload(filename=filename, content=content)
        document = self.store.load_document(file_path=file_path, content=content)
        if extra_metadata:
            document.metadata.update(extra_metadata)

        chunks = self._split_document(document)
        chunk_texts = [chunk.page_content for chunk in chunks]
        chunk_metadata = [chunk.metadata for chunk in chunks]
        chunk_ids = [f"{document.metadata['doc_id']}_{index}" for index in range(len(chunks))]
        self.vector_store.add_chunks(chunk_texts, chunk_metadata, chunk_ids)

        self._append_bm25_docs(chunk_texts, chunk_metadata, chunk_ids)
        self.store.save_metadata(
            doc_id=document.metadata["doc_id"],
            payload={
                "filename": filename,
                "stored_path": str(file_path),
                "chunk_count": len(chunks),
                "suffix": document.metadata["suffix"],
                "created_at": document.metadata["created_at"],
            },
        )
        return document.metadata["doc_id"], len(chunks)

    async def search(self, query: str, top_k: int, alpha: float = 0.6) -> List[Dict[str, Any]]:
        vector_hits = self.vector_store.search(query=query, top_k=max(top_k * 2, 10))
        keyword_hits = self._search_bm25(query=query, top_k=max(top_k * 2, 10))
        fused = self._rank_fusion(vector_hits, keyword_hits, alpha=alpha)
        filtered = [hit for hit in fused if hit["score"] >= self.settings.similarity_threshold]
        return filtered[:top_k]

    def list_documents(self) -> List[Dict[str, Any]]:
        return self.store.list_metadata()

    def get_document(self, doc_id: str) -> Optional[Dict[str, Any]]:
        return self.store.get_metadata(doc_id)

    def delete_document(self, doc_id: str) -> bool:
        metadata_deleted = self.store.delete_metadata(doc_id)
        if not metadata_deleted:
            return False
        self.vector_store.delete_by_doc_id(doc_id)
        self._bm25_docs = [doc for doc in self._bm25_docs if doc["metadata"].get("doc_id") != doc_id]
        self._rebuild_bm25()
        return True

    def clear_documents(self) -> None:
        self.store.clear_metadata()
        self.vector_store.clear()
        self._bm25_docs = []
        self._bm25_index = None

    def _split_document(self, document: Document) -> List[Document]:
        base_chunks = self.splitter.split_text(document.page_content)
        chunks: List[Document] = []
        for index, chunk_text in enumerate(base_chunks):
            metadata = dict(document.metadata)
            metadata["chunk_index"] = index
            metadata["total_chunks"] = len(base_chunks)
            chunks.append(Document(page_content=chunk_text, metadata=metadata))
        return chunks

    def _append_bm25_docs(
        self, chunk_texts: List[str], chunk_metadata: List[Dict[str, Any]], chunk_ids: List[str]
    ) -> None:
        for text, metadata, chunk_id in zip(chunk_texts, chunk_metadata, chunk_ids):
            self._bm25_docs.append({"content": text, "metadata": metadata, "chunk_id": chunk_id})
        self._rebuild_bm25()

    def _rebuild_bm25(self) -> None:
        if not self._bm25_docs:
            self._bm25_index = None
            return
        tokenized = [self._tokenize(item["content"]) for item in self._bm25_docs]
        self._bm25_index = BM25Okapi(tokenized)

    def _search_bm25(self, query: str, top_k: int) -> List[Dict[str, Any]]:
        if not self._bm25_index or not self._bm25_docs:
            return []
        scores = self._bm25_index.get_scores(self._tokenize(query))
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        hits: List[Dict[str, Any]] = []
        for rank, index in enumerate(top_indices, start=1):
            if scores[index] <= 0:
                continue
            item = self._bm25_docs[index]
            hits.append(
                {
                    "chunk_id": item["chunk_id"],
                    "content": item["content"],
                    "metadata": item["metadata"],
                    "score": float(scores[index]),
                    "rank": rank,
                }
            )
        return hits

    def _rank_fusion(
        self, vector_hits: List[Dict[str, Any]], keyword_hits: List[Dict[str, Any]], alpha: float
    ) -> List[Dict[str, Any]]:
        rrf_constant = 60
        by_key: Dict[str, Dict[str, Any]] = {}

        for idx, hit in enumerate(vector_hits, start=1):
            key = self._hit_key(hit)
            by_key.setdefault(
                key,
                {
                    "chunk_id": hit["chunk_id"],
                    "content": hit["content"],
                    "metadata": hit["metadata"],
                    "score": 0.0,
                },
            )
            by_key[key]["score"] += alpha * (1.0 / (rrf_constant + idx))

        for idx, hit in enumerate(keyword_hits, start=1):
            key = self._hit_key(hit)
            by_key.setdefault(
                key,
                {
                    "chunk_id": hit["chunk_id"],
                    "content": hit["content"],
                    "metadata": hit["metadata"],
                    "score": 0.0,
                },
            )
            by_key[key]["score"] += (1.0 - alpha) * (1.0 / (rrf_constant + idx))

        return sorted(by_key.values(), key=lambda item: item["score"], reverse=True)

    @staticmethod
    def _hit_key(hit: Dict[str, Any]) -> str:
        return hashlib.sha1(f"{hit['chunk_id']}:{hit['content']}".encode("utf-8")).hexdigest()

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        return re.findall(r"\b\w+\b", text.lower())
