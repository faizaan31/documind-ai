import logging
import uuid
from typing import Any, Dict, List, Optional

import chromadb
from langchain_openai import OpenAIEmbeddings

from docintel.core.config import Settings

logger = logging.getLogger(__name__)


class VectorStore:
    def __init__(self, settings: Settings):
        self.settings = settings
        self.embeddings = OpenAIEmbeddings(
            api_key=settings.openai_api_key,
            model=settings.openai_embedding_model,
        )
        self.client = self._create_client()
        self.collection = self._get_collection()

    def _create_client(self):
        if self.settings.is_dev and self.settings.chroma_host == "localhost":
            logger.info("Using local in-memory Chroma client")
            return chromadb.Client()
        return chromadb.HttpClient(host=self.settings.chroma_host, port=self.settings.chroma_port)

    def _get_collection(self):
        class EmbeddingFunction:
            def __init__(self, embedding_provider: OpenAIEmbeddings):
                self.embedding_provider = embedding_provider

            def __call__(self, input: List[str]) -> List[List[float]]:
                return self.embedding_provider.embed_documents(input)

        embedding_function = EmbeddingFunction(self.embeddings)
        try:
            return self.client.get_collection(
                name=self.settings.chroma_collection_name,
                embedding_function=embedding_function,
            )
        except Exception:
            return self.client.create_collection(
                name=self.settings.chroma_collection_name,
                embedding_function=embedding_function,
            )

    def add_chunks(
        self,
        chunk_texts: List[str],
        chunk_metadata: List[Dict[str, Any]],
        chunk_ids: Optional[List[str]] = None,
    ) -> List[str]:
        if not chunk_texts:
            return []
        if chunk_ids is None:
            chunk_ids = [str(uuid.uuid4()) for _ in chunk_texts]
        self.collection.add(documents=chunk_texts, metadatas=chunk_metadata, ids=chunk_ids)
        return chunk_ids

    def search(self, query: str, top_k: int, metadata_filter: Optional[Dict[str, Any]] = None):
        results = self.collection.query(
            query_texts=[query],
            n_results=top_k,
            where=metadata_filter,
            include=["documents", "metadatas", "distances"],
        )
        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]
        ids = results.get("ids", [[]])[0]
        normalized = []
        for idx, text in enumerate(documents):
            similarity = 1.0 - min(max((distances[idx] or 0.0) / 2.0, 0.0), 1.0)
            normalized.append(
                {
                    "chunk_id": ids[idx],
                    "content": text,
                    "metadata": metadatas[idx],
                    "score": similarity,
                }
            )
        return normalized

    def delete_by_doc_id(self, doc_id: str) -> None:
        self.collection.delete(where={"doc_id": doc_id})

    def clear(self) -> None:
        self.client.delete_collection(name=self.settings.chroma_collection_name)
        self.collection = self._get_collection()
