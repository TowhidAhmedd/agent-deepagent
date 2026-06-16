"""
AgentForge AI — RAG Retriever
Semantic retrieval from Pinecone knowledge base with score-based filtering.
"""

import logging
from typing import Optional

from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.callbacks import CallbackManagerForRetrieverRun
from pydantic import ConfigDict, Field

logger = logging.getLogger(__name__)


class PineconeRetriever(BaseRetriever):
    """
    Custom LangChain-compatible retriever backed by Pinecone.
    Performs semantic similarity search with configurable score threshold.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    pinecone_api_key: str = Field(description="Pinecone API key")
    index_name: str = Field(description="Pinecone index name")
    embedding_model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        description="HuggingFace embedding model name",
    )
    top_k: int = Field(default=5, description="Number of results to retrieve")
    score_threshold: float = Field(
        default=0.4, description="Minimum similarity score (0-1)"
    )
    namespace: str = Field(default="knowledge", description="Pinecone namespace")

    _index: Optional[object] = None
    _embedder: Optional[object] = None

    def _get_index(self):
        if self._index is not None:
            return self._index
        try:
            from pinecone import Pinecone
            pc = Pinecone(api_key=self.pinecone_api_key)
            self._index = pc.Index(self.index_name)
            return self._index
        except Exception as e:
            logger.error(f"[Retriever] Pinecone connection failed: {e}")
            return None

    def _get_embedder(self):
        if self._embedder is not None:
            return self._embedder
        try:
            from langchain_huggingface import HuggingFaceEmbeddings
            self._embedder = HuggingFaceEmbeddings(
                model_name=self.embedding_model,
                model_kwargs={"device": "cpu"},
                encode_kwargs={"normalize_embeddings": True},
            )
            return self._embedder
        except Exception as e:
            logger.error(f"[Retriever] Embedder init failed: {e}")
            return None

    def _get_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> list[Document]:
        """Synchronous retrieval (called by LangChain internals)."""
        return self._retrieve(query)

    async def _aget_relevant_documents(
        self,
        query: str,
        *,
        run_manager: CallbackManagerForRetrieverRun,
    ) -> list[Document]:
        """Async retrieval."""
        return self._retrieve(query)

    def _retrieve(self, query: str) -> list[Document]:
        """Core retrieval logic."""
        index = self._get_index()
        embedder = self._get_embedder()

        if index is None or embedder is None:
            logger.warning("[Retriever] Index or embedder unavailable — returning empty.")
            return []

        try:
            query_embedding = embedder.embed_query(query)

            results = index.query(
                vector=query_embedding,
                top_k=self.top_k,
                namespace=self.namespace,
                include_metadata=True,
            )

            docs = []
            for match in results.get("matches", []):
                score = match.get("score", 0.0)
                if score < self.score_threshold:
                    continue

                metadata = match.get("metadata", {})
                content = metadata.pop("content", "")

                docs.append(Document(
                    page_content=content,
                    metadata={
                        **metadata,
                        "retrieval_score": round(score, 4),
                        "vector_id": match.get("id", ""),
                    },
                ))

            logger.info(
                f"[Retriever] Query: '{query[:60]}' → {len(docs)} docs "
                f"(threshold={self.score_threshold})"
            )
            return docs

        except Exception as e:
            logger.error(f"[Retriever] Query failed: {e}")
            return []


def get_retriever(settings=None) -> PineconeRetriever:
    """
    Factory function to create a configured PineconeRetriever.

    Falls back gracefully when Pinecone is not configured.
    """
    if settings is None:
        from backend.config import get_settings
        settings = get_settings()

    if not settings.pinecone_api_key:
        logger.warning(
            "[Retriever] PINECONE_API_KEY not set. "
            "RAG will return empty results."
        )

    return PineconeRetriever(
        pinecone_api_key=settings.pinecone_api_key or "not-configured",
        index_name=settings.pinecone_index_name,
        embedding_model=settings.embedding_model,
        top_k=settings.top_k_retrieval,
        score_threshold=0.4,
        namespace="knowledge",
    )
