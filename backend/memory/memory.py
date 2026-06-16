"""
AgentForge AI — Memory Agent
Manages short-term (in-session) and long-term (Pinecone-backed) memory.
"""

import hashlib
import json
import logging
from datetime import datetime, timezone
from typing import Optional

logger = logging.getLogger(__name__)


class MemoryManager:
    """
    Unified memory interface combining:
    - Short-term: in-memory conversation buffer (last N exchanges)
    - Long-term: Pinecone vector store for persistent cross-session memory
    """

    def __init__(self, settings=None, max_short_term: int = 20):
        if settings is None:
            from backend.config import get_settings
            settings = get_settings()
        self.settings = settings
        self.max_short_term = max_short_term
        self._short_term: list[dict] = []
        self._pinecone_index = None
        self._embedder = None

    # ------------------------------------------------------------------ #
    #  Short-term memory
    # ------------------------------------------------------------------ #

    def add_to_short_term(self, role: str, content: str, metadata: Optional[dict] = None) -> None:
        """Append a message to the in-session conversation buffer."""
        entry = {
            "role": role,
            "content": content,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "metadata": metadata or {},
        }
        self._short_term.append(entry)
        # Keep only the most recent N entries
        if len(self._short_term) > self.max_short_term:
            self._short_term = self._short_term[-self.max_short_term:]

    def get_short_term(self) -> list[dict]:
        """Return the current short-term memory buffer."""
        return list(self._short_term)

    def clear_short_term(self) -> None:
        """Wipe short-term memory (e.g. new session)."""
        self._short_term = []

    # ------------------------------------------------------------------ #
    #  Long-term memory (Pinecone)
    # ------------------------------------------------------------------ #

    def _get_pinecone_index(self):
        """Lazy-initialise Pinecone index for memory namespace."""
        if self._pinecone_index is not None:
            return self._pinecone_index

        if not self.settings.pinecone_api_key:
            logger.warning("[Memory] PINECONE_API_KEY not set — long-term memory disabled.")
            return None

        try:
            from pinecone import Pinecone, ServerlessSpec
            pc = Pinecone(api_key=self.settings.pinecone_api_key)

            index_name = self.settings.pinecone_index_name
            existing = pc.list_indexes().names()  # Pinecone ≥7.x API
            if index_name not in existing:
                pc.create_index(
                    name=index_name,
                    dimension=384,  # MiniLM-L6 dimension
                    metric="cosine",
                    spec=ServerlessSpec(cloud="aws", region="us-east-1"),
                )
                logger.info(f"[Memory] Created Pinecone index: {index_name}")

            self._pinecone_index = pc.Index(index_name)
            logger.info(f"[Memory] Connected to Pinecone index: {index_name}")
            return self._pinecone_index
        except Exception as e:
            logger.error(f"[Memory] Pinecone init failed: {e}")
            return None

    def _get_embedder(self):
        """Lazy-initialise embedding model."""
        if self._embedder is not None:
            return self._embedder
        try:
            from backend.llm.factory import create_embedding_model
            self._embedder = create_embedding_model(self.settings)
            return self._embedder
        except Exception as e:
            logger.error(f"[Memory] Embedder init failed: {e}")
            return None

    def store_long_term(
        self,
        content: str,
        session_id: str,
        memory_type: str = "conversation",
        metadata: Optional[dict] = None,
    ) -> bool:
        """
        Store a memory entry in Pinecone.

        Args:
            content: Text to remember
            session_id: Conversation session identifier
            memory_type: 'conversation' | 'fact' | 'preference' | 'task_result'
            metadata: Additional metadata dict

        Returns:
            True if stored successfully
        """
        index = self._get_pinecone_index()
        embedder = self._get_embedder()

        if index is None or embedder is None:
            logger.debug("[Memory] Long-term storage unavailable — skipping.")
            return False

        try:
            embedding = embedder.embed_query(content)
            mem_id = hashlib.md5(
                f"{session_id}:{content[:100]}:{datetime.now(timezone.utc).isoformat()}".encode()
            ).hexdigest()

            index.upsert(
                vectors=[{
                    "id": mem_id,
                    "values": embedding,
                    "metadata": {
                        "content": content[:1000],
                        "session_id": session_id,
                        "memory_type": memory_type,
                        "timestamp": datetime.now(timezone.utc).isoformat(),
                        **(metadata or {}),
                    },
                }],
                namespace="memory",
            )
            logger.debug(f"[Memory] Stored long-term memory: {mem_id[:8]}...")
            return True
        except Exception as e:
            logger.error(f"[Memory] Store failed: {e}")
            return False

    def retrieve_long_term(
        self,
        query: str,
        session_id: Optional[str] = None,
        top_k: int = 5,
        memory_type: Optional[str] = None,
    ) -> list[dict]:
        """
        Retrieve relevant long-term memories by semantic similarity.

        Args:
            query: Query text to match against stored memories
            session_id: Filter by session (None = search all)
            top_k: Number of results to return
            memory_type: Filter by memory type

        Returns:
            List of memory dicts with content, score, metadata
        """
        index = self._get_pinecone_index()
        embedder = self._get_embedder()

        if index is None or embedder is None:
            return []

        try:
            embedding = embedder.embed_query(query)

            filter_dict: dict = {}
            if session_id:
                filter_dict["session_id"] = {"$eq": session_id}
            if memory_type:
                filter_dict["memory_type"] = {"$eq": memory_type}

            results = index.query(
                vector=embedding,
                top_k=top_k,
                namespace="memory",
                include_metadata=True,
                filter=filter_dict if filter_dict else None,
            )

            memories = []
            for match in results.get("matches", []):
                if match["score"] > 0.6:  # relevance threshold
                    memories.append({
                        "content": match["metadata"].get("content", ""),
                        "score": round(match["score"], 3),
                        "session_id": match["metadata"].get("session_id", ""),
                        "memory_type": match["metadata"].get("memory_type", ""),
                        "timestamp": match["metadata"].get("timestamp", ""),
                    })

            logger.info(f"[Memory] Retrieved {len(memories)} long-term memories")
            return memories

        except Exception as e:
            logger.error(f"[Memory] Retrieval failed: {e}")
            return []

    def delete_session_memory(self, session_id: str) -> bool:
        """Delete all Pinecone memories for a given session."""
        index = self._get_pinecone_index()
        if index is None:
            return False
        try:
            index.delete(
                filter={"session_id": {"$eq": session_id}},
                namespace="memory",
            )
            logger.info(f"[Memory] Deleted memories for session: {session_id}")
            return True
        except Exception as e:
            logger.error(f"[Memory] Delete failed: {e}")
            return False

    def get_stats(self) -> dict:
        """Return memory statistics."""
        index = self._get_pinecone_index()
        stats: dict = {
            "short_term_count": len(self._short_term),
            "long_term_available": index is not None,
        }
        if index:
            try:
                info = index.describe_index_stats()
                ns = info.get("namespaces", {}).get("memory", {})
                stats["long_term_count"] = ns.get("vector_count", 0)
            except Exception:
                stats["long_term_count"] = "unknown"
        return stats


# ----- Graph node functions -----

async def run_memory_agent(state) -> dict:
    """
    LangGraph node: Load relevant long-term memories into state,
    then store the current exchange for future retrieval.
    """
    from backend.config import get_settings
    settings = get_settings()
    manager = MemoryManager(settings)

    # Retrieve relevant past memories
    long_term = manager.retrieve_long_term(
        query=state["user_input"],
        session_id=state.get("session_id", ""),
        top_k=3,
    )

    # Store current user input as a memory
    manager.store_long_term(
        content=state["user_input"],
        session_id=state.get("session_id", ""),
        memory_type="conversation",
    )

    return {
        **state,
        "long_term_memory": long_term,
        "short_term_memory": state.get("short_term_memory", []),
    }
