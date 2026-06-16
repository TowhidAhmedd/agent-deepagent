"""
AgentForge AI — RAG Ingestion Pipeline
Loads documents → chunks → embeds → upserts into Pinecone.
Supports: PDF, TXT, DOCX, MD
"""

import hashlib
import logging
import os
from pathlib import Path
from typing import Optional

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

logger = logging.getLogger(__name__)


class DocumentIngestionPipeline:
    """
    End-to-end pipeline for ingesting documents into the RAG knowledge base.

    Flow:
        File → Loader → Chunker → Embedder → Pinecone
    """

    def __init__(self, settings=None):
        if settings is None:
            from backend.config import get_settings
            settings = get_settings()
        self.settings = settings
        self._embedder = None
        self._index = None

    def _get_embedder(self):
        if self._embedder is None:
            from backend.llm.factory import create_embedding_model
            self._embedder = create_embedding_model(self.settings)
        return self._embedder

    def _get_index(self):
        """Lazy-init Pinecone index, creating it if needed."""
        if self._index is not None:
            return self._index

        if not self.settings.pinecone_api_key:
            raise RuntimeError("PINECONE_API_KEY not configured.")

        from pinecone import Pinecone, ServerlessSpec

        pc = Pinecone(api_key=self.settings.pinecone_api_key)
        index_name = self.settings.pinecone_index_name
        # Pinecone ≥7.x: list_indexes() returns IndexList with .names() method
        existing = pc.list_indexes().names()

        if index_name not in existing:
            logger.info(f"[Ingestion] Creating Pinecone index: {index_name}")
            pc.create_index(
                name=index_name,
                dimension=384,
                metric="cosine",
                spec=ServerlessSpec(cloud="aws", region="us-east-1"),
            )

        self._index = pc.Index(index_name)
        logger.info(f"[Ingestion] Connected to Pinecone index: {index_name}")
        return self._index

    # ------------------------------------------------------------------ #
    #  Public API
    # ------------------------------------------------------------------ #

    async def ingest_file(self, file_path: str, source_name: Optional[str] = None) -> dict:
        """
        Ingest a single file into the knowledge base.

        Args:
            file_path: Path to the file
            source_name: Human-readable source label (defaults to filename)

        Returns:
            Ingestion stats dict
        """
        path = Path(file_path)
        if not path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")

        source = source_name or path.name
        logger.info(f"[Ingestion] Processing: {source}")

        # Step 1 — Load
        raw_docs = self._load_file(path, source)
        logger.info(f"[Ingestion] Loaded {len(raw_docs)} document pages/sections")

        # Step 2 — Chunk
        chunks = self._chunk_documents(raw_docs)
        logger.info(f"[Ingestion] Created {len(chunks)} chunks")

        # Step 3 — Embed & Upsert into Pinecone
        count = await self._embed_and_upsert(chunks, source)
        logger.info(f"[Ingestion] Upserted {count} vectors to Pinecone")

        # Step 4 — Graph RAG: extract entities and store in Neo4j
        graph_stats = {"entities": 0, "relations": 0, "status": "skipped"}
        try:
            from backend.rag.graph_rag import get_graph_rag_manager
            from backend.llm.factory import create_llm
            graph_mgr = get_graph_rag_manager(self.settings)
            if graph_mgr.is_available():
                llm = create_llm(self.settings, temperature=0.0)
                # Process first 5 chunks for entity extraction (cost control)
                combined_text = "\n\n".join(c.page_content for c in chunks[:5])
                graph_stats = await graph_mgr.extract_and_store(
                    text=combined_text,
                    source=source,
                    llm=llm,
                )
                logger.info(f"[Ingestion] Graph RAG: {graph_stats}")
            else:
                graph_stats["status"] = "neo4j_not_configured"
        except Exception as e:
            logger.warning(f"[Ingestion] Graph RAG extraction failed (non-fatal): {e}")
            graph_stats["status"] = f"error: {str(e)[:100]}"

        return {
            "source": source,
            "pages_loaded": len(raw_docs),
            "chunks_created": len(chunks),
            "vectors_upserted": count,
            "graph_entities": graph_stats.get("entities", 0),
            "graph_relations": graph_stats.get("relations", 0),
            "graph_status": graph_stats.get("status", "unknown"),
            "status": "success",
        }

    async def ingest_text(
        self,
        text: str,
        source_name: str = "manual_input",
        metadata: Optional[dict] = None,
    ) -> dict:
        """Ingest raw text string directly."""
        doc = Document(
            page_content=text,
            metadata={"source": source_name, **(metadata or {})},
        )
        chunks = self._chunk_documents([doc])
        count = await self._embed_and_upsert(chunks, source_name)
        return {
            "source": source_name,
            "chunks_created": len(chunks),
            "vectors_upserted": count,
            "status": "success",
        }

    def delete_source(self, source_name: str) -> bool:
        """Remove all vectors from Pinecone AND entities from Neo4j for a source."""
        pinecone_ok = False
        graph_ok    = False

        # Delete from Pinecone
        try:
            index = self._get_index()
            index.delete(
                filter={"source": {"$eq": source_name}},
                namespace="knowledge",
            )
            logger.info(f"[Ingestion] Deleted Pinecone vectors for source: {source_name}")
            pinecone_ok = True
        except Exception as e:
            logger.error(f"[Ingestion] Pinecone delete failed: {e}")

        # Delete from Neo4j
        try:
            from backend.rag.graph_rag import get_graph_rag_manager
            graph_mgr = get_graph_rag_manager(self.settings)
            graph_ok = graph_mgr.delete_source(source_name)
        except Exception as e:
            logger.warning(f"[Ingestion] Graph delete failed (non-fatal): {e}")

        return pinecone_ok or graph_ok

    def get_index_stats(self) -> dict:
        """Return current Pinecone index statistics."""
        try:
            index = self._get_index()
            stats = index.describe_index_stats()
            ns = stats.get("namespaces", {}).get("knowledge", {})
            return {
                "total_vectors": stats.get("total_vector_count", 0),
                "knowledge_vectors": ns.get("vector_count", 0),
                "dimension": stats.get("dimension", 0),
            }
        except Exception as e:
            return {"error": str(e)}

    # ------------------------------------------------------------------ #
    #  Private helpers
    # ------------------------------------------------------------------ #

    def _load_file(self, path: Path, source: str) -> list[Document]:
        """Route to the appropriate loader based on extension."""
        ext = path.suffix.lower()

        try:
            if ext == ".pdf":
                return self._load_pdf(path, source)
            elif ext in (".txt", ".md"):
                return self._load_text(path, source)
            elif ext in (".docx", ".doc"):
                return self._load_docx(path, source)
            else:
                raise ValueError(f"Unsupported file type: {ext}")
        except Exception as e:
            logger.error(f"[Ingestion] Load failed for {path.name}: {e}")
            raise

    def _load_pdf(self, path: Path, source: str) -> list[Document]:
        from pypdf import PdfReader
        reader = PdfReader(str(path))
        docs = []
        for i, page in enumerate(reader.pages):
            text = page.extract_text()
            if text and text.strip():
                docs.append(Document(
                    page_content=text.strip(),
                    metadata={"source": source, "page": i + 1, "type": "pdf"},
                ))
        return docs

    def _load_text(self, path: Path, source: str) -> list[Document]:
        content = path.read_text(encoding="utf-8", errors="replace")
        return [Document(
            page_content=content,
            metadata={"source": source, "type": "text"},
        )]

    def _load_docx(self, path: Path, source: str) -> list[Document]:
        from docx import Document as DocxDocument
        doc = DocxDocument(str(path))
        paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        content = "\n\n".join(paragraphs)
        return [Document(
            page_content=content,
            metadata={"source": source, "type": "docx"},
        )]

    def _chunk_documents(self, docs: list[Document]) -> list[Document]:
        """Split documents into overlapping chunks."""
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.settings.chunk_size,
            chunk_overlap=self.settings.chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
            length_function=len,
        )
        return splitter.split_documents(docs)

    async def _embed_and_upsert(self, chunks: list[Document], source: str) -> int:
        """Embed chunks and upsert to Pinecone in batches."""
        if not chunks:
            return 0

        embedder = self._get_embedder()
        index = self._get_index()

        batch_size = 100
        total_upserted = 0

        for i in range(0, len(chunks), batch_size):
            batch = chunks[i: i + batch_size]
            texts = [c.page_content for c in batch]

            try:
                embeddings = embedder.embed_documents(texts)
            except Exception as e:
                logger.error(f"[Ingestion] Embedding batch {i} failed: {e}")
                continue

            vectors = []
            for j, (chunk, embedding) in enumerate(zip(batch, embeddings)):
                chunk_id = hashlib.md5(
                    f"{source}:{i + j}:{chunk.page_content[:50]}".encode()
                ).hexdigest()

                vectors.append({
                    "id": chunk_id,
                    "values": embedding,
                    "metadata": {
                        "content": chunk.page_content[:1000],
                        "source": source,
                        "chunk_index": i + j,
                        **{k: v for k, v in chunk.metadata.items() if k != "source"},
                    },
                })

            try:
                index.upsert(vectors=vectors, namespace="knowledge")
                total_upserted += len(vectors)
            except Exception as e:
                logger.error(f"[Ingestion] Pinecone upsert batch {i} failed: {e}")

        return total_upserted
