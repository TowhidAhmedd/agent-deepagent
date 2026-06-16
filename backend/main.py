"""
AgentForge AI — FastAPI Application
=====================================
REST API with:
  • API Key authentication  (X-API-Key header)
  • Graph RAG stats endpoint
  • Key management endpoints (create / list / revoke)
  • All original endpoints unchanged

Endpoints
---------
  System
    GET  /health
    GET  /stats                    ← includes Neo4j graph stats

  Auth / Key Management  (master key required)
    POST   /auth/keys              ← create a shareable key
    GET    /auth/keys              ← list all keys
    DELETE /auth/keys/{key_id}     ← revoke a key

  Agent
    POST /chat                     ← run autonomous agent

  Knowledge Base
    POST   /upload                 ← ingest document (vector + graph)
    GET    /documents
    DELETE /documents/{name}

  Memory
    GET    /memory
    DELETE /memory
"""

import logging
import os
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from slowapi.util import get_remote_address

from backend.auth.api_key_auth import (
    create_api_key,
    list_api_keys,
    require_api_key,
    require_master_key,
    revoke_api_key,
)
from backend.config import get_settings
from backend.graph.workflow import get_agent_graph
from backend.memory.memory import MemoryManager
from backend.rag.graph_rag import get_graph_rag_manager
from backend.rag.ingestion import DocumentIngestionPipeline
from backend.tools.file_tool import delete_document, list_documents
from backend.utils.logging import configure_logging
from backend.utils.security import (
    sanitize_filename,
    validate_session_id,
    validate_user_input,
)

# ── bootstrap ─────────────────────────────────────────────────────────────────

settings = get_settings()
configure_logging(level=settings.log_level)
logger = logging.getLogger(__name__)

Path(settings.upload_dir).mkdir(parents=True, exist_ok=True)
Path(f"{settings.upload_dir}/reports").mkdir(parents=True, exist_ok=True)
Path("data").mkdir(parents=True, exist_ok=True)   # for api_keys.json

if settings.langchain_api_key:
    os.environ["LANGCHAIN_TRACING_V2"]  = settings.langchain_tracing_v2
    os.environ["LANGCHAIN_API_KEY"]     = settings.langchain_api_key
    os.environ["LANGCHAIN_PROJECT"]     = settings.langchain_project
    os.environ["LANGCHAIN_ENDPOINT"]    = settings.langchain_endpoint
    logger.info(f"[LangSmith] Tracing enabled: {settings.langchain_project}")


# ── auth helper ───────────────────────────────────────────────────────────────

def _maybe_auth():
    """
    Returns require_api_key dependency when REQUIRE_API_KEY=true,
    otherwise returns a no-op dependency so open mode still works.
    """
    if settings.require_api_key:
        return Depends(require_api_key)
    # No-op: always passes
    async def _open():
        return "open"
    return Depends(_open)


# ── lifespan ──────────────────────────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(f"🚀 {settings.app_name} v{settings.app_version} starting...")
    # Pre-warm agent graph
    try:
        get_agent_graph()
        logger.info("✅ Agent graph ready")
    except Exception as e:
        logger.error(f"⚠️ Graph warm-up failed: {e}")
    # Check Neo4j
    try:
        mgr = get_graph_rag_manager(settings)
        if mgr.is_available():
            logger.info("✅ Neo4j Graph RAG connected")
        else:
            logger.info("ℹ️  Neo4j not configured — Graph RAG disabled")
    except Exception as e:
        logger.warning(f"⚠️ Neo4j check failed: {e}")
    yield
    logger.info("👋 Shutdown complete")


# ── app ───────────────────────────────────────────────────────────────────────

limiter = Limiter(key_func=get_remote_address)

app = FastAPI(
    title="AgentForge AI",
    description=(
        "Autonomous Deep Agent Platform — Multi-agent, Graph RAG, API Key Auth\n\n"
        "**Authentication:** Add `X-API-Key: <your-key>` header when "
        "`REQUIRE_API_KEY=true` in .env."
    ),
    version=settings.app_version,
    lifespan=lifespan,
)

app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],   # restrict to your domain in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Pydantic models ───────────────────────────────────────────────────────────

class ChatRequest(BaseModel):
    query: str       = Field(..., min_length=1, max_length=4000)
    session_id: Optional[str] = Field(None)
    stream: bool     = Field(False)


class ChatResponse(BaseModel):
    session_id:      str
    final_answer:    str
    execution_trace: list[dict]
    messages:        list[str]
    token_usage:     dict


class UploadResponse(BaseModel):
    filename:         str
    source_name:      str
    chunks_created:   int
    vectors_upserted: int
    graph_entities:   int
    graph_relations:  int
    graph_status:     str
    status:           str


class HealthResponse(BaseModel):
    status:                str
    version:               str
    llm_provider:          str
    model:                 str
    pinecone_configured:   bool
    neo4j_configured:      bool
    langsmith_configured:  bool
    api_key_auth_enabled:  bool


class CreateKeyRequest(BaseModel):
    label: str = Field(..., min_length=1, max_length=120,
                       description="Human-readable label, e.g. 'Towhid friend'")


# ══════════════════════════════════════════════════════════════════════════════
#  System endpoints  (no auth required)
# ══════════════════════════════════════════════════════════════════════════════

@app.get("/health", response_model=HealthResponse, tags=["System"])
async def health_check():
    """Service health — no key required."""
    mgr = get_graph_rag_manager(settings)
    return HealthResponse(
        status               = "healthy",
        version              = settings.app_version,
        llm_provider         = settings.llm_provider,
        model                = settings.model_name,
        pinecone_configured  = bool(settings.pinecone_api_key),
        neo4j_configured     = bool(settings.neo4j_uri),
        langsmith_configured = bool(settings.langchain_api_key),
        api_key_auth_enabled = settings.require_api_key,
    )


@app.get("/stats", tags=["System"])
async def get_stats(_auth=_maybe_auth()):
    """Platform statistics including Graph RAG."""
    # Pinecone stats
    try:
        pipeline = DocumentIngestionPipeline(settings)
        vector_stats = pipeline.get_index_stats()
    except Exception:
        vector_stats = {"error": "Pinecone not configured"}

    # Neo4j stats
    mgr = get_graph_rag_manager(settings)
    graph_stats = mgr.get_stats()

    return {
        "documents_on_disk": len(list_documents(settings.upload_dir)),
        "vector_store":      vector_stats,
        "graph_store":       graph_stats,
        "llm_provider":      settings.llm_provider,
        "model":             settings.model_name,
        "embedding_model":   settings.embedding_model,
        "api_key_auth":      settings.require_api_key,
    }


# ══════════════════════════════════════════════════════════════════════════════
#  Auth / Key Management  (master key only)
# ══════════════════════════════════════════════════════════════════════════════

@app.post("/auth/keys", tags=["Auth"])
async def create_key(
    body: CreateKeyRequest,
    _master: str = Depends(require_master_key),
):
    """
    Create a new shareable API key.

    Requires **master key** in `X-API-Key` header.

    The raw key is returned **once** — save it immediately.
    Future calls only show the key ID, never the raw key.
    """
    result = create_api_key(label=body.label, created_by="owner")
    return {
        **result,
        "usage": f"Add header: X-API-Key: {result['key']}",
        "warning": "Save this key now — it will never be shown again.",
    }


@app.get("/auth/keys", tags=["Auth"])
async def list_keys(_master: str = Depends(require_master_key)):
    """List all API keys (key IDs and labels only — never raw keys)."""
    return {"keys": list_api_keys(), "count": len(list_api_keys())}


@app.delete("/auth/keys/{key_id}", tags=["Auth"])
async def revoke_key(
    key_id: str,
    _master: str = Depends(require_master_key),
):
    """
    Revoke a key by its key_id.  The key stops working immediately.
    The record is kept for audit purposes.
    """
    ok = revoke_api_key(key_id)
    if not ok:
        raise HTTPException(status_code=404, detail=f"Key '{key_id}' not found.")
    return {"key_id": key_id, "status": "revoked"}


# ══════════════════════════════════════════════════════════════════════════════
#  Agent endpoint
# ══════════════════════════════════════════════════════════════════════════════

@app.post("/chat", response_model=ChatResponse, tags=["Agent"])
@limiter.limit(f"{settings.api_rate_limit}/hour")
async def chat(
    request: Request,
    body: ChatRequest,
    _auth=_maybe_auth(),
):
    """
    Run the autonomous agent on a user query.

    **Authentication:** `X-API-Key` header required when `REQUIRE_API_KEY=true`.
    """
    valid, err = validate_user_input(body.query)
    if not valid:
        raise HTTPException(status_code=400, detail=err)

    session_id = body.session_id or str(uuid.uuid4())
    valid_sid, err_sid = validate_session_id(session_id)
    if not valid_sid:
        raise HTTPException(status_code=400, detail=err_sid)

    logger.info(f"[/chat] session={session_id} query='{body.query[:80]}'")

    initial_state = {
        "user_input":           body.query,
        "session_id":           session_id,
        "messages":             [],
        "intent":               None,
        "plan":                 [],
        "current_task":         None,
        "completed_tasks":      [],
        "search_results":       [],
        "rag_context":          [],
        "graph_rag_context":    [],
        "tool_calls":           [],
        "tool_results":         [],
        "short_term_memory":    [],
        "long_term_memory":     [],
        "draft_answer":         None,
        "final_answer":         None,
        "verification_passed":  False,
        "verification_feedback":None,
        "retry_count":          0,
        "error":                None,
        "requires_human_approval": False,
        "human_approved":       None,
        "execution_trace":      [],
        "token_usage":          {},
    }

    try:
        graph  = get_agent_graph()
        config = {"configurable": {"thread_id": session_id}}
        final  = await graph.ainvoke(initial_state, config=config)
    except Exception as e:
        logger.exception(f"[/chat] Agent failed: {e}")
        raise HTTPException(status_code=500, detail=f"Agent error: {e}")

    messages_text = [
        (m.content if hasattr(m, "content") else str(m))
        for m in final.get("messages", [])
    ]

    return ChatResponse(
        session_id      = session_id,
        final_answer    = final.get("final_answer") or "No answer generated.",
        execution_trace = final.get("execution_trace", []),
        messages        = messages_text,
        token_usage     = final.get("token_usage", {}),
    )


# ══════════════════════════════════════════════════════════════════════════════
#  Knowledge Base endpoints
# ══════════════════════════════════════════════════════════════════════════════

@app.post("/upload", response_model=UploadResponse, tags=["Knowledge Base"])
@limiter.limit("20/hour")
async def upload_document(
    request: Request,
    file: UploadFile = File(...),
    _auth=_maybe_auth(),
):
    """
    Upload a document → ingest into Pinecone (vector) + Neo4j (graph).
    Supported: PDF, TXT, DOCX, MD
    """
    allowed = {".pdf", ".txt", ".docx", ".doc", ".md"}
    filename = sanitize_filename(file.filename or "upload")
    ext = Path(filename).suffix.lower()

    if ext not in allowed:
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported type '{ext}'. Allowed: {', '.join(allowed)}",
        )

    contents = await file.read()
    if len(contents) > settings.max_upload_size_mb * 1024 * 1024:
        raise HTTPException(
            status_code=413,
            detail=f"File too large. Max {settings.max_upload_size_mb} MB.",
        )

    save_path = Path(settings.upload_dir) / filename
    save_path.write_bytes(contents)
    logger.info(f"[/upload] Saved: {save_path} ({len(contents)} bytes)")

    try:
        pipeline = DocumentIngestionPipeline(settings)
        result   = await pipeline.ingest_file(str(save_path), source_name=filename)
    except Exception as e:
        logger.error(f"[/upload] Ingestion failed: {e}")
        return UploadResponse(
            filename=filename, source_name=filename,
            chunks_created=0, vectors_upserted=0,
            graph_entities=0, graph_relations=0,
            graph_status=f"error: {str(e)[:100]}",
            status=f"saved_but_ingestion_failed: {str(e)[:100]}",
        )

    return UploadResponse(
        filename         = filename,
        source_name      = result["source"],
        chunks_created   = result["chunks_created"],
        vectors_upserted = result["vectors_upserted"],
        graph_entities   = result.get("graph_entities", 0),
        graph_relations  = result.get("graph_relations", 0),
        graph_status     = result.get("graph_status", "skipped"),
        status           = result["status"],
    )


@app.get("/documents", tags=["Knowledge Base"])
async def list_documents_endpoint(_auth=_maybe_auth()):
    docs = list_documents(settings.upload_dir)
    return {"documents": docs, "count": len(docs)}


@app.delete("/documents/{source_name}", tags=["Knowledge Base"])
async def delete_document_endpoint(
    source_name: str,
    _auth=_maybe_auth(),
):
    """Remove document from disk, Pinecone, and Neo4j."""
    pinecone_deleted = False
    try:
        pipeline = DocumentIngestionPipeline(settings)
        pinecone_deleted = pipeline.delete_source(source_name)
    except Exception as e:
        logger.warning(f"[/documents] Delete failed: {e}")

    disk_deleted = False
    for doc in list_documents(settings.upload_dir):
        if doc["name"] == source_name:
            disk_deleted = delete_document(doc["path"])
            break

    if not disk_deleted and not pinecone_deleted:
        raise HTTPException(status_code=404, detail=f"'{source_name}' not found.")

    return {
        "source_name":      source_name,
        "disk_deleted":     disk_deleted,
        "pinecone_deleted": pinecone_deleted,
        "status":           "deleted",
    }


# ══════════════════════════════════════════════════════════════════════════════
#  Memory endpoints
# ══════════════════════════════════════════════════════════════════════════════

@app.get("/memory", tags=["Memory"])
async def get_memory(session_id: str, _auth=_maybe_auth()):
    valid, err = validate_session_id(session_id)
    if not valid:
        raise HTTPException(status_code=400, detail=err)
    manager  = MemoryManager(settings)
    memories = manager.retrieve_long_term("recent activity", session_id=session_id, top_k=10)
    return {"session_id": session_id, "memories": memories, "stats": manager.get_stats()}


@app.delete("/memory", tags=["Memory"])
async def clear_memory(session_id: str, _auth=_maybe_auth()):
    valid, err = validate_session_id(session_id)
    if not valid:
        raise HTTPException(status_code=400, detail=err)
    manager = MemoryManager(settings)
    deleted = manager.delete_session_memory(session_id)
    return {"session_id": session_id, "deleted": deleted,
            "status": "cleared" if deleted else "not_found_or_error"}


# ── entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "backend.main:app",
        host=settings.app_host,
        port=settings.app_port,
        reload=settings.debug,
        log_level=settings.log_level.lower(),
    )
