"""
AgentForge AI — RAG Agent
Retrieves relevant chunks from Pinecone (vector) AND entities from
Neo4j (graph), then fuses both contexts for LLM generation.
"""

import asyncio
import logging
from datetime import datetime, timezone

from langchain_core.messages import AIMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate

from backend.config import get_settings
from backend.graph.state import AgentState
from backend.llm.factory import create_llm
from backend.rag.retriever import get_retriever
from backend.rag.graph_rag import get_graph_rag_manager

logger = logging.getLogger(__name__)


RAG_SYSTEM_PROMPT = """You are a precise question-answering agent with access to two knowledge sources.

VECTOR KNOWLEDGE BASE (semantic chunks):
{vector_context}

GRAPH KNOWLEDGE BASE (entity relationships):
{graph_context}

INSTRUCTIONS:
- Synthesise both sources to give the most complete answer
- If the vector context directly answers the question, lead with that
- Use graph context to add entity relationships and connections
- If neither source contains relevant information, say so explicitly
- Never hallucinate — only state what the context supports
- Structure your response clearly with facts and sources

User Question: {question}"""


async def run_rag_agent(state: AgentState) -> AgentState:
    """
    Node: Hybrid retrieval — Pinecone vector search + Neo4j graph traversal.

    Pipeline:
        Query
         ├─► Pinecone embedding search   (async)
         └─► Neo4j graph keyword search  (sync, non-blocking via executor)
               ↓
         Fused context → LLM Generation
    """
    settings = get_settings()
    query = state.get("current_task") or state["user_input"]

    logger.info(f"[RAGAgent] Hybrid retrieval for: '{query[:80]}'")

    # ── Run vector + graph retrieval concurrently ──────────────────────────
    vector_docs, graph_entities, retrieval_error = await _parallel_retrieve(
        query, settings
    )

    # ── Generate answer with fused context ────────────────────────────────
    llm = create_llm(settings)
    graph_mgr = get_graph_rag_manager(settings)

    vector_context = _format_vector_context(vector_docs)
    graph_context  = graph_mgr.format_graph_context(graph_entities) if graph_entities else ""

    has_context = bool(vector_context or graph_context)

    if has_context:
        prompt = ChatPromptTemplate.from_messages([
            SystemMessage(content=RAG_SYSTEM_PROMPT.format(
                vector_context=vector_context or "No vector results found.",
                graph_context=graph_context   or "No graph results found.",
                question=query,
            )),
        ])
        chain   = prompt | llm
        resp    = await chain.ainvoke({})
        rag_answer = resp.content

        sources = list({d["source"] for d in vector_docs})
        graph_entity_names = [e["entity"] for e in graph_entities[:5]]

        display_msg = (
            f"📚 **Hybrid RAG Complete**\n\n"
            f"🔷 Vector chunks: {len(vector_docs)} | "
            f"🔶 Graph entities: {len(graph_entities)}\n\n"
        )
        if sources:
            display_msg += "**Sources:** " + ", ".join(sources[:5]) + "\n"
        if graph_entity_names:
            display_msg += "**Entities:** " + ", ".join(graph_entity_names) + "\n"
        display_msg += f"\n**Answer:**\n{rag_answer[:600]}{'...' if len(rag_answer) > 600 else ''}"
    else:
        rag_answer = (
            "No relevant information found in the knowledge base. "
            + (f"Error: {retrieval_error}" if retrieval_error else
               "Upload documents or connect Neo4j to populate the knowledge base.")
        )
        display_msg = f"📚 **Knowledge Base**: {rag_answer}"

    trace_entry = {
        "node":            "rag_agent",
        "timestamp":       datetime.now(timezone.utc).isoformat(),
        "query":           query,
        "vector_docs":     len(vector_docs),
        "graph_entities":  len(graph_entities),
        "neo4j_available": get_graph_rag_manager(settings).is_available(),
        "error":           retrieval_error,
    }

    return {
        **state,
        "rag_context":       state.get("rag_context", []) + vector_docs,
        "graph_rag_context": state.get("graph_rag_context", []) + graph_entities,
        "draft_answer":      rag_answer if has_context else state.get("draft_answer"),
        "execution_trace":   state.get("execution_trace", []) + [trace_entry],
        "messages":          state.get("messages", []) + [AIMessage(content=display_msg)],
    }


# ── helpers ───────────────────────────────────────────────────────────────────

async def _parallel_retrieve(query: str, settings) -> tuple[list, list, str | None]:
    """
    Run Pinecone vector search and Neo4j graph search concurrently.
    Returns (vector_docs, graph_entities, error_string_or_None).
    """
    error = None

    async def _vector():
        try:
            retriever = get_retriever(settings)
            docs = await retriever.ainvoke(query)
            return [
                {
                    "content":  doc.page_content,
                    "metadata": doc.metadata,
                    "source":   doc.metadata.get("source", "unknown"),
                }
                for doc in docs
            ]
        except Exception as e:
            logger.warning(f"[RAGAgent] Vector retrieval failed: {e}")
            return []

    async def _graph():
        try:
            loop    = asyncio.get_event_loop()
            mgr     = get_graph_rag_manager(settings)
            # graph query is sync (neo4j driver); run in thread pool
            results = await loop.run_in_executor(None, mgr.query_graph, query)
            return results
        except Exception as e:
            logger.warning(f"[RAGAgent] Graph retrieval failed: {e}")
            return []

    vector_docs, graph_entities = await asyncio.gather(_vector(), _graph())
    return vector_docs, graph_entities, None


def _format_vector_context(docs: list[dict], max_chars: int = 3000) -> str:
    """Format Pinecone docs into LLM context block."""
    if not docs:
        return ""
    sections, total = [], 0
    for i, doc in enumerate(docs, 1):
        content = doc["content"]
        source  = doc["source"]
        if total + len(content) > max_chars:
            remaining = max_chars - total
            if remaining > 100:
                content = content[:remaining] + "..."
            else:
                break
        sections.append(f"[Chunk {i} | {source}]\n{content}")
        total += len(content)
    return "\n\n---\n\n".join(sections)
