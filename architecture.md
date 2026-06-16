# AgentForge AI — Architecture Documentation

## System Overview

AgentForge AI is a production-grade autonomous agent platform combining:
- **LangGraph** multi-agent workflow with 8 nodes
- **Hybrid RAG**: Pinecone (vector) + Neo4j (graph)
- **API Key Auth**: shareable keys with SHA-256 hashing
- **LangSmith** observability
- **Streamlit** frontend

---

## LangGraph Agent Workflow

```
START
  │
  ▼
memory_load          ← semantic retrieval of past sessions from Pinecone
  │
  ▼
intent_analyzer      ← classify: research | document_qa | analysis | multi_step | …
  │
  ▼
planner              ← decompose goal into ordered atomic subtasks
  │
  ├─(human approval required)──► human_checkpoint ──(rejected)──► END
  │
  ▼
researcher           ← Tavily web search + LLM synthesis
  │
  ├─(document_qa / report)──► rag_agent  ← HYBRID: Pinecone + Neo4j
  │
  ▼
task_executor        ← execute subtasks with tools (calculator, file I/O, LLM)
  │◄────────────────────────────────── (loop until all plan tasks done)
  │
  ▼
verifier             ← score accuracy/completeness/relevance/clarity (0-10)
  │                    detect hallucinations against grounding context
  │
  ├─(failed + retries remain)──► retry_increment ──► task_executor
  │
  ▼
memory_save          ← persist Q&A to Pinecone long-term memory namespace
  │
  ▼
END
```

---

## Graph RAG Architecture

### Ingestion Pipeline (per uploaded document)

```
File (PDF / TXT / DOCX)
    │
    ├──────────────────────────────────────────────────────────────┐
    │  VECTOR BRANCH                       GRAPH BRANCH            │
    │                                                               │
    ▼                                                               ▼
 Loader (pypdf / docx / text)          Same text chunks
    │                                       │
    ▼                                       ▼
 RecursiveCharacterTextSplitter        LLM Entity Extraction
 (chunk=1000, overlap=200)             ┌─────────────────────┐
    │                                  │ entities:            │
    ▼                                  │   Person, Org, Tech  │
 HuggingFace Embeddings                │ relations:           │
 (all-MiniLM-L6-v2, dim=384)          │   A -[VERB]→ B       │
    │                                  └─────────────────────┘
    ▼                                       │
 Pinecone Upsert                            ▼
 namespace="knowledge"                 Neo4j MERGE
    │                                  (Entity nodes + RELATES edges)
    ▼                                       │
 Vector index ready                    Graph index ready
    └──────────────────────────────────────┘
```

### Retrieval Pipeline (at query time)

```
User Query
    │
    ├─────────────────────────────────────────┐
    │  VECTOR PATH                  GRAPH PATH │
    │                                          │
    ▼                                          ▼
 Embed query                        Extract keywords
    │                                (stopword filter)
    ▼                                          │
 Pinecone cosine search             Neo4j Cypher MATCH
 (top_k=5, threshold=0.4)           (entity name CONTAINS keyword)
    │                                          │
    ▼                                          ▼
 Scored document chunks             Entity nodes + their neighbors
    │                                (1-hop relationship traversal)
    └──────────────────┬───────────────────────┘
                       ▼
              Context Fusion
              ┌─────────────────────────────────────┐
              │ Vector chunks   (semantic content)   │
              │ Graph entities  (relationship facts) │
              └─────────────────────────────────────┘
                       │
                       ▼
                    LLM Answer
              (grounded in both sources)
```

---

## API Key Authentication

```
Owner (you)
    │
    │  MASTER_API_KEY (in .env, never shared)
    │
    ├── POST /auth/keys  → creates agf_xxxx
    │                       stored as SHA-256(agf_xxxx) in data/api_keys.json
    │
    └── shares agf_xxxx with anyone

Shared User
    │
    │  X-API-Key: agf_xxxx  (in every request header)
    │
    ▼
require_api_key dependency
    │
    ├── compute SHA-256(agf_xxxx)
    ├── lookup in key store
    ├── check active == True
    └── ✓ pass / ✗ 403

Owner revokes:
    DELETE /auth/keys/{key_id}  → sets active=False  → immediate effect
```

### Key Store Schema (`data/api_keys.json`)

```json
{
  "kid_abc123": {
    "key_id":     "kid_abc123",
    "key_hash":   "<sha256 — never the raw key>",
    "label":      "Alice testing",
    "created_by": "owner",
    "created_at": "2026-06-15T12:00:00+00:00",
    "active":     true,
    "last_used":  "2026-06-15T14:23:00+00:00",
    "use_count":  42
  }
}
```

---

## Technology Stack

| Component | Technology | Version |
|-----------|-----------|---------|
| Agent Framework | LangGraph | 1.2.5 |
| LLM Chains | LangChain | 1.3.9 |
| LLM Providers | Groq / OpenAI / Gemini | — |
| Vector Store | Pinecone | 7.3.0 |
| Graph Database | Neo4j | 6.2.0 (driver) |
| Embeddings | HuggingFace all-MiniLM-L6-v2 | — |
| Web Search | Tavily | — |
| Backend | FastAPI + Uvicorn | 0.115.6 |
| Frontend | Streamlit | 1.58.0 |
| Observability | LangSmith | — |
| Auth | Custom API Key (SHA-256) | — |
| Container | Docker + Compose | — |
| Testing | pytest + pytest-asyncio | 93 tests |

---

## Security Architecture

| Layer | Mechanism |
|-------|-----------|
| API authentication | X-API-Key header, SHA-256 hashed key store |
| Master vs shared keys | Separate dependency `require_master_key` for admin ops |
| Input validation | Length limits, regex injection detection, filename sanitization |
| Rate limiting | slowapi 100 req/hour per IP |
| Container security | Non-root user, multi-stage Docker build |
| Secret storage | Keys in `.env` (gitignored), key hashes in `data/` (gitignored) |
| CORS | Configurable origin whitelist |

---

## Production Scaling Strategy

### Stateless Horizontal Scaling
- FastAPI workers are stateless — session state in Pinecone, not in-process
- Scale with `--workers N` (set to `CPU × 2`)
- Put a load balancer (nginx / AWS ALB) in front

### Neo4j Scaling
- Start with Neo4j AuraDB Free (cloud, 50K nodes)
- Scale to AuraDB Professional for larger graphs
- Enable Neo4j Bloom for visual exploration

### Pinecone Scaling
- Serverless tier scales automatically
- Upgrade pod type for higher QPS requirements

### Key Store Scaling
- `data/api_keys.json` works for ≤1000 keys
- For larger deployments, replace `_load_store`/`_save_store` with PostgreSQL or Redis

---

## How This Demonstrates GenAI Engineer Skills

| Skill | Evidence |
|-------|---------|
| **Agent Architecture** | 8-node LangGraph graph, conditional edges, retry loops, HITL |
| **Hybrid RAG** | Pinecone + Neo4j fused context, parallel async retrieval |
| **Graph RAG** | LLM entity extraction, Neo4j MERGE/MATCH Cypher, relationship-aware answers |
| **API Key System** | SHA-256 hashing, revocation, use tracking, master vs shared key separation |
| **LLM Abstraction** | Factory pattern, 3 providers, zero-code switching via env var |
| **Observability** | LangSmith tracing, structured logs, execution trace in every API response |
| **Production Deploy** | Multi-stage Dockerfile, Compose with Neo4j service, health checks |
| **Security** | Prompt injection detection, hashed key storage, non-root containers |
| **Testing** | 93 tests: unit, async, integration, endpoint auth, evaluation |
| **Graceful Degradation** | Neo4j optional, Pinecone optional, mock search fallback |
