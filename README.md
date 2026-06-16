# 🤖 AgentForge AI — Autonomous Deep Agent Platform

> Enterprise-grade multi-agent system with **LangGraph**, **Graph RAG** (Neo4j + Pinecone), **API Key Auth**, web search, long-term memory, and full observability.

![Python](https://img.shields.io/badge/Python-3.11+-blue?logo=python)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115-green?logo=fastapi)
![LangGraph](https://img.shields.io/badge/LangGraph-1.2-purple)
![Neo4j](https://img.shields.io/badge/Neo4j-Graph%20RAG-blue)
![Pinecone](https://img.shields.io/badge/Pinecone-Vector%20DB-teal)
![Tests](https://img.shields.io/badge/Tests-93%20passed-brightgreen)
![Docker](https://img.shields.io/badge/Docker-ready-blue?logo=docker)

---

## 🎯 What It Does

Give AgentForge a complex goal like:

> *"Research quantum computing breakthroughs, analyze the uploaded papers, find relationships between key concepts, and generate a structured report."*

The agent autonomously:
1. **Classifies intent** — research / document_qa / analysis / multi_step
2. **Plans** — breaks into ordered subtasks
3. **Searches the web** — Tavily API
4. **Hybrid RAG retrieval** — Pinecone semantic search + Neo4j entity graph
5. **Executes tasks** — with calculator, file I/O, LLM reasoning tools
6. **Verifies quality** — scores accuracy, completeness, relevance; retries if low
7. **Remembers** — stores Q&A to long-term Pinecone memory
8. **Responds** — grounded, relationship-aware final answer

---

## 🏗️ Architecture

```
User Query
    │
    ▼
Memory Load ──────────── retrieve past context from Pinecone
    │
    ▼
Intent Analyzer ────────── research / document_qa / analysis / …
    │
    ▼
Planner ─────────────────── break into ordered subtasks
    │
    ├──(approval needed)──► Human Checkpoint
    │
    ▼
Researcher ──────────────── Tavily web search + LLM synthesis
    │
    ▼
RAG Agent ─────────────── HYBRID: Pinecone vector + Neo4j graph
    │                        ├─ Semantic chunk retrieval
    │                        └─ Entity relationship traversal
    ▼
Task Executor ───────────── loop: execute each subtask with tools
    │◄──────────────────────── (iterate until plan complete)
    ▼
Verifier ────────────────── score 0-10, detect hallucinations, retry
    │
    ▼
Memory Save ─────────────── persist Q&A to Pinecone
    │
    ▼
Final Answer
```

---

## 🔶 Graph RAG — How It Works

When you upload a document, the pipeline does **two things in parallel**:

| Step | Vector (Pinecone) | Graph (Neo4j) |
|------|-------------------|---------------|
| Ingest | Chunk → Embed → Store | Extract entities/relations with LLM → Store nodes/edges |
| Retrieve | Semantic similarity search | Keyword → entity lookup → multi-hop traversal |
| Output | Relevant text chunks | Entity names, types, and relationships |

At query time both results are **fused** into a single context for the LLM, producing answers that understand not just *what* documents say, but *how concepts relate*.

Neo4j is **optional** — without it the system falls back to vector-only RAG.

---

## 🔑 API Key Authentication

AgentForge supports **shareable API keys** so you can give access to others without exposing your own LLM or Pinecone credentials.

### How it works

```
You (owner)                    Anyone you share with
    │                                  │
    │  POST /auth/keys                 │  POST /chat
    │  X-API-Key: MASTER_KEY           │  X-API-Key: agf_xxxxxxxxxxxx
    │                                  │
    ▼                                  ▼
  agf_xxxxxxxxxxxx ──────────────► validated ✓
```

### Setup

```bash
# 1. Generate your master key (keep this secret — only you use it)
python -c "import secrets; print(secrets.token_hex(32))"

# 2. Add to .env
MASTER_API_KEY=<generated value>
REQUIRE_API_KEY=true   # enforce auth on all endpoints

# 3. Create a shareable key
curl -X POST http://localhost:8000/auth/keys \
  -H "X-API-Key: <your master key>" \
  -H "Content-Type: application/json" \
  -d '{"label": "Alice"}'
# → { "key": "agf_...", "key_id": "kid_..." }

# 4. Share the agf_... key with Alice
# Alice calls:
curl -X POST http://localhost:8000/chat \
  -H "X-API-Key: agf_..." \
  -d '{"query": "What is RAG?"}'

# 5. Revoke Alice's key anytime
curl -X DELETE http://localhost:8000/auth/keys/kid_... \
  -H "X-API-Key: <your master key>"
```

### Key security properties
- Raw keys are **never stored** — only SHA-256 hashes on disk
- Raw key shown **once** at creation — save it immediately
- Revocation takes effect **immediately**
- Use count and last-used timestamp tracked per key
- Master key lives only in your `.env` — never shared

---

## 📁 Project Structure

```
deep-agent-platform/
├── backend/
│   ├── main.py              # FastAPI app — all endpoints
│   ├── config.py            # Pydantic settings (env vars)
│   ├── agents/
│   │   ├── planner.py       # Intent analysis + task planning
│   │   ├── researcher.py    # Web search + synthesis
│   │   ├── rag_agent.py     # Hybrid vector + graph retrieval ← NEW
│   │   ├── executor.py      # Task execution with tools
│   │   └── verifier.py      # Quality scoring + hallucination check
│   ├── auth/
│   │   └── api_key_auth.py  # API key create/validate/revoke ← NEW
│   ├── graph/
│   │   ├── workflow.py      # LangGraph 8-node agent graph
│   │   └── state.py         # Shared AgentState TypedDict
│   ├── rag/
│   │   ├── graph_rag.py     # Neo4j GraphRAGManager ← NEW
│   │   ├── ingestion.py     # Doc → Pinecone + Neo4j pipeline
│   │   └── retriever.py     # Pinecone semantic retriever
│   ├── memory/memory.py     # Short + long-term memory
│   ├── llm/factory.py       # Multi-provider LLM factory
│   └── tools/               # calculator, file I/O, web search
├── frontend/
│   └── streamlit_app.py     # Chat UI + Graph RAG tab + Key manager
├── tests/
│   ├── test_suite.py        # 83 unit tests (auth + graph RAG + core)
│   └── evaluation/          # RAG quality + answer accuracy evals
├── data/
│   └── api_keys.json        # Key store (auto-created, gitignored)
├── documents/               # Uploaded files
├── docker-compose.yml       # Backend + Frontend + Neo4j
├── Dockerfile
├── requirements.txt
├── .env.example
├── SETUP.md
└── architecture.md
```

---

## ⚙️ Quick Start

### 1. Configure

```bash
git clone <repo-url>
cd deep-agent-platform
cp .env.example .env
```

**Minimum `.env` to run:**
```env
LLM_PROVIDER=groq
GROQ_API_KEY=your_key        # from console.groq.com (free)
```

**Full feature `.env`:**
```env
GROQ_API_KEY=...             # LLM
PINECONE_API_KEY=...         # Vector RAG + memory
NEO4J_URI=bolt://localhost:7687   # Graph RAG (optional)
NEO4J_PASSWORD=...
TAVILY_API_KEY=...           # Web search
MASTER_API_KEY=...           # API key auth
REQUIRE_API_KEY=true         # Enforce auth
LANGCHAIN_API_KEY=...        # LangSmith tracing
```

### 2. Run locally

```bash
python -m venv venv && source venv/bin/activate
pip install -r requirements.txt

# Backend
uvicorn backend.main:app --reload --port 8000

# Frontend (new terminal)
streamlit run frontend/streamlit_app.py
```

### 3. Run with Docker (includes Neo4j)

```bash
docker-compose up --build
```

- Backend: http://localhost:8000
- Frontend: http://localhost:8501
- Neo4j Browser: http://localhost:7474
- API Docs: http://localhost:8000/docs

---

## 🔌 API Reference

### Auth (master key required)

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/auth/keys` | Create shareable key |
| `GET` | `/auth/keys` | List all keys |
| `DELETE` | `/auth/keys/{key_id}` | Revoke a key |

### Agent

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/chat` | Run autonomous agent |

### Knowledge Base

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/upload` | Ingest document (vector + graph) |
| `GET` | `/documents` | List indexed documents |
| `DELETE` | `/documents/{name}` | Delete from disk + Pinecone + Neo4j |

### System

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Health + config status |
| `GET` | `/stats` | Vector + graph statistics |
| `GET` | `/memory` | Session memories |
| `DELETE` | `/memory` | Clear session memory |

---

## 🧪 Testing

```bash
pytest tests/ -v                          # all 93 tests
pytest tests/ --cov=backend --cov-report=html
pytest tests/test_suite.py::TestApiKeyAuth -v    # auth tests only
pytest tests/test_suite.py::TestGraphRAG -v      # graph RAG tests only
pytest tests/evaluation/ -v               # quality evaluation
```

---

## 🌍 Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `LLM_PROVIDER` | `groq` | `openai` \| `groq` \| `gemini` |
| `MODEL_NAME` | `llama-3.3-70b-versatile` | Model identifier |
| `GROQ_API_KEY` | — | Required for Groq |
| `PINECONE_API_KEY` | — | Vector DB + memory |
| `NEO4J_URI` | — | Graph RAG (leave blank to disable) |
| `NEO4J_USER` | `neo4j` | Neo4j username |
| `NEO4J_PASSWORD` | — | Neo4j password |
| `TAVILY_API_KEY` | — | Web search |
| `MASTER_API_KEY` | — | Your private key to manage shared keys |
| `REQUIRE_API_KEY` | `false` | Enforce auth on all endpoints |
| `LANGCHAIN_API_KEY` | — | LangSmith observability |
| `EMBEDDING_PROVIDER` | `huggingface` | `huggingface` \| `openai` |

---

## 🚀 Production Checklist

- [ ] Generate strong `MASTER_API_KEY` and `SECRET_KEY`
- [ ] Set `REQUIRE_API_KEY=true`
- [ ] Restrict CORS to your frontend domain in `main.py`
- [ ] Use HTTPS (nginx / Caddy reverse proxy)
- [ ] Set `DEBUG=false`, `LOG_LEVEL=WARNING`
- [ ] Configure Neo4j with auth enabled and TLS
- [ ] Enable LangSmith alerts for latency/error spikes
- [ ] Back up `data/api_keys.json` and Pinecone index
- [ ] Add rate limiting at the CDN/gateway level

---

## 🧠 GenAI Engineer Skills Demonstrated

| Skill | Implementation |
|-------|---------------|
| **Agent Architecture** | 8-node LangGraph DAG, conditional routing, retry loops, HITL |
| **Hybrid RAG** | Pinecone vector search + Neo4j graph traversal fused at query time |
| **Graph RAG** | LLM entity extraction → Neo4j storage → multi-hop relationship retrieval |
| **API Key Auth** | Shareable key system with SHA-256 hashing, revocation, usage tracking |
| **LLM Abstraction** | Factory pattern for Groq / OpenAI / Gemini via single interface |
| **Observability** | LangSmith tracing + structured logging + execution trace in API response |
| **Security** | Injection detection, key hashing, non-root Docker, rate limiting |
| **Testing** | 93 tests: unit, async, integration, evaluation, parametrized |
| **Production Deploy** | Multi-stage Docker, Compose with Neo4j, health checks, graceful degradation |
| **Async Engineering** | Full async/await throughout FastAPI, LangGraph, parallel RAG retrieval |

---

## 🔮 Future Improvements

- [ ] Streaming responses (SSE) to frontend
- [ ] Neo4j graph visualization in Streamlit
- [ ] Multi-modal document support (images, audio)
- [ ] LLM-as-judge evaluation dashboard
- [ ] OAuth2 / JWT user authentication
- [ ] Kubernetes Helm chart
- [ ] Graph schema evolution (versioned entity types)

---

*Built with ❤️ as a portfolio demonstration of production-grade GenAI engineering.*
