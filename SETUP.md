# AgentForge AI — Setup Guide

## Requirements

- Python 3.11+ (tested on 3.12)
- 4 GB RAM minimum (8 GB recommended for local embeddings)
- API keys: Groq (required), Pinecone (for RAG), Neo4j (for Graph RAG), Tavily (for web search)

---

## 1. Configure

```bash
git clone <repo-url>
cd deep-agent-platform
cp .env.example .env
```

### Minimum `.env` (LLM only)
```env
LLM_PROVIDER=groq
GROQ_API_KEY=<from console.groq.com — free>
```

### Full `.env` (all features)
```env
# LLM
LLM_PROVIDER=groq
GROQ_API_KEY=<your key>

# Vector RAG + Memory
PINECONE_API_KEY=<from app.pinecone.io>
PINECONE_INDEX_NAME=agentforge-knowledge

# Graph RAG (Neo4j)
NEO4J_URI=bolt://localhost:7687       # or neo4j+s://xxx.databases.neo4j.io
NEO4J_USER=neo4j
NEO4J_PASSWORD=<your password>

# Web Search
TAVILY_API_KEY=<from tavily.com — free tier>

# API Key Auth
MASTER_API_KEY=<run: python -c "import secrets; print(secrets.token_hex(32))">
REQUIRE_API_KEY=true

# Observability
LANGCHAIN_API_KEY=<from smith.langchain.com — free>
LANGCHAIN_PROJECT=agentforge-ai
```

---

## 2. Install Dependencies

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

> **Note on sentence-transformers / PyTorch (~800 MB):**
> If disk space is tight, switch to `EMBEDDING_PROVIDER=openai` in `.env` and
> set `OPENAI_API_KEY` to skip the local model download.

---

## 3. Start Neo4j (for Graph RAG)

### Option A — Docker (recommended)
```bash
docker run -d \
  --name neo4j \
  -p 7474:7474 -p 7687:7687 \
  -e NEO4J_AUTH=neo4j/your_password \
  neo4j:5
```
Browser UI: http://localhost:7474

### Option B — Neo4j AuraDB (cloud free tier)
1. Sign up at https://neo4j.com/cloud/platform/aura-graph-database/
2. Create a free instance
3. Copy the connection URI → set `NEO4J_URI=neo4j+s://xxx.databases.neo4j.io`

### Option C — Run without Neo4j
Leave `NEO4J_URI=` blank. The system uses vector-only RAG (Pinecone).

---

## 4. Run Backend

```bash
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

- API docs: http://localhost:8000/docs
- Health check: http://localhost:8000/health

---

## 5. Run Frontend

```bash
streamlit run frontend/streamlit_app.py
```

UI: http://localhost:8501

---

## 6. Docker Compose (all services)

```bash
cp .env.example .env  # fill in your keys
docker-compose up --build
```

| Service | URL |
|---------|-----|
| Backend API | http://localhost:8000 |
| Frontend | http://localhost:8501 |
| Neo4j Browser | http://localhost:7474 |

---

## 7. API Key Auth Workflow

```bash
# Step 1 — Create a shareable key (use your MASTER_API_KEY)
curl -X POST http://localhost:8000/auth/keys \
  -H "X-API-Key: YOUR_MASTER_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"label": "Friend Alice"}'
# Returns: { "key": "agf_...", "key_id": "kid_..." }
# → Save the "key" value — it is shown ONCE

# Step 2 — Share the agf_... key with Alice
# Alice uses it in every request:
curl -X POST http://localhost:8000/chat \
  -H "X-API-Key: agf_..." \
  -H "Content-Type: application/json" \
  -d '{"query": "What is Graph RAG?"}'

# Step 3 — List all keys
curl http://localhost:8000/auth/keys \
  -H "X-API-Key: YOUR_MASTER_API_KEY"

# Step 4 — Revoke a key
curl -X DELETE http://localhost:8000/auth/keys/kid_... \
  -H "X-API-Key: YOUR_MASTER_API_KEY"
```

---

## 8. Run Tests

```bash
pytest tests/ -v                               # all 93 tests
pytest tests/ --cov=backend --cov-report=html  # coverage report
pytest tests/test_suite.py::TestApiKeyAuth -v  # auth tests only
pytest tests/test_suite.py::TestGraphRAG -v    # graph RAG tests only
pytest tests/evaluation/ -v                    # quality evaluation
```

---

## Dependency Notes

| Package | Version | Notes |
|---------|---------|-------|
| `langchain*` | 1.x | All must be from same major version |
| `langgraph` | 1.2.5 | Compatible with langchain-core 1.4.x |
| `pinecone` | 7.x | Uses `.list_indexes().names()` API |
| `neo4j` | 6.x | Python driver for Neo4j 5.x server |
| `structlog` | 26.x | Compatible with stdlib logging |
| `pydantic` | 2.x | `model_config = ConfigDict(...)` |

---

## Troubleshooting

**`GROQ_API_KEY is not set`** → Add to `.env`

**`Neo4j connection failed`** → Check `NEO4J_URI` and password; system continues without Graph RAG

**`PINECONE_API_KEY not configured`** → RAG returns empty; vector ingestion skipped

**`Could not connect to huggingface.co`** → Set `EMBEDDING_PROVIDER=openai` or allow outbound HTTPS

**`403 Forbidden` on API calls** → Set `X-API-Key` header; check `REQUIRE_API_KEY` in `.env`

**`401 Unauthorized` on /auth/keys** → You must use `MASTER_API_KEY`, not a shared key

**Port in use** → Change with `--port 8001`

**`data/api_keys.json` missing** → Created automatically on first `POST /auth/keys`
