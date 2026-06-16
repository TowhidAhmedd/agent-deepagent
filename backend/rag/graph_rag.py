"""
AgentForge AI — Graph RAG
=========================
Builds a knowledge graph in Neo4j alongside the Pinecone vector store,
then retrieves answers by combining:

  1. Vector search  (Pinecone)     — semantic similarity
  2. Graph traversal (Neo4j)       — entity relationships & multi-hop context

Pipeline
--------
  Document text
      │
      ▼
  Entity Extraction (LLM)
      │  entities: [Person, Org, Concept, …]
      │  relations: [(Entity_A) -[RELATION]→ (Entity_B)]
      ▼
  Neo4j Upsert
      │
      ▼
  At Query Time:
      User Query
          │
          ├─► Pinecone vector search  →  chunk_docs
          │
          └─► Neo4j Cypher query      →  graph_context
                  │
                  ▼
          Merged Context  →  LLM Answer

Neo4j runs locally via Docker or Neo4j AuraDB (cloud).
If NEO4J_URI is not set the module falls back to vector-only mode —
the rest of the platform keeps working.
"""

import json
import logging
import re
from datetime import datetime, timezone
from typing import Optional

logger = logging.getLogger(__name__)

# ── Cypher templates ──────────────────────────────────────────────────────────

_UPSERT_ENTITY_CYPHER = """
MERGE (e:Entity {name: $name})
ON CREATE SET e.type = $type,
              e.source = $source,
              e.created_at = $created_at
ON MATCH  SET e.type = $type,
              e.source = $source
RETURN e
"""

_UPSERT_RELATION_CYPHER = """
MERGE (a:Entity {name: $source_name})
MERGE (b:Entity {name: $target_name})
MERGE (a)-[r:RELATES {relation: $relation}]->(b)
ON CREATE SET r.source = $source,
              r.created_at = $created_at
RETURN a, r, b
"""

_SEARCH_CYPHER = """
MATCH (e:Entity)
WHERE toLower(e.name) CONTAINS toLower($keyword)
   OR toLower(e.type) CONTAINS toLower($keyword)
WITH e
OPTIONAL MATCH (e)-[r:RELATES]-(neighbor:Entity)
RETURN e.name      AS entity,
       e.type      AS type,
       e.source    AS source,
       collect(DISTINCT {
           neighbor: neighbor.name,
           relation: r.relation,
           direction: CASE WHEN startNode(r) = e THEN 'outgoing' ELSE 'incoming' END
       }) AS connections
LIMIT 20
"""

_DELETE_SOURCE_CYPHER = """
MATCH (e:Entity {source: $source})
DETACH DELETE e
"""

_STATS_CYPHER = """
MATCH (e:Entity)   RETURN count(e)  AS entity_count
UNION ALL
MATCH ()-[r:RELATES]-() RETURN count(r) AS entity_count
"""


# ══════════════════════════════════════════════════════════════════════════════
#  Entity extraction prompt
# ══════════════════════════════════════════════════════════════════════════════

_EXTRACTION_PROMPT = """Extract entities and relationships from the text below.

Return ONLY valid JSON — no markdown, no explanation:
{{
  "entities": [
    {{"name": "...", "type": "Person|Organization|Concept|Technology|Location|Event|Other"}}
  ],
  "relations": [
    {{"source": "Entity A", "relation": "RELATION_VERB", "target": "Entity B"}}
  ]
}}

Rules:
- Entity names: proper nouns, key concepts, technologies (max 5 words each)
- Relations: uppercase verb phrase, e.g. DEVELOPED_BY, PART_OF, USED_FOR
- Max 15 entities and 20 relations per chunk
- Skip generic words like "the", "a", "system"

TEXT:
{text}"""


# ══════════════════════════════════════════════════════════════════════════════
#  GraphRAGManager
# ══════════════════════════════════════════════════════════════════════════════

class GraphRAGManager:
    """
    Manages the Neo4j knowledge graph for Graph RAG.

    If Neo4j is not configured (NEO4J_URI missing) all methods return
    gracefully — the system degrades to vector-only RAG.
    """

    def __init__(self, settings=None):
        if settings is None:
            from backend.config import get_settings
            settings = get_settings()
        self.settings = settings
        self._driver = None

    # ── connection ────────────────────────────────────────────────────────────

    def _get_driver(self):
        """Lazy-init Neo4j driver."""
        if self._driver is not None:
            return self._driver

        if not self.settings.neo4j_uri:
            return None  # graceful no-op

        try:
            from neo4j import GraphDatabase
            self._driver = GraphDatabase.driver(
                self.settings.neo4j_uri,
                auth=(self.settings.neo4j_user, self.settings.neo4j_password),
            )
            # Verify connectivity
            self._driver.verify_connectivity()
            logger.info(f"[GraphRAG] Connected to Neo4j: {self.settings.neo4j_uri}")
            return self._driver
        except Exception as e:
            logger.warning(f"[GraphRAG] Neo4j connection failed: {e}. Graph RAG disabled.")
            self._driver = None
            return None

    def _run(self, cypher: str, params: dict) -> list[dict]:
        """Execute a Cypher query and return records as list-of-dicts."""
        driver = self._get_driver()
        if driver is None:
            return []
        try:
            with driver.session(database=self.settings.neo4j_database) as session:
                result = session.run(cypher, **params)
                return [dict(record) for record in result]
        except Exception as e:
            logger.error(f"[GraphRAG] Cypher error: {e}")
            return []

    def is_available(self) -> bool:
        """True if Neo4j is reachable."""
        return self._get_driver() is not None

    def close(self):
        """Close the Neo4j driver connection."""
        if self._driver:
            self._driver.close()
            self._driver = None

    # ── ingestion ─────────────────────────────────────────────────────────────

    async def extract_and_store(
        self,
        text: str,
        source: str,
        llm=None,
    ) -> dict:
        """
        Extract entities/relations from text with an LLM and store in Neo4j.

        Parameters
        ----------
        text    : document chunk text
        source  : source document name (for provenance)
        llm     : LangChain ChatModel (created from factory if None)

        Returns
        -------
        { "entities": int, "relations": int, "status": str }
        """
        driver = self._get_driver()
        if driver is None:
            return {"entities": 0, "relations": 0, "status": "neo4j_unavailable"}

        # -- Extract entities with LLM --
        if llm is None:
            from backend.llm.factory import create_llm
            llm = create_llm(self.settings, temperature=0.0)

        extracted = await self._extract_entities(text, llm)
        if not extracted:
            return {"entities": 0, "relations": 0, "status": "extraction_failed"}

        entities  = extracted.get("entities", [])
        relations = extracted.get("relations", [])
        now       = datetime.now(timezone.utc).isoformat()

        # -- Upsert entities --
        stored_entities = 0
        for ent in entities:
            name = ent.get("name", "").strip()
            if not name:
                continue
            self._run(_UPSERT_ENTITY_CYPHER, {
                "name":       name,
                "type":       ent.get("type", "Other"),
                "source":     source,
                "created_at": now,
            })
            stored_entities += 1

        # -- Upsert relations --
        stored_relations = 0
        for rel in relations:
            src = rel.get("source", "").strip()
            tgt = rel.get("target", "").strip()
            relation = rel.get("relation", "RELATED_TO").strip().upper()
            if src and tgt and relation:
                self._run(_UPSERT_RELATION_CYPHER, {
                    "source_name": src,
                    "target_name": tgt,
                    "relation":    relation,
                    "source":      source,
                    "created_at":  now,
                })
                stored_relations += 1

        logger.info(
            f"[GraphRAG] Stored {stored_entities} entities, "
            f"{stored_relations} relations from '{source}'"
        )
        return {
            "entities":  stored_entities,
            "relations": stored_relations,
            "status":    "success",
        }

    async def _extract_entities(self, text: str, llm) -> Optional[dict]:
        """Call LLM to extract entities and relations from a text chunk."""
        # Truncate to avoid token limits
        chunk = text[:3000]
        prompt_text = _EXTRACTION_PROMPT.format(text=chunk)

        try:
            from langchain_core.messages import HumanMessage
            response = await llm.ainvoke([HumanMessage(content=prompt_text)])
            raw = response.content.strip()

            # Strip markdown fences if present
            if "```" in raw:
                raw = re.sub(r"```(?:json)?", "", raw).strip("`").strip()

            return json.loads(raw)
        except (json.JSONDecodeError, Exception) as e:
            logger.warning(f"[GraphRAG] Entity extraction failed: {e}")
            return None

    # ── retrieval ─────────────────────────────────────────────────────────────

    def query_graph(self, query: str, max_keywords: int = 5) -> list[dict]:
        """
        Search the graph for entities matching keywords in the query.

        Returns a list of entity records with their connections:
        [
          {
            "entity":      "...",
            "type":        "...",
            "source":      "...",
            "connections": [{"neighbor": "...", "relation": "...", "direction": "..."}]
          }
        ]
        """
        driver = self._get_driver()
        if driver is None:
            return []

        # Extract keywords from query (simple tokenisation — no NLP dep)
        stopwords = {
            "what", "is", "are", "the", "a", "an", "in", "of", "to",
            "how", "does", "do", "and", "or", "for", "with", "about",
            "can", "you", "tell", "me", "explain", "describe",
        }
        words = re.findall(r"\b[a-zA-Z]{3,}\b", query.lower())
        keywords = [w for w in words if w not in stopwords][:max_keywords]

        if not keywords:
            return []

        results = []
        seen = set()
        for kw in keywords:
            rows = self._run(_SEARCH_CYPHER, {"keyword": kw})
            for row in rows:
                entity = row.get("entity", "")
                if entity and entity not in seen:
                    seen.add(entity)
                    results.append({
                        "entity":      entity,
                        "type":        row.get("type", ""),
                        "source":      row.get("source", ""),
                        "connections": [
                            c for c in (row.get("connections") or [])
                            if c.get("neighbor")
                        ],
                    })

        logger.info(f"[GraphRAG] Graph query '{query[:50]}' → {len(results)} entities")
        return results

    def format_graph_context(self, graph_results: list[dict], max_chars: int = 2000) -> str:
        """
        Convert graph query results into a readable context string for the LLM.
        """
        if not graph_results:
            return ""

        lines = ["=== Graph Knowledge ==="]
        total = 0

        for r in graph_results:
            entity = r["entity"]
            etype  = r["type"]
            source = r["source"]
            line   = f"\n[{etype}] {entity} (from: {source})"

            for conn in r.get("connections", [])[:5]:  # max 5 connections per entity
                direction = "→" if conn.get("direction") == "outgoing" else "←"
                line += f"\n    {direction} {conn['relation']} → {conn['neighbor']}"

            if total + len(line) > max_chars:
                break
            lines.append(line)
            total += len(line)

        return "\n".join(lines)

    # ── management ────────────────────────────────────────────────────────────

    def delete_source(self, source: str) -> bool:
        """Remove all entities (and their relations) from a specific source."""
        driver = self._get_driver()
        if driver is None:
            return False
        try:
            self._run(_DELETE_SOURCE_CYPHER, {"source": source})
            logger.info(f"[GraphRAG] Deleted entities for source: {source}")
            return True
        except Exception as e:
            logger.error(f"[GraphRAG] Delete failed: {e}")
            return False

    def get_stats(self) -> dict:
        """Return node and relationship counts."""
        driver = self._get_driver()
        if driver is None:
            return {"available": False, "uri": self.settings.neo4j_uri or "not configured"}

        try:
            rows = self._run(_STATS_CYPHER, {})
            counts = [r.get("entity_count", 0) for r in rows]
            return {
                "available":       True,
                "entity_count":    counts[0] if len(counts) > 0 else 0,
                "relation_count":  counts[1] if len(counts) > 1 else 0,
                "uri":             self.settings.neo4j_uri,
                "database":        self.settings.neo4j_database,
            }
        except Exception as e:
            return {"available": False, "error": str(e)}


# ── module-level singleton ────────────────────────────────────────────────────

_manager: Optional[GraphRAGManager] = None


def get_graph_rag_manager(settings=None) -> GraphRAGManager:
    """Return (or create) the singleton GraphRAGManager."""
    global _manager
    if _manager is None:
        _manager = GraphRAGManager(settings)
    return _manager
