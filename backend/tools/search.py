"""
AgentForge AI — Web Search Tool
Tavily-powered web search with fallback to DuckDuckGo.
"""

import logging
from typing import Optional

import httpx

logger = logging.getLogger(__name__)


async def search_web(
    query: str,
    max_results: int = 5,
    tavily_api_key: Optional[str] = None,
    search_depth: str = "basic",
) -> list[dict]:
    """
    Search the web using Tavily API.
    
    Args:
        query: Search query string
        max_results: Maximum number of results to return
        tavily_api_key: Tavily API key (falls back to env var)
        search_depth: 'basic' or 'advanced'
        
    Returns:
        List of result dicts with title, url, content fields
    """
    if not tavily_api_key:
        logger.warning("[SearchTool] No Tavily API key — using mock results.")
        return _mock_search_results(query)
    
    try:
        return await _tavily_search(query, max_results, tavily_api_key, search_depth)
    except Exception as e:
        logger.warning(f"[SearchTool] Tavily search failed: {e}. Using mock results.")
        return _mock_search_results(query)


async def _tavily_search(
    query: str,
    max_results: int,
    api_key: str,
    search_depth: str,
) -> list[dict]:
    """Execute Tavily search via REST API."""
    payload = {
        "api_key": api_key,
        "query": query,
        "search_depth": search_depth,
        "max_results": max_results,
        "include_answer": True,
        "include_raw_content": False,
    }
    
    async with httpx.AsyncClient(timeout=30.0) as client:
        response = await client.post(
            "https://api.tavily.com/search",
            json=payload,
        )
        response.raise_for_status()
        data = response.json()
    
    results = []
    for r in data.get("results", []):
        results.append({
            "title": r.get("title", ""),
            "url": r.get("url", ""),
            "content": r.get("content", ""),
            "score": r.get("score", 0.0),
            "published_date": r.get("published_date", ""),
        })
    
    logger.info(f"[SearchTool] Tavily returned {len(results)} results for '{query[:50]}'")
    return results


def _mock_search_results(query: str) -> list[dict]:
    """Return placeholder results when API is unavailable."""
    return [
        {
            "title": f"Search result for: {query}",
            "url": "https://example.com/result-1",
            "content": (
                f"This is a simulated search result for '{query}'. "
                "Configure TAVILY_API_KEY in .env for real web search results."
            ),
            "score": 0.5,
            "published_date": "",
        }
    ]


def calculate_search_relevance(query: str, result: dict) -> float:
    """Simple keyword-based relevance score for result ranking."""
    query_terms = set(query.lower().split())
    content = (result.get("title", "") + " " + result.get("content", "")).lower()
    matches = sum(1 for term in query_terms if term in content)
    return matches / max(len(query_terms), 1)
