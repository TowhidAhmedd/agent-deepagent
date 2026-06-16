"""
AgentForge AI — Research Agent
Performs web search, extracts information, and synthesizes research findings.
"""

import logging
from datetime import datetime, timezone
from typing import Optional

from langchain_core.messages import AIMessage, SystemMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate

from backend.config import get_settings
from backend.graph.state import AgentState
from backend.llm.factory import create_llm
from backend.tools.search import search_web

logger = logging.getLogger(__name__)


RESEARCHER_PROMPT = """You are an expert research agent. You have access to web search results 
and must synthesize them into accurate, structured findings.

User Query: {query}
Current Task: {current_task}

Web Search Results:
{search_results}

Instructions:
1. Extract the most relevant information from search results
2. Identify key facts, data points, and insights
3. Note any conflicting information
4. Cite sources where possible
5. Be concise but comprehensive

Provide a structured research summary."""


async def run_researcher(state: AgentState) -> AgentState:
    """
    Node: Execute web search and synthesize research findings.
    
    Flow:
    1. Determine search query from current task
    2. Execute web search via Tavily
    3. Synthesize results with LLM
    4. Store findings in state
    """
    settings = get_settings()
    current_task = state.get("current_task") or state["user_input"]
    
    logger.info(f"[Researcher] Researching: '{current_task[:80]}'")
    
    # ----- Step 1: Execute Web Search -----
    search_results = []
    search_error = None
    
    try:
        results = await search_web(
            query=current_task,
            max_results=5,
            tavily_api_key=settings.tavily_api_key,
        )
        search_results = results
        logger.info(f"[Researcher] Found {len(results)} search results")
    except Exception as e:
        search_error = str(e)
        logger.warning(f"[Researcher] Web search failed: {e}")
    
    # ----- Step 2: Synthesize with LLM -----
    llm = create_llm(settings)
    
    if search_results:
        formatted_results = _format_search_results(search_results)
        
        prompt = ChatPromptTemplate.from_messages([
            SystemMessage(content=RESEARCHER_PROMPT.format(
                query=state["user_input"],
                current_task=current_task,
                search_results=formatted_results,
            )),
        ])
        
        chain = prompt | llm
        response = await chain.ainvoke({})
        research_summary = response.content
    else:
        research_summary = (
            f"Web search unavailable ({search_error}). "
            "Proceeding with knowledge-based reasoning."
        )
    
    trace_entry = {
        "node": "researcher",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "query": current_task,
        "results_count": len(search_results),
        "error": search_error,
    }
    
    return {
        **state,
        "search_results": state.get("search_results", []) + search_results,
        "execution_trace": state.get("execution_trace", []) + [trace_entry],
        "messages": state.get("messages", []) + [
            AIMessage(
                content=(
                    f"🔎 **Research Complete**\n\n"
                    f"Found {len(search_results)} sources.\n\n"
                    f"{research_summary[:800]}{'...' if len(research_summary) > 800 else ''}"
                )
            )
        ],
    }


def _format_search_results(results: list[dict]) -> str:
    """Format search results for LLM consumption."""
    formatted = []
    for i, r in enumerate(results, 1):
        title = r.get("title", "No title")
        url = r.get("url", "No URL")
        content = r.get("content", r.get("snippet", "No content"))[:500]
        formatted.append(f"[{i}] {title}\nURL: {url}\nContent: {content}\n")
    return "\n".join(formatted)
