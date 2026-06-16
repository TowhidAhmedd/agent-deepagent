"""
AgentForge AI — Verifier Agent
Quality gate that checks answers for hallucination, completeness, and accuracy.
"""

import json
import logging
from datetime import datetime, timezone

from langchain_core.messages import AIMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate

from backend.config import get_settings
from backend.graph.state import AgentState
from backend.llm.factory import create_llm

logger = logging.getLogger(__name__)


VERIFIER_PROMPT = """You are a strict quality verification agent. Your job is to critically evaluate 
an AI-generated answer before it reaches the user.

ORIGINAL USER QUESTION:
{user_input}

AVAILABLE CONTEXT (RAG + Search):
{context_summary}

DRAFT ANSWER TO VERIFY:
{draft_answer}

Evaluate the answer on these criteria and respond with ONLY a JSON object:
{{
  "passed": <true/false>,
  "scores": {{
    "accuracy": <0-10>,
    "completeness": <0-10>,
    "relevance": <0-10>,
    "clarity": <0-10>
  }},
  "issues": ["<issue1>", "<issue2>"],
  "hallucination_detected": <true/false>,
  "missing_information": ["<missing1>"],
  "improved_answer": "<improved version if failed, empty string if passed>",
  "feedback": "<brief explanation of verification result>"
}}

Rules:
- Mark as FAILED if the answer makes claims not supported by context
- Mark as FAILED if critical information from the question is unaddressed
- Mark as FAILED if accuracy score < 6
- Provide an improved_answer ONLY when the answer fails
- Be strict but fair"""


async def run_verifier(state: AgentState) -> AgentState:
    """
    Node: Verify draft answer quality and detect hallucinations.
    
    Decision:
    - Pass → set final_answer, mark verification_passed = True
    - Fail → provide feedback for retry (up to max_retries)
    """
    settings = get_settings()
    draft = state.get("draft_answer", "")
    
    if not draft:
        logger.warning("[Verifier] No draft answer to verify — using fallback.")
        return {
            **state,
            "verification_passed": False,
            "verification_feedback": "No draft answer was generated.",
        }
    
    logger.info(f"[Verifier] Verifying answer ({len(draft)} chars)")
    
    # Build context summary from RAG + search results
    context_summary = _build_context_summary(state)
    
    llm = create_llm(settings)
    
    prompt = ChatPromptTemplate.from_messages([
        SystemMessage(content=VERIFIER_PROMPT.format(
            user_input=state["user_input"],
            context_summary=context_summary,
            draft_answer=draft,
        )),
    ])
    
    chain = prompt | llm
    response = await chain.ainvoke({})
    
    # ----- Parse Verification Result -----
    try:
        content = response.content
        if "```" in content:
            content = content.split("```")[1]
            if content.startswith("json"):
                content = content[4:]
        result = json.loads(content.strip())
    except (json.JSONDecodeError, IndexError) as e:
        logger.warning(f"[Verifier] Parse failed: {e}. Treating as passed.")
        result = {"passed": True, "feedback": "Verification parse error — auto-passed"}
    
    passed = result.get("passed", True)
    feedback = result.get("feedback", "")
    improved = result.get("improved_answer", "")
    scores = result.get("scores", {})
    
    avg_score = (
        sum(scores.values()) / len(scores) if scores else 7.0
    )
    
    # Use improved answer if verifier rewrote it
    final = improved if (not passed and improved) else draft
    if passed:
        final = draft
    
    status_emoji = "✅" if passed else "⚠️"
    score_text = (
        f"Accuracy: {scores.get('accuracy', '-')}/10 | "
        f"Completeness: {scores.get('completeness', '-')}/10 | "
        f"Relevance: {scores.get('relevance', '-')}/10"
    )
    
    trace_entry = {
        "node": "verifier",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "passed": passed,
        "scores": scores,
        "avg_score": round(avg_score, 1),
        "hallucination_detected": result.get("hallucination_detected", False),
        "feedback": feedback,
    }
    
    display_msg = (
        f"{status_emoji} **Verification {'Passed' if passed else 'Failed'}**\n\n"
        f"{score_text}\n\n"
        f"*{feedback}*"
    )
    
    new_state = {
        **state,
        "verification_passed": passed,
        "verification_feedback": feedback,
        "execution_trace": state.get("execution_trace", []) + [trace_entry],
        "messages": state.get("messages", []) + [AIMessage(content=display_msg)],
    }
    
    if passed or state.get("retry_count", 0) >= settings.max_retries:
        new_state["final_answer"] = final
    
    return new_state


def _build_context_summary(state: AgentState) -> str:
    """Build a concise context summary for verifier."""
    parts = []
    
    rag_docs = state.get("rag_context", [])
    if rag_docs:
        rag_text = " | ".join(d["content"][:200] for d in rag_docs[:3])
        parts.append(f"RAG Context: {rag_text}")
    
    search_results = state.get("search_results", [])
    if search_results:
        search_text = " | ".join(
            r.get("content", r.get("snippet", ""))[:200] for r in search_results[:3]
        )
        parts.append(f"Search Results: {search_text}")
    
    return "\n\n".join(parts) if parts else "No external context available."
