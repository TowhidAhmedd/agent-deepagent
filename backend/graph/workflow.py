"""
AgentForge AI — LangGraph Workflow
Full autonomous agent graph with conditional routing, retry logic,
and human-in-the-loop checkpoint.

Graph topology:
    user_input
        │
        ▼
    memory_load
        │
        ▼
    intent_analyzer
        │
        ▼
    planner
        │
        ▼
    human_checkpoint ──(rejected)──► END
        │ (approved / not needed)
        ▼
    tool_router ──────────────────────────────┐
        │                                     │
        ├─(needs_search)──► researcher        │
        │                       │             │
        ├─(needs_rag)────► rag_agent          │
        │                       │             │
        └─────────────────────────────────────┘
                                │
                                ▼
                          task_executor
                                │
                                ▼
                            verifier
                           /        \
                    (pass)            (fail + retries left)
                      │                       │
                      ▼                       └──► task_executor (retry)
                  memory_save
                      │
                      ▼
                   END
"""

import logging
from typing import Literal

from langgraph.graph import END, START, StateGraph
from langgraph.checkpoint.memory import MemorySaver

from backend.agents.executor import run_task_executor
from backend.agents.planner import run_intent_analyzer, run_planner
from backend.agents.rag_agent import run_rag_agent
from backend.agents.researcher import run_researcher
from backend.agents.verifier import run_verifier
from backend.config import get_settings
from backend.graph.state import AgentState
from backend.memory.memory import run_memory_agent

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------ #
#  Conditional edge functions
# ------------------------------------------------------------------ #

def route_after_planner(state: AgentState) -> Literal["human_checkpoint", "tool_router"]:
    """If plan needs human approval, pause; otherwise proceed."""
    if state.get("requires_human_approval", False):
        logger.info("[Router] Human approval required → checkpoint")
        return "human_checkpoint"
    return "tool_router"


def route_after_human(state: AgentState) -> Literal["tool_router", "__end__"]:
    """Resume or abort based on human decision."""
    if state.get("human_approved") is False:
        logger.info("[Router] Human rejected plan → aborting")
        return END
    return "tool_router"


def route_tool_selection(
    state: AgentState,
) -> Literal["researcher", "rag_agent", "task_executor"]:
    """
    Route to the correct information-gathering agent based on intent
    and what data is already available.
    """
    intent = state.get("intent", "general_qa")
    has_search = bool(state.get("search_results"))
    has_rag = bool(state.get("rag_context"))

    # Research-intensive intents → web first
    if intent in ("research", "analysis", "multi_step") and not has_search:
        return "researcher"

    # Document QA or report generation → RAG first
    if intent in ("document_qa", "report_generation") and not has_rag:
        return "rag_agent"

    # Have both or simple intent → go execute
    return "task_executor"


def route_after_researcher(
    state: AgentState,
) -> Literal["rag_agent", "task_executor"]:
    """After web research, check if we also need RAG context."""
    intent = state.get("intent", "")
    has_rag = bool(state.get("rag_context"))

    if intent in ("document_qa", "report_generation", "multi_step") and not has_rag:
        return "rag_agent"
    return "task_executor"


def route_after_verification(
    state: AgentState,
) -> Literal["task_executor", "memory_save"]:
    """
    Retry execution if verification failed and retries remain;
    otherwise finalize.
    """
    settings = get_settings()
    passed = state.get("verification_passed", True)
    retries = state.get("retry_count", 0)

    if not passed and retries < settings.max_retries:
        logger.info(f"[Router] Verification failed — retry {retries + 1}/{settings.max_retries}")
        return "task_executor"

    return "memory_save"


def should_continue_tasks(
    state: AgentState,
) -> Literal["task_executor", "verifier"]:
    """Loop task executor until all planned tasks are complete."""
    plan = state.get("plan", [])
    completed = state.get("completed_tasks", [])

    if len(completed) < len(plan):
        return "task_executor"
    return "verifier"


# ------------------------------------------------------------------ #
#  Passthrough nodes for special states
# ------------------------------------------------------------------ #

async def human_checkpoint_node(state: AgentState) -> AgentState:
    """
    Human-in-the-loop pause point.
    In production, this suspends execution until frontend sends approval.
    In this implementation we auto-approve; replace with interrupt() in prod.
    """
    from langchain_core.messages import AIMessage

    logger.info("[HumanCheckpoint] Waiting for human approval...")

    # Auto-approve for demo — in production use langgraph interrupt()
    plan_display = "\n".join(
        f"  {i+1}. {t}" for i, t in enumerate(state.get("plan", []))
    )
    return {
        **state,
        "human_approved": True,  # Replace with actual approval flow
        "messages": state.get("messages", []) + [
            AIMessage(
                content=(
                    "🔐 **Human Approval Required**\n\n"
                    f"The following plan was auto-approved (configure HITL for production):\n"
                    f"{plan_display}"
                )
            )
        ],
    }


async def memory_save_node(state: AgentState) -> AgentState:
    """Save final answer and session context to long-term memory."""
    from backend.config import get_settings
    from backend.memory.memory import MemoryManager
    from langchain_core.messages import AIMessage

    settings = get_settings()
    manager = MemoryManager(settings)

    final = state.get("final_answer", "")
    session_id = state.get("session_id", "")

    if final and session_id:
        manager.store_long_term(
            content=f"Q: {state['user_input']}\nA: {final[:500]}",
            session_id=session_id,
            memory_type="task_result",
        )

    return {
        **state,
        "messages": state.get("messages", []) + [
            AIMessage(
                content=(
                    f"✅ **Final Answer**\n\n{final}"
                    if final else
                    "⚠️ No final answer was produced."
                )
            )
        ],
    }


async def increment_retry(state: AgentState) -> AgentState:
    """Increment retry counter before re-running task executor."""
    return {
        **state,
        "retry_count": state.get("retry_count", 0) + 1,
        "completed_tasks": [],  # Reset so executor re-runs the full plan
        "draft_answer": "",
    }


# ------------------------------------------------------------------ #
#  Graph assembly
# ------------------------------------------------------------------ #

def build_agent_graph(use_memory_saver: bool = True) -> StateGraph:
    """
    Assemble and compile the full LangGraph agent workflow.

    Args:
        use_memory_saver: Enable in-process checkpointing (for streaming)

    Returns:
        Compiled LangGraph application
    """
    graph = StateGraph(AgentState)

    # ----- Register nodes -----
    graph.add_node("memory_load", run_memory_agent)
    graph.add_node("intent_analyzer", run_intent_analyzer)
    graph.add_node("planner", run_planner)
    graph.add_node("human_checkpoint", human_checkpoint_node)
    graph.add_node("researcher", run_researcher)
    graph.add_node("rag_agent", run_rag_agent)
    graph.add_node("task_executor", run_task_executor)
    graph.add_node("retry_increment", increment_retry)
    graph.add_node("verifier", run_verifier)
    graph.add_node("memory_save", memory_save_node)

    # ----- Entry point -----
    graph.add_edge(START, "memory_load")
    graph.add_edge("memory_load", "intent_analyzer")
    graph.add_edge("intent_analyzer", "planner")

    # ----- Planner → human check or tool router -----
    graph.add_conditional_edges(
        "planner",
        route_after_planner,
        {
            "human_checkpoint": "human_checkpoint",
            "tool_router": "researcher",  # Default: start with research
        },
    )

    # ----- Human checkpoint -----
    graph.add_conditional_edges(
        "human_checkpoint",
        route_after_human,
        {
            "tool_router": "researcher",
            END: END,
        },
    )

    # ----- Researcher → optional RAG → executor -----
    graph.add_conditional_edges(
        "researcher",
        route_after_researcher,
        {
            "rag_agent": "rag_agent",
            "task_executor": "task_executor",
        },
    )

    graph.add_edge("rag_agent", "task_executor")

    # ----- Task executor loop -----
    graph.add_conditional_edges(
        "task_executor",
        should_continue_tasks,
        {
            "task_executor": "task_executor",
            "verifier": "verifier",
        },
    )

    # ----- Verifier → retry or finalize -----
    graph.add_conditional_edges(
        "verifier",
        route_after_verification,
        {
            "task_executor": "retry_increment",
            "memory_save": "memory_save",
        },
    )

    graph.add_edge("retry_increment", "task_executor")
    graph.add_edge("memory_save", END)

    # ----- Compile -----
    checkpointer = MemorySaver() if use_memory_saver else None
    compiled = graph.compile(checkpointer=checkpointer)

    logger.info("[Workflow] Agent graph compiled successfully")
    return compiled


# Singleton compiled graph — import and call this from FastAPI
_graph = None


def get_agent_graph():
    """Return the singleton compiled agent graph."""
    global _graph
    if _graph is None:
        _graph = build_agent_graph()
    return _graph
