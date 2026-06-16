"""
AgentForge AI — Task Executor
Executes individual planned tasks using available tools and LLM reasoning.
"""

import logging
from datetime import datetime, timezone

from langchain_core.messages import AIMessage, SystemMessage
from langchain_core.prompts import ChatPromptTemplate

from backend.config import get_settings
from backend.graph.state import AgentState
from backend.llm.factory import create_llm
from backend.tools.calculator import calculate
from backend.tools.file_tool import read_file, write_report

logger = logging.getLogger(__name__)


EXECUTOR_PROMPT = """You are a task execution agent. You will execute one specific task 
from a larger plan and produce a concrete result.

ORIGINAL USER REQUEST: {user_input}
FULL PLAN: {full_plan}
CURRENT TASK: {current_task}
TASK NUMBER: {task_num} of {total_tasks}

AVAILABLE CONTEXT:
- Search Results: {search_summary}
- RAG Context: {rag_summary}
- Previous Task Results: {previous_results}

Execute the current task thoroughly and produce a clear, actionable result.
If this is the final task, compile a comprehensive final answer."""


async def run_task_executor(state: AgentState) -> AgentState:
    """
    Node: Execute the next task in the plan.
    
    Picks the next incomplete task, executes it using appropriate tools,
    and updates completed_tasks.
    """
    settings = get_settings()
    plan = state.get("plan", [])
    completed = state.get("completed_tasks", [])
    
    # ----- Determine Next Task -----
    remaining = [t for t in plan if t not in completed]
    if not remaining:
        logger.info("[Executor] All tasks completed.")
        return state
    
    current_task = remaining[0]
    task_num = len(completed) + 1
    
    logger.info(f"[Executor] Task {task_num}/{len(plan)}: '{current_task[:60]}'")
    
    # ----- Route to Specialized Tool if Needed -----
    tool_result = await _route_to_tool(current_task, state, settings)
    
    # ----- LLM Execution -----
    llm = create_llm(settings)
    
    search_summary = _summarize_list(
        [r.get("content", "")[:200] for r in state.get("search_results", [])[:3]]
    )
    rag_summary = _summarize_list(
        [d["content"][:200] for d in state.get("rag_context", [])[:3]]
    )
    previous_results = _get_previous_results(state)
    
    prompt = ChatPromptTemplate.from_messages([
        SystemMessage(content=EXECUTOR_PROMPT.format(
            user_input=state["user_input"],
            full_plan="\n".join(f"{i+1}. {t}" for i, t in enumerate(plan)),
            current_task=current_task + (f"\n\nTool Result: {tool_result}" if tool_result else ""),
            task_num=task_num,
            total_tasks=len(plan),
            search_summary=search_summary or "None available",
            rag_summary=rag_summary or "None available",
            previous_results=previous_results or "None yet",
        )),
    ])
    
    chain = prompt | llm
    response = await chain.ainvoke({})
    task_result = response.content
    
    # ----- Update State -----
    new_completed = completed + [current_task]
    is_last_task = len(new_completed) == len(plan)
    
    trace_entry = {
        "node": "task_executor",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "task": current_task,
        "task_num": task_num,
        "tool_used": bool(tool_result),
        "result_preview": task_result[:200],
    }
    
    tool_results = state.get("tool_results", [])
    if tool_result:
        tool_results = tool_results + [{"task": current_task, "result": tool_result}]
    
    return {
        **state,
        "current_task": current_task,
        "completed_tasks": new_completed,
        "tool_results": tool_results,
        "draft_answer": task_result if is_last_task else state.get("draft_answer", ""),
        "execution_trace": state.get("execution_trace", []) + [trace_entry],
        "messages": state.get("messages", []) + [
            AIMessage(
                content=(
                    f"⚙️ **Task {task_num}/{len(plan)} Complete**\n\n"
                    f"*{current_task}*\n\n"
                    f"{task_result[:400]}{'...' if len(task_result) > 400 else ''}"
                )
            )
        ],
    }


async def _route_to_tool(task: str, state: AgentState, settings) -> str:
    """Route task to appropriate tool based on keywords."""
    task_lower = task.lower()
    
    # Calculator
    if any(kw in task_lower for kw in ["calculat", "compute", "math", "formula"]):
        try:
            # Extract expression from task
            import re
            expr_match = re.search(r"[\d\+\-\*\/\(\)\.\^%\s]+", task)
            if expr_match:
                result = calculate(expr_match.group().strip())
                return f"Calculation result: {result}"
        except Exception as e:
            logger.debug(f"Calculator routing failed: {e}")
    
    # File read
    if any(kw in task_lower for kw in ["read file", "load file", "open file"]):
        try:
            result = read_file(settings.upload_dir)
            return result
        except Exception as e:
            logger.debug(f"File read routing failed: {e}")
    
    return ""


def _summarize_list(items: list[str]) -> str:
    """Join list items into a readable summary."""
    return " ... ".join(items) if items else ""


def _get_previous_results(state: AgentState) -> str:
    """Extract recent task results from message history."""
    messages = state.get("messages", [])
    executor_msgs = [
        m.content for m in messages
        if hasattr(m, "content") and "Task" in str(m.content)
    ]
    return "\n".join(executor_msgs[-3:]) if executor_msgs else ""
