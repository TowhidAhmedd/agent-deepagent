"""
AgentForge AI — Planner Agent
Analyzes user intent and creates a structured execution plan.
"""

import json
import logging
from datetime import datetime, timezone

from langchain_core.messages import AIMessage, SystemMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate

from backend.config import get_settings
from backend.graph.state import AgentState
from backend.llm.factory import create_llm

logger = logging.getLogger(__name__)

# ----- Prompts -----

INTENT_ANALYZER_PROMPT = """You are an intent analyzer for an autonomous AI agent platform.

Analyze the user's request and classify it into one of these intents:
- research: Needs web search or information gathering
- analysis: Needs data analysis or comparison
- document_qa: Questions about uploaded documents
- report_generation: Create structured reports or summaries
- calculation: Mathematical or logical computation
- general_qa: General knowledge question
- multi_step: Complex task requiring multiple operations

Respond with ONLY a JSON object:
{{
  "intent": "<intent_type>",
  "requires_rag": <true/false>,
  "requires_web_search": <true/false>,
  "requires_calculation": <true/false>,
  "requires_file_output": <true/false>,
  "complexity": "simple|medium|complex"
}}"""

PLANNER_PROMPT = """You are a senior AI planning agent. Your job is to decompose complex user goals 
into clear, actionable subtasks that an execution agent can carry out one by one.

User Intent: {intent}
User Request: {user_input}

Create a detailed execution plan. Respond with ONLY a JSON object:
{{
  "plan_title": "<short descriptive title>",
  "tasks": [
    {{
      "step": 1,
      "action": "<action verb>",
      "description": "<what to do>",
      "tool": "<web_search|rag_retrieval|calculator|file_read|file_write|llm_reasoning|none>",
      "expected_output": "<what this step produces>"
    }}
  ],
  "estimated_complexity": "simple|medium|complex",
  "requires_human_approval": <true/false>
}}

Rules:
- Keep tasks atomic (one action per task)
- Order tasks logically (dependencies first)
- Only request human approval for irreversible actions (sending email, deleting data, etc.)
- Maximum 8 tasks for complex requests"""


async def run_intent_analyzer(state: AgentState) -> AgentState:
    """
    Node: Classify user intent from raw input.
    Sets: state.intent
    """
    logger.info(f"[IntentAnalyzer] Analyzing: '{state['user_input'][:80]}...'")
    
    settings = get_settings()
    llm = create_llm(settings)
    
    prompt = ChatPromptTemplate.from_messages([
        SystemMessage(content=INTENT_ANALYZER_PROMPT),
        HumanMessage(content=f"Analyze this request: {state['user_input']}")
    ])
    
    chain = prompt | llm
    response = await chain.ainvoke({})
    
    try:
        content = response.content
        # Strip markdown code fences if present
        if "```" in content:
            content = content.split("```")[1]
            if content.startswith("json"):
                content = content[4:]
        intent_data = json.loads(content.strip())
        intent = intent_data.get("intent", "general_qa")
    except (json.JSONDecodeError, KeyError) as e:
        logger.warning(f"[IntentAnalyzer] JSON parse failed: {e}. Defaulting to general_qa.")
        intent = "general_qa"
        intent_data = {}

    trace_entry = {
        "node": "intent_analyzer",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "input": state["user_input"][:200],
        "output": intent_data,
    }

    return {
        **state,
        "intent": intent,
        "execution_trace": state.get("execution_trace", []) + [trace_entry],
        "messages": state.get("messages", []) + [
            AIMessage(content=f"🔍 Intent identified: **{intent}**")
        ],
    }


async def run_planner(state: AgentState) -> AgentState:
    """
    Node: Create step-by-step execution plan.
    Sets: state.plan, state.requires_human_approval
    """
    logger.info(f"[Planner] Creating plan for intent: {state.get('intent')}")
    
    settings = get_settings()
    llm = create_llm(settings)
    
    prompt = ChatPromptTemplate.from_messages([
        SystemMessage(content=PLANNER_PROMPT.format(
            intent=state.get("intent", "general_qa"),
            user_input=state["user_input"]
        )),
    ])
    
    chain = prompt | llm
    response = await chain.ainvoke({})
    
    try:
        content = response.content
        if "```" in content:
            content = content.split("```")[1]
            if content.startswith("json"):
                content = content[4:]
        plan_data = json.loads(content.strip())
        tasks = [t["description"] for t in plan_data.get("tasks", [])]
        requires_approval = plan_data.get("requires_human_approval", False)
        plan_title = plan_data.get("plan_title", "Execution Plan")
    except (json.JSONDecodeError, KeyError) as e:
        logger.warning(f"[Planner] Plan parsing failed: {e}. Using fallback plan.")
        tasks = [f"Process the request: {state['user_input']}"]
        requires_approval = False
        plan_title = "Simple Task"
        plan_data = {}

    # Format plan as readable message
    plan_display = "\n".join(f"  {i+1}. {t}" for i, t in enumerate(tasks))
    
    trace_entry = {
        "node": "planner",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "plan_title": plan_title,
        "task_count": len(tasks),
        "raw_plan": plan_data,
    }

    return {
        **state,
        "plan": tasks,
        "completed_tasks": [],
        "requires_human_approval": requires_approval,
        "execution_trace": state.get("execution_trace", []) + [trace_entry],
        "messages": state.get("messages", []) + [
            AIMessage(
                content=f"📋 **{plan_title}**\n\nExecution plan created:\n{plan_display}"
            )
        ],
    }
