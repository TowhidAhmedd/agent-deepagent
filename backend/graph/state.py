"""
AgentForge AI — Graph State
Shared state schema for the LangGraph agent workflow.
All agents read from and write to this typed state.
"""

from typing import Annotated, Any, Optional
from typing_extensions import TypedDict

from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """
    Central state object passed through every node in the agent graph.
    
    Design principle: Append-only for messages (via add_messages reducer),
    overwrite for everything else.
    """

    # ----- User Input -----
    user_input: str                          # Raw user query
    session_id: str                          # Unique conversation session ID
    
    # ----- Conversation History -----
    messages: Annotated[list, add_messages]  # Full message history (auto-appended)
    
    # ----- Planning -----
    intent: Optional[str]                    # Classified user intent
    plan: Optional[list[str]]               # List of subtasks from Planner Agent
    current_task: Optional[str]             # Currently executing subtask
    completed_tasks: list[str]              # Tasks already executed
    
    # ----- Research & Retrieval -----
    search_results: list[dict]              # Web search tool results
    rag_context: list[dict]                 # Retrieved RAG chunks (Pinecone)
    graph_rag_context: list[dict]           # Retrieved Graph RAG entities (Neo4j)
    
    # ----- Tool Execution -----
    tool_calls: list[dict]                  # History of tool invocations
    tool_results: list[dict]               # Tool execution outputs
    
    # ----- Memory -----
    short_term_memory: list[dict]          # Recent conversation context
    long_term_memory: list[dict]           # Retrieved long-term memories
    
    # ----- Outputs -----
    draft_answer: Optional[str]            # Unverified answer from Task Executor
    final_answer: Optional[str]           # Verified final response
    
    # ----- Verification -----
    verification_passed: bool              # Whether verifier approved the answer
    verification_feedback: Optional[str]  # Feedback if verification failed
    
    # ----- Control Flow -----
    retry_count: int                       # Number of retries so far
    error: Optional[str]                   # Last error message if any
    requires_human_approval: bool          # Flag for human-in-the-loop step
    human_approved: Optional[bool]        # Result of human approval
    
    # ----- Metadata -----
    execution_trace: list[dict]            # Step-by-step execution log
    token_usage: dict[str, int]           # Running token consumption
