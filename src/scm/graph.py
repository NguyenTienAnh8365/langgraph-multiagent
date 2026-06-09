"""Build LangGraph: Orchestrator -> fan-out 4 specialist -> Aggregate ->
Risk -> Planner -> Validator -> Final.
"""

from __future__ import annotations

from typing import Any, Dict

from langgraph.graph import END, START, StateGraph

from .agents import SCState, build_nodes
from .llm import LLMClient

SPECIALISTS = ("demand", "inventory", "supplier", "logistics")


def build_graph(llm: LLMClient, agent_mode: str = "deterministic",
                all_tools: Dict[str, Any] | None = None,
                react_agents: Dict[str, Any] | None = None):
    nodes = build_nodes(llm, agent_mode, all_tools, react_agents)
    b = StateGraph(SCState)

    for name, fn in nodes.items():
        b.add_node(name, fn)

    b.add_edge(START, "orchestrator")
    for s in SPECIALISTS:                 # fan-out song song
        b.add_edge("orchestrator", s)
        b.add_edge(s, "aggregate")        # fan-in
    b.add_edge("aggregate", "risk")
    b.add_edge("risk", "planner")
    b.add_edge("planner", "validator")

    def after_validation(state: Dict[str, Any]) -> str:
        validation = state.get("validation_result") or {}
        if validation.get("valid"):
            return "final"
        if int(state.get("retry_count", 0)) < int(state.get("max_retries", 2)):
            return "planner"
        return "final"

    b.add_conditional_edges(
        "validator",
        after_validation,
        {"planner": "planner", "final": "final"},
    )
    b.add_edge("final", END)

    return b.compile()
