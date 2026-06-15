"""
graph.py — LangGraph StateGraph with watchdog, prioritisation, and negotiation.

Flow:
  START → watchdog → orchestrator → prioritisation → planner → evaluator → negotiation → END
                          ↑ (replan loop) ←──────────────────────────────────┘
"""
import sys
sys.path.insert(0, "/home/claude/tools")
sys.path.insert(0, "/home/claude/agent")

from langgraph.graph import StateGraph, END
from state import PlanningState
from nodes import (
    watchdog_node, orchestrator_node, prioritisation_node,
    planner_node, evaluator_node, negotiation_node
)

MAX_ITERATIONS = 5


def route_from_orchestrator(state: PlanningState) -> str:
    if (state.get("phase") == "negotiation"
            and state.get("human_decision") == "negotiating"
            and state.get("negotiation_round", 0) > 0):
        return "negotiation"
    if state.get("iterations", 0) >= MAX_ITERATIONS:
        return "evaluator"
    return "prioritisation"


def route_from_negotiation(state: PlanningState) -> str:
    decision = state.get("human_decision", "")
    if decision == "approved":
        # Save disruptions to history log on approval
        disruptions = state.get("disruptions", [])
        if disruptions:
            from tools.memory_tools import save_session_disruptions
            save_session_disruptions(disruptions)
        return END
    elif decision == "replan":
        return "orchestrator"
    return END


def build_graph():
    graph = StateGraph(PlanningState)

    graph.add_node("watchdog",       watchdog_node)
    graph.add_node("orchestrator",   orchestrator_node)
    graph.add_node("prioritisation", prioritisation_node)
    graph.add_node("planner",        planner_node)
    graph.add_node("evaluator",      evaluator_node)
    graph.add_node("negotiation",    negotiation_node)

    graph.set_entry_point("watchdog")
    graph.add_edge("watchdog", "orchestrator")

    graph.add_conditional_edges("orchestrator", route_from_orchestrator, {
        "prioritisation": "prioritisation",
        "evaluator":      "evaluator",
        "negotiation":    "negotiation",
    })
    graph.add_edge("prioritisation", "planner")
    graph.add_edge("planner",        "evaluator")
    graph.add_edge("evaluator",      "negotiation")
    graph.add_conditional_edges("negotiation", route_from_negotiation, {
        "orchestrator": "orchestrator",
        END:            END,
    })

    return graph.compile()


planning_graph = build_graph()