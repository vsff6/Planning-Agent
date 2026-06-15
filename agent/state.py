"""
state.py — Shared state for all LangGraph nodes.
"""
from typing import TypedDict, Annotated
from langchain_core.messages import BaseMessage
import operator

class PlanningState(TypedDict):
    messages:                     Annotated[list[BaseMessage], operator.add]
    planning_context:             dict
    disruptions:                  list[dict]
    schedules:                    dict
    recommendation:               str
    best_strategy:                str
    kpi_summary:                  dict
    human_input:                  str
    human_decision:               str
    pending_question:             str
    negotiation_round:            int
    negotiation_history:          list[dict]
    tradeoff_proposals:           list[dict]
    # ── Prioritisation ────────────────────────────────────────────────────────
    ranked_order_ids:             list[str]   # agent-reasoned priority order
    prioritisation_reasoning:     list[dict]  # per-order signal + reason
    # ── Learned preferences ──────────────────────────────────────────────────
    learned_weights:  dict   # KPI weights adjusted from past sessions
    learning_summary: str    # human-readable summary of what was learned

    # ── Control flow ─────────────────────────────────────────────────────────
    phase:          str
    replan_reason:  str
    iterations:     int