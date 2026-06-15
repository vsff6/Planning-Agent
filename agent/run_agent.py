"""
run_agent.py — Tests the full negotiation flow across 4 turns.
"""
import sys, os
sys.path.insert(0, "/home/claude/tools")
sys.path.insert(0, "/home/claude/agent")
os.environ["PLANT_DATA_DIR"] = "/home/claude/plant_data"

from langchain_core.messages import HumanMessage
from graph import planning_graph

DIV = "\n" + "="*65 + "\n"

def run_turn(human_input: str, prev: dict | None = None) -> dict:
    # Detect if we are continuing a negotiation mid-session
    is_negotiating = (
        prev is not None
        and prev.get("phase") == "negotiation"
        and prev.get("human_decision") == "negotiating"
        and prev.get("negotiation_round", 0) > 0
    )
    state = {
        "messages":            [HumanMessage(content=human_input)],
        "human_input":         human_input,
        "planning_context":    {},
        "disruptions":         prev.get("disruptions", []) if prev else [],
        "schedules":           prev.get("schedules", {}) if prev else {},
        "recommendation":      prev.get("recommendation", "") if prev else "",
        "best_strategy":       prev.get("best_strategy", "") if prev else "",
        "kpi_summary":         prev.get("kpi_summary", {}) if prev else {},
        # Preserve human_decision so orchestrator can detect negotiation continuation
        "human_decision":      prev.get("human_decision", "") if is_negotiating else "",
        "pending_question":    "",
        "negotiation_round":   prev.get("negotiation_round", 0) if prev else 0,
        "negotiation_history": prev.get("negotiation_history", []) if prev else [],
        "tradeoff_proposals":  prev.get("tradeoff_proposals", []) if prev else [],
        "replan_reason":       "",
        "phase":               prev.get("phase", "intake") if prev else "intake",
        "iterations":          0,
    }
    return planning_graph.invoke(state)

def print_messages(state, label):
    print(DIV + f"  {label}" + DIV)
    for msg in state.get("messages", []):
        if type(msg).__name__ == "AIMessage" and msg.content.strip():
            print(msg.content)
    print(f"\n  phase={state.get('phase')} | decision={state.get('human_decision')} | round={state.get('negotiation_round')}")


# Turn 1 — baseline planning
s1 = run_turn("Plan the next 24 hours.")
print_messages(s1, "TURN 1 — Baseline planning")

# Turn 2 — planner engages with first proposal
s2 = run_turn("Yes to P1 — I'm ok with more changeover if it means more throughput.", s1)
print_messages(s2, "TURN 2 — Planner accepts P1")

# Turn 3 — planner sees what-if, asks about P2
s3 = run_turn("Interesting. What about P2 — how many orders would actually be late?", s2)
print_messages(s3, "TURN 3 — Planner asks about P2")

# Turn 4 — planner approves
s4 = run_turn("Ok, let's go with the current recommendation.", s3)
print_messages(s4, "TURN 4 — Planner approves")
print(f"\nFinal decision: {s4.get('human_decision')} | Final plan: {s4.get('best_strategy')}")