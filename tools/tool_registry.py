"""
tool_registry.py — Central registry of all agent tools.
"""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))

from data_tools import (
    get_planning_context, get_all_orders, get_order, get_high_priority_orders,
    get_all_lines, get_line_status, get_available_lines_for_family,
    get_inventory_status, get_inventory_for_order, get_shift_coverage,
    get_order_prioritisation_context,
)
from schedule_tools import (
    run_schedule, run_all_scenarios, get_schedule_tasks, get_late_orders,
    get_line_utilization, validate_order_on_line, get_feasible_lines_for_order,
    run_what_if_scenario,
)
from disruption_tools import (
    get_current_disruptions, apply_machine_down, apply_rush_order,
    apply_inventory_cut, apply_order_cancel, replan_after_disruption, reset_disruptions,
)
from memory_tools import (
    analyse_disruption_patterns, get_disruption_history_summary,
    save_session_disruptions, load_disruption_log,
)

TOOL_DEFINITIONS = [
    # DATA
    {"fn": get_planning_context,            "name": "get_planning_context",            "category": "data",      "description": "Returns 24h planning session summary: orders, lines, inventory alerts, total demand. Call first."},
    {"fn": get_all_orders,                  "name": "get_all_orders",                  "category": "data",      "description": "Returns all production orders with priority, quantity, due date, product family."},
    {"fn": get_order,                       "name": "get_order",                       "category": "data",      "description": "Returns full details for one order including estimated production time. Args: order_id (str)."},
    {"fn": get_high_priority_orders,        "name": "get_high_priority_orders",        "category": "data",      "description": "Returns High priority orders sorted by due date. Use during disruptions for quick triage."},
    {"fn": get_all_lines,                   "name": "get_all_lines",                   "category": "data",      "description": "Returns all production lines with capacity and allowed product families."},
    {"fn": get_line_status,                 "name": "get_line_status",                 "category": "data",      "description": "Returns capacity, efficiency, maintenance windows for a line. Args: line_id (str)."},
    {"fn": get_available_lines_for_family,  "name": "get_available_lines_for_family",  "category": "data",      "description": "Returns lines capable of running a product family. Args: product_family (str)."},
    {"fn": get_inventory_status,            "name": "get_inventory_status",            "category": "data",      "description": "Returns inventory for all materials. Flags items below reorder point or with shortfall."},
    {"fn": get_inventory_for_order,         "name": "get_inventory_for_order",         "category": "data",      "description": "Returns inventory sufficiency for a specific order. Args: order_id (str)."},
    {"fn": get_shift_coverage,              "name": "get_shift_coverage",              "category": "data",      "description": "Returns which shift covers a datetime and worker count. Args: target_datetime (YYYY-MM-DD HH:MM)."},
    {"fn": get_order_prioritisation_context,"name": "get_order_prioritisation_context","category": "data",      "description": "Returns enriched order data for agent reasoning: urgency ratio, capable lines, inventory coverage, blocking risk."},
    # SCHEDULING
    {"fn": run_schedule,                    "name": "run_schedule",                    "category": "scheduling","description": "Runs one scheduling strategy. Args: strategy ('Priority+EDD'|'EDD only'|'Throughput first'|'Changeover min')."},
    {"fn": run_all_scenarios,               "name": "run_all_scenarios",               "category": "scheduling","description": "Generates all 4 strategies, ranks by KPI, returns comparison table and recommendation."},
    {"fn": get_schedule_tasks,              "name": "get_schedule_tasks",              "category": "scheduling","description": "Returns task list for a schedule. Args: strategy (str), line_id (str, optional)."},
    {"fn": get_late_orders,                 "name": "get_late_orders",                 "category": "scheduling","description": "Returns all late orders for a schedule. Args: strategy (str)."},
    {"fn": get_line_utilization,            "name": "get_line_utilization",            "category": "scheduling","description": "Returns per-line utilization breakdown. Args: strategy (str)."},
    {"fn": validate_order_on_line,          "name": "validate_order_on_line",          "category": "scheduling","description": "Validates if an order can run on a line at a time. Args: order_id, line_id, start_time (YYYY-MM-DD HH:MM)."},
    {"fn": get_feasible_lines_for_order,    "name": "get_feasible_lines_for_order",    "category": "scheduling","description": "Returns all lines that can accept an order at a given time. Args: order_id, start_time."},
    {"fn": run_what_if_scenario,            "name": "run_what_if_scenario",            "category": "scheduling","description": "Runs a what-if schedule. Args: constraint ('minimize_changeover'|'minimize_lateness'|'maximize_throughput'|'protect_customer'|'protect_orders'|'free_line'), value (str)."},
    # DISRUPTION
    {"fn": get_current_disruptions,         "name": "get_current_disruptions",         "category": "disruption","description": "Returns log of all disruptions applied this session."},
    {"fn": apply_machine_down,              "name": "apply_machine_down",              "category": "disruption","description": "Takes a line offline for N hours. Args: line_id, start_time, duration_h (int), reason (str)."},
    {"fn": apply_rush_order,                "name": "apply_rush_order",                "category": "disruption","description": "Adds a new urgent order. Args: product_id, qty_kg, due_hours (int), customer (str)."},
    {"fn": apply_inventory_cut,             "name": "apply_inventory_cut",             "category": "disruption","description": "Reduces inventory by percentage. Args: product_id, cut_pct (float), reason (str)."},
    {"fn": apply_order_cancel,              "name": "apply_order_cancel",              "category": "disruption","description": "Cancels an existing order. Args: order_id, reason (str)."},
    {"fn": replan_after_disruption,         "name": "replan_after_disruption",         "category": "disruption","description": "Generates revised schedules using current disrupted state. Args: n_scenarios (int, default 3)."},
    {"fn": reset_disruptions,               "name": "reset_disruptions",               "category": "disruption","description": "Clears all disruptions and resets to original plant data."},
    # MEMORY
    {"fn": analyse_disruption_patterns,     "name": "analyse_disruption_patterns",     "category": "memory",   "description": "Reads disruption_log.json and detects patterns: recurring failures, inventory droughts, time clusters, trends."},
    {"fn": get_disruption_history_summary,  "name": "get_disruption_history_summary",  "category": "memory",   "description": "Returns concise history summary: session count, total events, most affected line."},
    {"fn": save_session_disruptions,        "name": "save_session_disruptions",        "category": "memory",   "description": "Appends this session's disruptions to the persistent log. Args: disruptions (list), session_id (str)."},
    {"fn": load_disruption_log,             "name": "load_disruption_log",             "category": "memory",   "description": "Loads full disruption log from disk. Returns list of session records."},
]

TOOLS    = [t["fn"] for t in TOOL_DEFINITIONS]
_tool_map = {t["name"]: t for t in TOOL_DEFINITIONS}

def get_tool(name: str):
    if name not in _tool_map:
        raise KeyError(f"Tool '{name}' not found. Available: {list(_tool_map.keys())}")
    return _tool_map[name]["fn"]

def list_tools(category: str = None) -> list[dict]:
    tools = TOOL_DEFINITIONS if not category else [t for t in TOOL_DEFINITIONS if t["category"] == category]
    return [{"name": t["name"], "category": t["category"], "description": t["description"]} for t in tools]

def tool_summary() -> str:
    categories = {}
    for t in TOOL_DEFINITIONS:
        categories.setdefault(t["category"], []).append(t)
    lines = [f"Available tools ({len(TOOL_DEFINITIONS)} total):\n"]
    for cat, tools in categories.items():
        lines.append(f"[{cat.upper()}]")
        for t in tools:
            lines.append(f"  {t['name']}: {t['description']}")
        lines.append("")
    return "\n".join(lines)