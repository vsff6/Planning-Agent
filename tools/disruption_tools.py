"""
disruption_tools.py
-------------------
Tools for injecting disruptions into the plant state and triggering replanning.
This is where the demo gets interesting — agents detect, assess, and replan.

Disruption types supported:
    - machine_down     : A line loses capacity for N hours
    - order_rush       : A new urgent order arrives mid-session
    - inventory_cut    : A material shortage reduces available stock
    - order_cancel     : An existing order is cancelled
"""

import copy
import pandas as pd
from datetime import datetime, timedelta
from data_loader import load_data, reset_cache, PLANNING_START, PLANNING_END
from engine.scheduler   import GreedyScheduler
from engine.kpi_evaluator import KPIEvaluator

# Disruption log — all applied disruptions tracked here
_disruption_log: list[dict] = []
_disrupted_data: dict | None = None  # Mutated copy of plant data


def get_current_disruptions() -> dict:
    """Returns the log of all disruptions applied in this session."""
    return {
        "count":       len(_disruption_log),
        "disruptions": _disruption_log
    }


# ── Disruption injectors ──────────────────────────────────────────────────────

def apply_machine_down(
    line_id:    str,
    start_time: str,
    duration_h: int,
    reason:     str = "Unplanned breakdown"
) -> dict:
    """
    Takes a production line offline for a given duration.
    Adds a maintenance window that blocks the line.
    Agents call this to simulate a machine breakdown scenario.

    start_time format: YYYY-MM-DD HH:MM
    """
    global _disrupted_data

    data = _get_or_clone_data()

    try:
        dt      = datetime.strptime(start_time, "%Y-%m-%d %H:%M")
        end_dt  = dt + timedelta(hours=duration_h)
    except ValueError:
        return {"error": f"Invalid start_time. Use YYYY-MM-DD HH:MM"}

    lines = data["lines"]["line_id"].tolist()
    if line_id not in lines:
        return {"error": f"Line {line_id} not found"}

    new_maint = pd.DataFrame([{
        "line_id":    line_id,
        "start_time": dt.strftime("%Y-%m-%d %H:%M"),
        "end_time":   end_dt.strftime("%Y-%m-%d %H:%M"),
        "type":       f"DISRUPTION: {reason}",
    }])
    data["maintenance"] = pd.concat([data["maintenance"], new_maint], ignore_index=True)

    event = {
        "type":       "machine_down",
        "line_id":    line_id,
        "start_time": start_time,
        "end_time":   end_dt.strftime("%Y-%m-%d %H:%M"),
        "duration_h": duration_h,
        "reason":     reason,
        "impact":     f"Line {line_id} unavailable {duration_h}h from {start_time}"
    }
    _disruption_log.append(event)

    return {
        "status":      "applied",
        "disruption":  event,
        "message":     f"Line {line_id} is now down for {duration_h}h starting {start_time}. "
                       f"Run replan_after_disruption() to generate revised schedules."
    }


def apply_rush_order(
    product_id: str,
    qty_kg:     float,
    due_hours:  int = 8,
    customer:   str = "RUSH_CUSTOMER"
) -> dict:
    """
    Injects a new high-priority rush order into the order pool.
    Agents use this to simulate urgent customer requests arriving mid-shift.

    due_hours: hours from planning start until due
    """
    global _disrupted_data

    data = _get_or_clone_data()

    products = data["products"]
    if not (products["product_id"] == product_id).any():
        return {"error": f"Product {product_id} not found"}

    product    = products[products["product_id"] == product_id].iloc[0]
    due_dt     = PLANNING_START + timedelta(hours=due_hours)
    new_order_id = f"RUSH{len(_disruption_log)+1:04d}"

    new_order = pd.DataFrame([{
        "order_id":       new_order_id,
        "product_id":     product_id,
        "product_family": product["family"],
        "qty_kg":         qty_kg,
        "due_datetime":   due_dt.strftime("%Y-%m-%d %H:%M"),
        "priority":       "High",
        "customer":       customer,
        "status":         "Rush",
    }])
    data["orders"] = pd.concat([data["orders"], new_order], ignore_index=True)

    event = {
        "type":        "order_rush",
        "order_id":    new_order_id,
        "product_id":  product_id,
        "product_family": product["family"],
        "qty_kg":      qty_kg,
        "due_datetime":due_dt.strftime("%Y-%m-%d %H:%M"),
        "customer":    customer,
        "impact":      f"New rush order {new_order_id}: {qty_kg:.0f} kg of {product['description']} due by {due_dt.strftime('%H:%M')}"
    }
    _disruption_log.append(event)

    return {
        "status":     "applied",
        "disruption": event,
        "message":    f"Rush order {new_order_id} added. Run replan_after_disruption() to reschedule."
    }


def apply_inventory_cut(
    product_id:    str,
    cut_pct:       float = 50.0,
    reason:        str = "Supplier delivery failure"
) -> dict:
    """
    Reduces available inventory for a product by a percentage.
    Simulates a supplier failure or quality rejection scenario.

    cut_pct: percentage of stock to remove (0–100)
    """
    global _disrupted_data

    data = _get_or_clone_data()
    inv  = data["inventory"]

    if not (inv["product_id"] == product_id).any():
        return {"error": f"Product {product_id} not found in inventory"}

    idx          = inv[inv["product_id"] == product_id].index[0]
    original_kg  = inv.at[idx, "stock_kg"]
    reduction_kg = round(original_kg * cut_pct / 100, 1)
    new_stock    = round(original_kg - reduction_kg, 1)

    data["inventory"].at[idx, "stock_kg"] = new_stock

    event = {
        "type":         "inventory_cut",
        "product_id":   product_id,
        "original_kg":  original_kg,
        "reduction_kg": reduction_kg,
        "new_stock_kg": new_stock,
        "cut_pct":      cut_pct,
        "reason":       reason,
        "impact":       f"{product_id} stock reduced from {original_kg:.0f} to {new_stock:.0f} kg (-{cut_pct:.0f}%)"
    }
    _disruption_log.append(event)

    return {
        "status":     "applied",
        "disruption": event,
        "message":    f"Inventory for {product_id} cut by {cut_pct}%. Run replan_after_disruption() to reassess feasibility."
    }


def apply_order_cancel(order_id: str, reason: str = "Customer request") -> dict:
    """
    Cancels an existing order. Frees up capacity for other orders.
    """
    global _disrupted_data

    data   = _get_or_clone_data()
    orders = data["orders"]

    if not (orders["order_id"] == order_id).any():
        return {"error": f"Order {order_id} not found"}

    order_row = orders[orders["order_id"] == order_id].iloc[0].to_dict()
    data["orders"] = orders[orders["order_id"] != order_id].reset_index(drop=True)

    event = {
        "type":        "order_cancel",
        "order_id":    order_id,
        "product_id":  order_row["product_id"],
        "qty_kg":      order_row["qty_kg"],
        "priority":    order_row["priority"],
        "reason":      reason,
        "impact":      f"Order {order_id} removed — {order_row['qty_kg']:.0f} kg capacity freed"
    }
    _disruption_log.append(event)

    return {
        "status":     "applied",
        "disruption": event,
        "message":    f"Order {order_id} cancelled. Run replan_after_disruption() to update the schedule."
    }


# ── Replanning ────────────────────────────────────────────────────────────────

def replan_after_disruption(n_scenarios: int = 3) -> dict:
    """
    Generates revised schedules using the current (disrupted) plant state.
    Returns ranked alternatives with KPI comparison and recommendation.
    This is the core replanning tool — agents call this after applying disruptions.
    """
    if not _disruption_log:
        return {"warning": "No disruptions applied. Use run_all_scenarios() for baseline planning."}

    data = _get_or_clone_data()

    scheduler = GreedyScheduler(data, PLANNING_START, PLANNING_END)
    evaluator = KPIEvaluator()

    schedules = scheduler.run_scenarios(data["orders"], n=n_scenarios)
    scored    = evaluator.rank(schedules)

    # Store in schedule_tools for downstream inspection
    import schedule_tools
    schedule_tools._schedule_store = {s.schedule.name: s.schedule for s in scored}
    schedule_tools._scored_store   = scored

    return {
        "disruptions_applied": len(_disruption_log),
        "disruption_summary": [d["impact"] for d in _disruption_log],
        "ranked_schedules": [
            {
                "rank":      ss.rank,
                "name":      ss.schedule.name,
                "score":     ss.score,
                "kpis":      ss.schedule.kpis,
                "strengths": ss.strengths,
                "weaknesses":ss.weaknesses,
            }
            for ss in scored
        ],
        "comparison_table": evaluator.comparison_table(scored),
        "recommendation":   evaluator.recommendation_text(scored),
        "best_strategy":    scored[0].schedule.name,
    }


def reset_disruptions() -> dict:
    """Clears all disruptions and resets to original plant data."""
    global _disruption_log, _disrupted_data
    _disruption_log  = []
    _disrupted_data  = None
    return {"status": "reset", "message": "All disruptions cleared. Plant data restored to baseline."}


# ── Internal helpers ──────────────────────────────────────────────────────────

def _get_or_clone_data() -> dict:
    """Returns the disrupted data copy, initialising from original if needed."""
    global _disrupted_data
    if _disrupted_data is None:
        original       = load_data()
        _disrupted_data = {k: v.copy() for k, v in original.items()}
    return _disrupted_data
