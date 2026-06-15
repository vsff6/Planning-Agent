"""
schedule_tools.py
-----------------
Tools for generating, evaluating and comparing schedules.
Agents call these to produce candidate plans and get KPI explanations.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from data_loader import load_data, PLANNING_START, PLANNING_END
from engine.scheduler   import GreedyScheduler
from engine.kpi_evaluator import KPIEvaluator
from engine.constraint_validator import ConstraintValidator

# Module-level store so agents can reference schedules by name
_schedule_store: dict = {}
_scored_store:   list = []


# ── Schedule generation ───────────────────────────────────────────────────────

def run_schedule(strategy: str = "Priority+EDD") -> dict:
    """
    Generate a single schedule using the specified strategy.

    Strategies:
        - "Priority+EDD"     : High priority first, then by earliest due date
        - "EDD only"         : Earliest due date only (ignores priority labels)
        - "Throughput first" : Largest orders first to maximise kg produced
        - "Changeover min"   : Groups orders by product family to reduce changeovers

    Returns schedule summary and KPIs. Schedule is stored internally for comparison.
    """
    global _schedule_store

    data      = load_data()
    scheduler = GreedyScheduler(data, PLANNING_START, PLANNING_END)
    orders    = data["orders"]

    strategy_map = {
        "Priority+EDD":     orders,
        "EDD only":         orders.sort_values("due_datetime"),
        "Throughput first": orders.sort_values("qty_kg", ascending=False),
        "Changeover min":   scheduler._changeover_sorted(orders),
    }

    if strategy not in strategy_map:
        return {
            "error": f"Unknown strategy '{strategy}'",
            "available": list(strategy_map.keys())
        }

    schedule = scheduler.run(strategy_map[strategy], name=strategy)
    _schedule_store[strategy] = schedule

    return {
        "strategy":          strategy,
        "scheduled_orders":  schedule.n_scheduled,
        "unscheduled_orders":schedule.n_unscheduled,
        "kpis":              schedule.kpis,
        "summary":           schedule.summary(),
        "unscheduled": [
            {"order_id": u.order_id, "priority": u.priority,
             "qty_kg": u.qty_kg, "reason": u.reason}
            for u in schedule.unscheduled
        ]
    }


def run_all_scenarios() -> dict:
    """
    Generate all 4 scheduling strategies and rank them by KPI score.
    Returns ranked list with comparison table and recommendation text.
    This is the main tool for the planner agent.
    """
    global _schedule_store, _scored_store

    data      = load_data()
    scheduler = GreedyScheduler(data, PLANNING_START, PLANNING_END)
    evaluator = KPIEvaluator()

    schedules     = scheduler.run_scenarios(data["orders"], n=4)
    scored        = evaluator.rank(schedules)

    _schedule_store = {s.schedule.name: s.schedule for s in scored}
    _scored_store   = scored

    return {
        "ranked_schedules": [
            {
                "rank":             ss.rank,
                "name":             ss.schedule.name,
                "score":            ss.score,
                "kpis":             ss.schedule.kpis,
                "strengths":        ss.strengths,
                "weaknesses":       ss.weaknesses,
            }
            for ss in scored
        ],
        "comparison_table":    evaluator.comparison_table(scored),
        "recommendation":      evaluator.recommendation_text(scored),
        "best_strategy":       scored[0].schedule.name,
        "best_score":          scored[0].score,
    }


# ── Schedule inspection ───────────────────────────────────────────────────────

def get_schedule_tasks(strategy: str, line_id: str | None = None) -> dict:
    """
    Returns the task list for a given schedule strategy.
    Optionally filter by line_id to see one line's assignments.
    """
    if strategy not in _schedule_store:
        return {"error": f"Strategy '{strategy}' not generated yet. Call run_all_scenarios first."}

    schedule = _schedule_store[strategy]
    df       = schedule.to_dataframe()

    if df.empty:
        return {"strategy": strategy, "tasks": []}

    if line_id:
        df = df[df["line_id"] == line_id]

    return {
        "strategy":  strategy,
        "line_id":   line_id or "all",
        "task_count": len(df),
        "tasks": df.to_dict(orient="records")
    }


def get_late_orders(strategy: str) -> dict:
    """
    Returns all late orders for a given schedule.
    Useful for the explainer agent to highlight delivery risk.
    """
    if strategy not in _schedule_store:
        return {"error": f"Strategy '{strategy}' not generated yet."}

    schedule   = _schedule_store[strategy]
    late_tasks = [t for t in schedule.tasks if t.is_late]

    return {
        "strategy":    strategy,
        "late_count":  len(late_tasks),
        "late_orders": [
            {
                "order_id":     t.order_id,
                "line_id":      t.line_id,
                "product_id":   t.product_id,
                "priority":     t.priority,
                "due_datetime": t.due_datetime.strftime("%Y-%m-%d %H:%M"),
                "end_time":     t.end_time.strftime("%Y-%m-%d %H:%M"),
                "lateness_min": t.lateness_min,
            }
            for t in sorted(late_tasks, key=lambda x: x.lateness_min, reverse=True)
        ]
    }


def get_line_utilization(strategy: str) -> dict:
    """
    Returns per-line utilization for a given schedule.
    Shows how balanced the load is across lines.
    """
    if strategy not in _schedule_store:
        return {"error": f"Strategy '{strategy}' not generated yet."}

    schedule   = _schedule_store[strategy]
    data       = load_data()
    horizon_h  = (PLANNING_END - PLANNING_START).total_seconds() / 3600
    line_ids   = data["lines"]["line_id"].tolist()

    util = []
    for line_id in line_ids:
        tasks      = [t for t in schedule.tasks if t.line_id == line_id]
        prod_h     = sum(t.duration_h for t in tasks)
        changeover = sum(t.changeover_min for t in tasks) / 60
        util.append({
            "line_id":          line_id,
            "tasks_assigned":   len(tasks),
            "productive_h":     round(prod_h, 2),
            "changeover_h":     round(changeover, 2),
            "idle_h":           round(horizon_h - prod_h - changeover, 2),
            "utilization_pct":  round(prod_h / horizon_h * 100, 1),
            "throughput_kg":    round(sum(t.qty_kg for t in tasks), 1),
        })

    return {
        "strategy":     strategy,
        "horizon_h":    horizon_h,
        "lines":        sorted(util, key=lambda x: x["utilization_pct"], reverse=True),
        "avg_util_pct": round(sum(u["utilization_pct"] for u in util) / len(util), 1)
    }


# ── Validation ────────────────────────────────────────────────────────────────

def validate_order_on_line(order_id: str, line_id: str, start_time: str) -> dict:
    """
    Validates whether a specific order can run on a specific line at a given time.
    Returns detailed pass/fail with violation explanations.

    start_time format: YYYY-MM-DD HH:MM
    """
    from datetime import datetime

    data   = load_data()
    orders = data["orders"]
    row    = orders[orders["order_id"] == order_id]

    if row.empty:
        return {"error": f"Order {order_id} not found"}

    try:
        dt = datetime.strptime(start_time, "%Y-%m-%d %H:%M")
    except ValueError:
        return {"error": f"Invalid start_time format. Use YYYY-MM-DD HH:MM"}

    validator = ConstraintValidator(data)
    result    = validator.validate(row.iloc[0], line_id, dt)

    return {
        "order_id":   order_id,
        "line_id":    line_id,
        "start_time": start_time,
        "valid":      result.valid,
        "violations": result.violations,
        "warnings":   result.warnings,
    }


def get_feasible_lines_for_order(order_id: str, start_time: str) -> dict:
    """
    Returns all lines where an order can be validly assigned at a given time.
    Agents use this when searching for reassignment options after a disruption.
    """
    from datetime import datetime

    data   = load_data()
    orders = data["orders"]
    row    = orders[orders["order_id"] == order_id]

    if row.empty:
        return {"error": f"Order {order_id} not found"}

    try:
        dt = datetime.strptime(start_time, "%Y-%m-%d %H:%M")
    except ValueError:
        return {"error": f"Invalid start_time format. Use YYYY-MM-DD HH:MM"}

    validator     = ConstraintValidator(data)
    prev_products = {lid: None for lid in data["lines"]["line_id"].tolist()}
    feasible      = validator.feasible_lines(row.iloc[0], dt, prev_products)

    return {
        "order_id":      order_id,
        "start_time":    start_time,
        "feasible_lines": feasible,
        "count":         len(feasible),
        "message": (
            f"{len(feasible)} line(s) can accept this order at {start_time}"
            if feasible else
            "No feasible line found — check inventory and family constraints"
        )
    }


# ── What-if scenario tool ─────────────────────────────────────────────────────

def run_what_if_scenario(constraint: str, value: str = "") -> dict:
    """
    Runs a targeted scenario with a specific optimisation constraint.
    The negotiation agent calls this when the planner accepts a tradeoff proposal.

    constraint options:
        "minimize_changeover"  — group orders by family to cut setup time
        "minimize_lateness"    — protect due dates above all else (EDD)
        "maximize_throughput"  — fill lines with largest orders first
        "protect_customer"     — value: customer name, prioritise their orders
        "protect_orders"       — value: comma-separated order IDs to force-schedule first
        "free_line"            — value: line_id, exclude that line (simulate it being down)
    """
    from data_loader import load_data, PLANNING_START, PLANNING_END
    import pandas as pd

    data   = load_data()
    orders = data["orders"].copy()

    # Apply constraint to produce a custom-sorted order list
    if constraint == "minimize_changeover":
        sched = GreedyScheduler(data, PLANNING_START, PLANNING_END)
        sorted_orders = sched._changeover_sorted(orders)
        name = "What-if: Min changeover"

    elif constraint == "minimize_lateness":
        sorted_orders = orders.sort_values("due_datetime")
        name = "What-if: Min lateness"

    elif constraint == "maximize_throughput":
        sorted_orders = orders.sort_values("qty_kg", ascending=False)
        name = "What-if: Max throughput"

    elif constraint == "protect_customer" and value:
        is_customer   = orders["customer"] == value
        sorted_orders = pd.concat([
            orders[is_customer].sort_values("due_datetime"),
            orders[~is_customer].sort_values("due_datetime"),
        ])
        name = f"What-if: Protect {value}"

    elif constraint == "protect_orders" and value:
        protected_ids = [v.strip() for v in value.split(",")]
        is_protected  = orders["order_id"].isin(protected_ids)
        sorted_orders = pd.concat([
            orders[is_protected],
            orders[~is_protected].sort_values("due_datetime"),
        ])
        name = f"What-if: Protect {', '.join(protected_ids[:2])}"

    elif constraint == "free_line" and value:
        # Remove the line from available lines temporarily
        data_copy = {k: v.copy() for k, v in data.items()}
        data_copy["lines"] = data_copy["lines"][data_copy["lines"]["line_id"] != value]
        sched    = GreedyScheduler(data_copy, PLANNING_START, PLANNING_END)
        schedule = sched.run(orders.sort_values("due_datetime"), name=f"What-if: {value} offline")
        evaluator = KPIEvaluator()
        scored    = evaluator.evaluate(schedule)
        _schedule_store[schedule.name] = schedule
        return {
            "name":             schedule.name,
            "kpis":             schedule.kpis,
            "score":            scored.score,
            "scheduled_orders": schedule.n_scheduled,
            "unscheduled":      schedule.n_unscheduled,
            "summary":          schedule.summary(),
        }
    else:
        return {"error": f"Unknown constraint '{constraint}' or missing value"}

    scheduler = GreedyScheduler(data, PLANNING_START, PLANNING_END)
    schedule  = scheduler.run(sorted_orders, name=name)
    evaluator = KPIEvaluator()
    scored    = evaluator.evaluate(schedule)
    _schedule_store[name] = schedule

    return {
        "name":             name,
        "kpis":             schedule.kpis,
        "score":            scored.score,
        "scheduled_orders": schedule.n_scheduled,
        "unscheduled":      schedule.n_unscheduled,
        "summary":          schedule.summary(),
    }