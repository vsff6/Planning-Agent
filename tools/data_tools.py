"""
data_tools.py
-------------
Tools for querying plant state: orders, lines, inventory.
Each function is a self-contained agent tool — takes plain Python types,
returns a dict the agent can read and reason about.
"""

import json
from datetime import datetime
from data_loader import load_data, PLANNING_START, PLANNING_END


# ── Orders ────────────────────────────────────────────────────────────────────

def get_all_orders() -> dict:
    """
    Returns all production orders for the planning horizon.
    Includes priority, quantity, due date, and product info.
    """
    data   = load_data()
    orders = data["orders"].merge(
        data["products"][["product_id", "description", "family"]],
        on="product_id", how="left"
    )
    return {
        "total": len(orders),
        "by_priority": orders.groupby("priority").size().to_dict(),
        "orders": orders[[
            "order_id", "product_id", "description", "product_family",
            "qty_kg", "due_datetime", "priority", "customer", "status"
        ]].to_dict(orient="records")
    }


def get_order(order_id: str) -> dict:
    """
    Returns full details for a single order, including product rate and
    estimated production time on average line.
    """
    data   = load_data()
    orders = data["orders"]
    row    = orders[orders["order_id"] == order_id]
    if row.empty:
        return {"error": f"Order {order_id} not found"}

    order   = row.iloc[0].to_dict()
    product = data["products"][
        data["products"]["product_id"] == order["product_id"]
    ].iloc[0].to_dict()

    avg_rate  = product["rate_kg_h"]
    est_hours = round(order["qty_kg"] / avg_rate, 2)

    return {**order, **{
        "product_description": product["description"],
        "product_family":      product["family"],
        "rate_kg_h":           avg_rate,
        "estimated_hours":     est_hours,
    }}


def get_high_priority_orders() -> dict:
    """
    Returns only High priority orders, sorted by due date.
    Useful for triage during disruptions.
    """
    data   = load_data()
    hp     = data["orders"][data["orders"]["priority"] == "High"].copy()
    hp     = hp.sort_values("due_datetime")
    return {
        "count": len(hp),
        "orders": hp[[
            "order_id", "product_id", "product_family",
            "qty_kg", "due_datetime", "customer"
        ]].to_dict(orient="records")
    }


# ── Lines ─────────────────────────────────────────────────────────────────────

def get_all_lines() -> dict:
    """
    Returns all production lines with capacity, efficiency,
    and allowed product families.
    """
    data = load_data()
    return {
        "total": len(data["lines"]),
        "lines": data["lines"].to_dict(orient="records")
    }


def get_line_status(line_id: str) -> dict:
    """
    Returns current status for a line: capacity, efficiency,
    planned maintenance windows, and allowed product families.
    """
    data  = load_data()
    lines = data["lines"].set_index("line_id")
    if line_id not in lines.index:
        return {"error": f"Line {line_id} not found"}

    line  = lines.loc[line_id].to_dict()
    maint = data["maintenance"][data["maintenance"]["line_id"] == line_id]

    return {
        "line_id":          line_id,
        "capacity_kg_h":    line["capacity_kg_h"],
        "efficiency_pct":   line["efficiency_pct"],
        "allowed_families": line["allowed_families"].split("|"),
        "maintenance_windows": maint[[
            "start_time", "end_time", "type"
        ]].to_dict(orient="records"),
        "effective_rate_kg_h": round(
            line["capacity_kg_h"] * line["efficiency_pct"], 1
        )
    }


def get_available_lines_for_family(product_family: str) -> dict:
    """
    Returns lines that can produce a given product family.
    Used by the planner agent when reassigning orders.
    """
    data  = load_data()
    lines = data["lines"]
    capable = lines[
        lines["allowed_families"].str.contains(product_family, na=False)
    ]
    return {
        "product_family": product_family,
        "capable_lines":  capable[["line_id", "capacity_kg_h", "efficiency_pct"]].to_dict(orient="records"),
        "count": len(capable)
    }


# ── Inventory ─────────────────────────────────────────────────────────────────

def get_inventory_status() -> dict:
    """
    Returns inventory levels for all materials.
    Flags items below reorder point or insufficient for pending orders.
    """
    data    = load_data()
    inv     = data["inventory"].copy()
    orders  = data["orders"]

    # Compute total demand per product
    demand = orders.groupby("product_id")["qty_kg"].sum().rename("total_demand_kg")
    inv    = inv.merge(demand, on="product_id", how="left")
    inv["total_demand_kg"] = inv["total_demand_kg"].fillna(0)
    inv["shortfall_kg"]    = (inv["total_demand_kg"] - inv["stock_kg"]).clip(lower=0)
    inv["below_reorder"]   = inv["stock_kg"] < inv["reorder_point_kg"]
    inv["coverage_pct"]    = (
        (inv["stock_kg"] / inv["total_demand_kg"].replace(0, 1)) * 100
    ).round(1)

    alerts = inv[inv["below_reorder"] | (inv["shortfall_kg"] > 0)]

    return {
        "total_products":    len(inv),
        "below_reorder":     int(inv["below_reorder"].sum()),
        "with_shortfall":    int((inv["shortfall_kg"] > 0).sum()),
        "alerts": alerts[[
            "product_id", "stock_kg", "reorder_point_kg",
            "total_demand_kg", "shortfall_kg", "lead_time_h"
        ]].to_dict(orient="records"),
        "all_items": inv[[
            "product_id", "stock_kg", "reorder_point_kg",
            "total_demand_kg", "shortfall_kg", "coverage_pct", "lead_time_h"
        ]].to_dict(orient="records")
    }


def get_inventory_for_order(order_id: str) -> dict:
    """
    Returns inventory sufficiency check for a specific order.
    Tells the agent whether the order can start immediately or is blocked.
    """
    data   = load_data()
    orders = data["orders"]
    row    = orders[orders["order_id"] == order_id]
    if row.empty:
        return {"error": f"Order {order_id} not found"}

    order      = row.iloc[0]
    product_id = order["product_id"]
    qty_needed = order["qty_kg"]

    inv_row = data["inventory"][data["inventory"]["product_id"] == product_id]
    if inv_row.empty:
        return {"order_id": order_id, "status": "NO_INVENTORY_RECORD", "can_start": False}

    inv         = inv_row.iloc[0]
    can_start   = inv["stock_kg"] >= qty_needed
    shortfall   = max(0, qty_needed - inv["stock_kg"])

    return {
        "order_id":        order_id,
        "product_id":      product_id,
        "qty_needed_kg":   qty_needed,
        "stock_kg":        inv["stock_kg"],
        "can_start":       can_start,
        "shortfall_kg":    shortfall,
        "lead_time_h":     inv["lead_time_h"],
        "status":          "OK" if can_start else "INSUFFICIENT_STOCK",
        "message": (
            f"Stock sufficient ({inv['stock_kg']:.0f} kg available)"
            if can_start else
            f"Shortfall of {shortfall:.0f} kg — replenishment lead time: {inv['lead_time_h']}h"
        )
    }


# ── Shifts ───────────────────────────────────────────────────────────────────

def get_shift_coverage(target_datetime: str) -> dict:
    """
    Returns which shift covers a given datetime (format: YYYY-MM-DD HH:MM).
    Useful for checking labor availability when replanning.
    """
    data  = load_data()
    try:
        dt   = datetime.strptime(target_datetime, "%Y-%m-%d %H:%M")
        hour = dt.hour
    except ValueError:
        return {"error": f"Invalid datetime format: {target_datetime}. Use YYYY-MM-DD HH:MM"}

    shift_map = {
        "S1": ("Morning",   6,  14, 4),
        "S2": ("Afternoon", 14, 22, 4),
        "S3": ("Night",     22, 30, 3),
    }
    for sid, (name, start, end, workers) in shift_map.items():
        h = hour + (24 if hour < 6 else 0)
        if start <= h < end:
            return {
                "datetime":         target_datetime,
                "shift_id":         sid,
                "shift_name":       name,
                "shift_start":      f"{start:02d}:00",
                "shift_end":        f"{end % 24:02d}:00",
                "workers_per_line": workers,
            }
    return {"error": f"No shift found for {target_datetime}"}


# ── Planning window ───────────────────────────────────────────────────────────

def get_planning_context() -> dict:
    """
    Returns a summary of the current planning session:
    window, order count, line count, and open constraints.
    This is typically the first tool the orchestrator calls.
    """
    data  = load_data()
    inv   = get_inventory_status()
    lines = data["lines"]
    orders = data["orders"]

    return {
        "planning_start":     PLANNING_START.strftime("%Y-%m-%d %H:%M"),
        "planning_end":       PLANNING_END.strftime("%Y-%m-%d %H:%M"),
        "horizon_hours":      24,
        "total_orders":       len(orders),
        "orders_by_priority": orders.groupby("priority").size().to_dict(),
        "total_lines":        len(lines),
        "maintenance_windows": len(data["maintenance"]),
        "inventory_alerts":   inv["below_reorder"] + inv["with_shortfall"],
        "total_demand_kg":    round(orders["qty_kg"].sum(), 1),
    }


# ── Order prioritisation context ──────────────────────────────────────────────

def get_order_prioritisation_context() -> dict:
    """
    Returns enriched order data for agent-based prioritisation reasoning.

    For each order computes:
      - urgency_ratio    : production_time_h / hours_to_due  (>0.8 = critical)
      - capable_lines    : how many lines can run this product family
      - inventory_coverage_pct : stock_kg / qty_kg * 100
      - hours_to_due     : time from planning start to due datetime
      - estimated_prod_h : qty_kg / (avg_rate * avg_efficiency)
      - blocking_risk    : True if inventory < reorder after this order
    """
    from data_loader import load_data, PLANNING_START
    from datetime import datetime

    data     = load_data()
    orders   = data["orders"]
    products = data["products"].set_index("product_id")
    lines    = data["lines"]
    inv      = data["inventory"].set_index("product_id")

    enriched = []
    for _, o in orders.iterrows():
        pid     = o["product_id"]
        family  = o["product_family"]
        qty     = o["qty_kg"]

        # Production time estimate
        prod_rate = products.loc[pid, "rate_kg_h"] if pid in products.index else 800
        avg_eff   = lines["efficiency_pct"].mean()
        est_h     = round(qty / (prod_rate * avg_eff), 2)

        # Hours to due
        due      = datetime.strptime(o["due_datetime"], "%Y-%m-%d %H:%M")
        hours_to_due = max(0.1, (due - PLANNING_START).total_seconds() / 3600)

        # Urgency: ratio of production time to available window
        urgency  = round(est_h / hours_to_due, 3)

        # Capable lines
        capable  = lines[lines["allowed_families"].str.contains(family, na=False)]
        n_capable = len(capable)

        # Inventory coverage
        stock    = inv.loc[pid, "stock_kg"] if pid in inv.index else 0
        reorder  = inv.loc[pid, "reorder_point_kg"] if pid in inv.index else 0
        cov_pct  = round((stock / qty * 100) if qty > 0 else 0, 1)
        blocking = (stock - qty) < reorder if pid in inv.index else False

        enriched.append({
            "order_id":             o["order_id"],
            "product_id":           pid,
            "product_family":       family,
            "qty_kg":               qty,
            "priority_field":       o["priority"],
            "customer":             o["customer"],
            "due_datetime":         o["due_datetime"],
            "hours_to_due":         round(hours_to_due, 1),
            "estimated_prod_h":     est_h,
            "urgency_ratio":        urgency,           # >0.8 critical, >0.5 high
            "capable_lines":        n_capable,          # fewer = more constrained
            "inventory_coverage_pct": cov_pct,          # <100 means stock insufficient
            "stock_kg":             round(stock, 1),
            "blocking_risk":        bool(blocking),     # will breach reorder point
        })

    # Sort by urgency descending as a starting signal
    enriched.sort(key=lambda x: x["urgency_ratio"], reverse=True)

    return {
        "total_orders":    len(enriched),
        "planning_start":  PLANNING_START.strftime("%Y-%m-%d %H:%M"),
        "orders":          enriched,
        "summary": {
            "critical": sum(1 for o in enriched if o["urgency_ratio"] > 0.8),
            "high":     sum(1 for o in enriched if 0.4 < o["urgency_ratio"] <= 0.8),
            "low_stock":sum(1 for o in enriched if o["inventory_coverage_pct"] < 100),
            "single_line_constrained": sum(1 for o in enriched if o["capable_lines"] == 1),
        }
    }