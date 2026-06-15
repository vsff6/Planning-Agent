from pathlib import Path
import sys as _sys, os as _os
_sys.path.insert(0, str(Path(__file__).parent.parent / "agent"))
_sys.path.insert(0, str(Path(__file__).parent.parent / "tools"))
_sys.path.insert(0, str(Path(__file__).parent.parent / "engine"))
"""
main.py — Planning Workbench Backend
FastAPI + WebSocket. Serves the frontend and exposes all planning tools.
"""

import sys, os, json, asyncio

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Optional

import data_tools       as dt
import schedule_tools   as st
import disruption_tools as dis

app = FastAPI(title="Plant Planning Workbench")

app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])

# ── REST endpoints ────────────────────────────────────────────────────────────

@app.get("/api/context")
def get_context():
    return dt.get_planning_context()

@app.get("/api/orders")
def get_orders():
    return dt.get_all_orders()

@app.get("/api/lines")
def get_lines():
    return dt.get_all_lines()

@app.get("/api/inventory")
def get_inventory():
    return dt.get_inventory_status()

@app.get("/api/maintenance")
def get_maintenance():
    from data_loader import load_data
    data = load_data()
    return data["maintenance"].to_dict(orient="records")

@app.post("/api/schedule/run")
def run_schedule():
    return st.run_all_scenarios()

@app.get("/api/schedule/{strategy}/tasks")
def get_tasks(strategy: str):
    decoded = strategy.replace("_", " ").replace("-", "+")
    return st.get_schedule_tasks(decoded)

@app.get("/api/schedule/{strategy}/utilization")
def get_utilization(strategy: str):
    decoded = strategy.replace("_", " ").replace("-", "+")
    return st.get_line_utilization(decoded)

@app.get("/api/schedule/{strategy}/late")
def get_late(strategy: str):
    decoded = strategy.replace("_", " ").replace("-", "+")
    return st.get_late_orders(decoded)

class MachineDownPayload(BaseModel):
    line_id: str
    start_time: str
    duration_h: int
    reason: Optional[str] = "Unplanned breakdown"

@app.post("/api/disruption/machine_down")
def machine_down(payload: MachineDownPayload):
    return dis.apply_machine_down(
        payload.line_id, payload.start_time,
        payload.duration_h, payload.reason
    )

class RushOrderPayload(BaseModel):
    product_id: str
    qty_kg: float
    due_hours: int
    customer: Optional[str] = "RUSH_CUSTOMER"

@app.post("/api/disruption/rush_order")
def rush_order(payload: RushOrderPayload):
    return dis.apply_rush_order(
        payload.product_id, payload.qty_kg,
        payload.due_hours, payload.customer
    )

@app.post("/api/disruption/reset")
def reset():
    st._schedule_store.clear()
    st._scored_store.clear()
    return dis.reset_disruptions()

@app.get("/api/disruptions")
def get_disruptions():
    return dis.get_current_disruptions()


class ManualOverridePayload(BaseModel):
    strategy:       str
    order_id:       str
    new_line_id:    str
    new_start_time: str

@app.post("/api/schedule/manual_override")
def manual_override(payload: ManualOverridePayload):
    from data_loader import load_data
    from constraint_validator import ConstraintValidator
    from datetime import datetime, timedelta
    import schedule_tools as st

    data     = load_data()
    orders   = data["orders"]
    products = data["products"].set_index("product_id")
    lines_df = data["lines"].set_index("line_id")

    row = orders[orders["order_id"] == payload.order_id]
    if row.empty:
        return {"valid": False, "reason": f"Order {payload.order_id} not found"}
    order = row.iloc[0]

    try:
        start = datetime.strptime(payload.new_start_time, "%Y-%m-%d %H:%M")
    except ValueError:
        return {"valid": False, "reason": "Invalid start_time format"}

    # ── Hard constraint check (family, maintenance, inventory, shifts) ────────
    validator = ConstraintValidator(data)
    result    = validator.validate(order, payload.new_line_id, start)
    if not result.valid:
        return {"valid": False, "reason": "; ".join(result.violations)}

    # ── Changeover check against existing tasks on the target line ────────────
    strategy_key = payload.strategy
    existing_tasks = []
    if strategy_key in st._schedule_store:
        schedule = st._schedule_store[strategy_key]
        existing_tasks = [
            t for t in schedule.tasks
            if t.line_id == payload.new_line_id
            and t.order_id != payload.order_id   # exclude the task being moved
        ]

    product  = products.loc[order["product_id"]]
    line     = lines_df.loc[payload.new_line_id]
    prod_h   = order["qty_kg"] / (product["rate_kg_h"] * line["efficiency_pct"])
    end_time = start + timedelta(hours=prod_h)

    for t in existing_tasks:
        t_start = t.start_time
        t_end   = t.end_time

        # Task immediately BEFORE the drop position: its end + changeover must <= our start
        if t_end <= start:
            co_min = validator.get_changeover_time(t.product_id, order["product_id"])
            earliest_start = t_end + timedelta(minutes=co_min)
            if co_min > 0 and start < earliest_start:
                gap_min = int((start - t_end).total_seconds() / 60)
                return {
                    "valid": False,
                    "reason": (
                        f"Setup time conflict: {co_min} min changeover required after "
                        f"{t.product_id} on {payload.new_line_id} "
                        f"(ends {t_end.strftime('%H:%M')}). "
                        f"Earliest start: {earliest_start.strftime('%H:%M')} "
                        f"— you left only {gap_min} min."
                    )
                }

        # Task immediately AFTER the drop position: our end + changeover must <= its start
        if t_start >= end_time:
            co_min = validator.get_changeover_time(order["product_id"], t.product_id)
            latest_end = t_start - timedelta(minutes=co_min)
            if co_min > 0 and end_time > latest_end:
                overlap_min = int((end_time - latest_end).total_seconds() / 60)
                return {
                    "valid": False,
                    "reason": (
                        f"Setup time conflict: {co_min} min changeover required before "
                        f"{t.product_id} on {payload.new_line_id} "
                        f"(starts {t_start.strftime('%H:%M')}). "
                        f"Need to finish {overlap_min} min earlier or move the next task."
                    )
                }

        # Overlap with existing task
        if t_start < end_time and t_end > start:
            return {
                "valid": False,
                "reason": (
                    f"Time overlap with existing task {t.order_id} "
                    f"({t_start.strftime('%H:%M')}–{t_end.strftime('%H:%M')}) on {payload.new_line_id}."
                )
            }

    due      = datetime.strptime(order["due_datetime"], "%Y-%m-%d %H:%M")
    is_late  = end_time > due
    late_min = max(0, int((end_time - due).total_seconds() / 60)) if is_late else 0

    # ── Sync _schedule_store so future validations see the updated positions ──
    if strategy_key in st._schedule_store:
        for t in st._schedule_store[strategy_key].tasks:
            if t.order_id == payload.order_id:
                t.line_id    = payload.new_line_id
                t.start_time = start
                t.end_time   = end_time
                t.is_late    = is_late
                t.lateness_min = late_min
                break

    return {
        "valid": True, "warnings": result.warnings,
        "order_id": payload.order_id, "new_line_id": payload.new_line_id,
        "new_start_time": payload.new_start_time,
        "new_end_time": end_time.strftime("%Y-%m-%d %H:%M"),
        "duration_h": round(prod_h, 2), "is_late": is_late,
        "lateness_min": late_min, "product_family": order["product_family"],
        "qty_kg": order["qty_kg"], "priority": order["priority"],
    }


class ExportPayload(BaseModel):
    strategy:  str
    tasks:     list[dict]
    approved:  bool = True

@app.post("/api/schedule/export")
def export_schedule(payload: ExportPayload):
    """
    Saves the final approved schedule (including manual Gantt overrides)
    to a CSV file in the exports/ directory and returns the filename.
    """
    import csv
    from datetime import datetime

    exports_dir = Path(os.environ.get("EXPORTS_DIR", "exports"))
    exports_dir.mkdir(exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_name = payload.strategy.replace(" ", "_").replace("+", "plus")
    filename  = f"schedule_{safe_name}_{timestamp}.csv"
    filepath  = exports_dir / filename

    if not payload.tasks:
        return {"error": "No tasks to export"}

    fieldnames = [
        "order_id", "line_id", "product_id", "product_family",
        "start_time", "end_time", "duration_h", "qty_kg",
        "priority", "due_datetime", "changeover_min", "is_late", "lateness_min"
    ]

    with open(filepath, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(payload.tasks)

    # Also write a summary txt alongside
    late   = sum(1 for t in payload.tasks if t.get("is_late"))
    total  = len(payload.tasks)
    thru   = sum(t.get("qty_kg", 0) for t in payload.tasks)
    co     = sum(t.get("changeover_min", 0) for t in payload.tasks)

    summary_path = exports_dir / filename.replace(".csv", "_summary.txt")
    summary_path.write_text(
        f"APPROVED SCHEDULE — {payload.strategy}\n"
        f"Exported : {datetime.now().strftime('%Y-%m-%d %H:%M')}\n"
        f"Orders   : {total}\n"
        f"Late     : {late} ({round(late/total*100,1) if total else 0}%)\n"
        f"Throughput: {thru:,.0f} kg\n"
        f"Changeover: {co} min\n"
    )

    return {
        "filename":   filename,
        "filepath":   str(filepath),
        "rows":       total,
        "late":       late,
        "throughput": round(thru, 1),
    }

@app.get("/api/exports")
def list_exports():
    """Lists all exported schedule files."""
    exports_dir = Path(os.environ.get("EXPORTS_DIR", "exports"))
    if not exports_dir.exists():
        return {"files": []}
    files = sorted(exports_dir.glob("*.csv"), key=lambda f: f.stat().st_mtime, reverse=True)
    return {"files": [f.name for f in files[:20]]}

@app.get("/api/exports/{filename}")
def download_export(filename: str):
    """Download a specific exported schedule file."""
    from fastapi.responses import FileResponse as FR
    exports_dir = Path(os.environ.get("EXPORTS_DIR", "exports"))
    filepath    = exports_dir / filename
    if not filepath.exists():
        return {"error": "File not found"}
    return FR(str(filepath), media_type="text/csv",
              headers={"Content-Disposition": f"attachment; filename={filename}"})


# ── WebSocket agent chat ───────────────────────────────────────────────────────

class ConnectionManager:
    def __init__(self):
        self.active: list[WebSocket] = []

    async def connect(self, ws: WebSocket):
        await ws.accept()
        self.active.append(ws)

    def disconnect(self, ws: WebSocket):
        self.active.remove(ws)

    async def send(self, ws: WebSocket, data: dict):
        await ws.send_text(json.dumps(data))

manager = ConnectionManager()

# ── LangGraph session state per WebSocket connection ─────────────────────────
_graph_sessions: dict = {}

def _make_fresh_state(user_msg: str, prev: dict | None = None) -> dict:
    """Build a clean LangGraph state, carrying over session context if continuing."""
    from langchain_core.messages import HumanMessage as HM
    is_negotiating = (
        prev is not None
        and prev.get("phase") == "negotiation"
        and prev.get("human_decision") == "negotiating"
        and prev.get("negotiation_round", 0) > 0
    )
    return {
        "messages":                   [HM(content=user_msg)],
        "human_input":                user_msg,
        "planning_context":           {},
        "disruptions":                prev.get("disruptions", []) if prev else [],
        "schedules":                  prev.get("schedules", {}) if prev else {},
        "recommendation":             prev.get("recommendation", "") if prev else "",
        "best_strategy":              prev.get("best_strategy", "") if prev else "",
        "kpi_summary":                prev.get("kpi_summary", {}) if prev else {},
        "human_decision":             prev.get("human_decision", "") if is_negotiating else "",
        "pending_question":           "",
        "negotiation_round":          prev.get("negotiation_round", 0) if prev else 0,
        "negotiation_history":        prev.get("negotiation_history", []) if prev else [],
        "tradeoff_proposals":         prev.get("tradeoff_proposals", []) if prev else [],
        "ranked_order_ids":           prev.get("ranked_order_ids", []) if is_negotiating and prev else [],
        "prioritisation_reasoning":   prev.get("prioritisation_reasoning", []) if is_negotiating and prev else [],
        "learned_weights":            prev.get("learned_weights", {}) if prev else {},
        "learning_summary":           prev.get("learning_summary", "") if prev else "",
        "phase":                      prev.get("phase", "intake") if prev else "intake",
        "replan_reason":              "",
        "iterations":                 0,
    }


async def run_agent_turn(ws: WebSocket, user_msg: str):
    """
    Runs the full LangGraph planning graph and streams events to the WebSocket.
    Each LangGraph AIMessage is parsed for node tags and forwarded as typed events.
    """
    import asyncio
    from concurrent.futures import ThreadPoolExecutor

    # Import the compiled graph (done at module level to avoid re-compiling)
    try:
        from graph import planning_graph
    except Exception as e:
        await manager.send(ws, {"type": "error", "text": f"Graph import error: {e}"})
        return

    prev  = _graph_sessions.get(id(ws))
    state = _make_fresh_state(user_msg, prev)

    # Signal thinking immediately so UI feels responsive
    await manager.send(ws, {"type": "thinking", "node": "orchestrator",
                            "text": "Analysing request..."})

    # Run the synchronous LangGraph graph in a thread (FastAPI is async)
    loop = asyncio.get_event_loop()
    try:
        with ThreadPoolExecutor(max_workers=1) as pool:
            result = await loop.run_in_executor(pool, planning_graph.invoke, state)
    except Exception as e:
        await manager.send(ws, {"type": "error", "text": f"Agent error: {str(e)}"})
        return

    # Persist session for next turn
    _graph_sessions[id(ws)] = result

    # ── Parse and stream AIMessages ───────────────────────────────────────────
    from langchain_core.messages import AIMessage as AM

    for msg in result.get("messages", []):
        if not isinstance(msg, AM):
            continue
        text = msg.content.strip()
        if not text:
            continue

        # Detect node tag — e.g. "[Watchdog] ..."
        node = "evaluator"
        for tag in ("Watchdog", "Orchestrator", "Prioritisation", "Planner", "Evaluator", "Negotiation"):
            if text.startswith(f"[{tag}]"):
                node = tag.lower()
                text = text[len(f"[{tag}]"):].strip()
                break

        await manager.send(ws, {"type": "node_complete", "node": node, "text": text})
        await asyncio.sleep(0.05)

    # ── Send structured events from final state ───────────────────────────────
    schedules = result.get("schedules", {})
    if schedules.get("ranked_schedules"):
        await manager.send(ws, {
            "type":      "schedules_ready",
            "schedules": schedules["ranked_schedules"],
            "best":      schedules.get("best_strategy", ""),
            "table":     schedules.get("comparison_table", ""),
        })

    if result.get("kpi_summary"):
        await manager.send(ws, {
            "type":     "recommendation",
            "text":     result.get("recommendation", ""),
            "kpis":     result.get("kpi_summary", {}),
            "strategy": result.get("best_strategy", ""),
        })

    if result.get("disruptions"):
        await manager.send(ws, {
            "type":        "disruption_update",
            "disruptions": result["disruptions"],
        })

    if result.get("human_decision") == "approved":
        await manager.send(ws, {
            "type":     "approved",
            "strategy": result.get("best_strategy", ""),
            "text":     f"✓ Plan **{result.get('best_strategy','')}** approved and sent to production.",
        })

@app.websocket("/ws/chat")
async def chat_endpoint(ws: WebSocket):
    await manager.connect(ws)
    await manager.send(ws, {
        "type": "connected",
        "text": "Planning assistant online. Ready to schedule."
    })
    try:
        while True:
            data = await ws.receive_text()
            msg  = json.loads(data)
            if msg.get("type") == "user_message":
                await run_agent_turn(ws, msg["text"])
    except WebSocketDisconnect:
        manager.disconnect(ws)
        _graph_sessions.pop(id(ws), None)

# ── Serve frontend ────────────────────────────────────────────────────────────

app.mount("/static", StaticFiles(directory=str(Path(__file__).parent / "static")), name="static")

@app.get("/")
def root():
    return FileResponse(str(Path(__file__).parent / "static" / "index.html"))

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="warning")