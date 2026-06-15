"""
memory_tools.py
---------------
Persistent disruption log and pattern analyser.

Writes to disruption_log.json on every session that had disruptions.
Reads history across sessions to detect recurring patterns.

Patterns detected:
  - recurring_line_failures : same line fails repeatedly
  - inventory_droughts      : same product consistently low
  - time_of_day_clusters    : disruptions cluster in a specific shift
  - high_frequency_lines    : lines with above-average disruption rate
  - session_trend           : disruption count increasing / stable / decreasing
"""

import json
import os
from datetime import datetime
from pathlib import Path
from collections import Counter, defaultdict

LOG_PATH = Path(os.environ.get("PLANT_DATA_DIR", "plant_data")).parent / "disruption_log.json"


# ── Read / Write ──────────────────────────────────────────────────────────────

def load_disruption_log() -> list[dict]:
    """Load all past session disruption records."""
    if not LOG_PATH.exists():
        return []
    try:
        return json.loads(LOG_PATH.read_text())
    except Exception:
        return []


def save_session_disruptions(disruptions: list[dict], session_id: str = None) -> dict:
    """
    Append this session's disruptions to the log file.
    Called when a session ends with at least one disruption.
    """
    if not disruptions:
        return {"saved": 0}

    log = load_disruption_log()
    record = {
        "session_id":   session_id or datetime.now().strftime("%Y%m%d_%H%M%S"),
        "timestamp":    datetime.now().isoformat(),
        "disruptions":  disruptions,
        "count":        len(disruptions),
    }
    log.append(record)

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    LOG_PATH.write_text(json.dumps(log, indent=2, default=str))

    return {"saved": len(disruptions), "total_sessions": len(log)}


# ── Pattern analysis ──────────────────────────────────────────────────────────

def analyse_disruption_patterns() -> dict:
    """
    Reads the full disruption log and returns pattern analysis.
    Called by the watchdog node at the start of each session.
    """
    log = load_disruption_log()
    if not log:
        return {"has_history": False, "sessions_analysed": 0, "patterns": []}

    # Flatten all disruption events across sessions
    all_events = []
    for session in log:
        for d in session.get("disruptions", []):
            all_events.append({**d, "session_id": session["session_id"],
                               "session_ts": session["timestamp"]})

    if not all_events:
        return {"has_history": True, "sessions_analysed": len(log), "patterns": []}

    patterns = []

    # ── Pattern 1: Recurring line failures ───────────────────────────────────
    machine_downs = [e for e in all_events if e.get("type") == "machine_down"]
    if machine_downs:
        line_counts = Counter(e.get("line_id") for e in machine_downs)
        for line_id, count in line_counts.most_common():
            if count >= 2:
                pct = round(count / len(log) * 100)
                patterns.append({
                    "type":     "recurring_line_failure",
                    "severity": "HIGH" if count >= 3 else "MEDIUM",
                    "line_id":  line_id,
                    "count":    count,
                    "sessions": len(log),
                    "message":  f"{line_id} failed in {count} of {len(log)} sessions ({pct}%). "
                                f"Consider scheduling preventive maintenance before next shift.",
                    "action":   f"Pre-block {line_id} for inspection at shift start",
                })

    # ── Pattern 2: Inventory droughts ────────────────────────────────────────
    inv_cuts = [e for e in all_events if e.get("type") == "inventory_cut"]
    rush_orders = [e for e in all_events if e.get("type") == "order_rush"]

    product_stress = Counter()
    for e in inv_cuts:
        product_stress[e.get("product_id")] += 2   # inventory cut = strong signal
    for e in all_events:
        if e.get("type") == "machine_down":
            pass  # machine downs don't directly signal inventory
    # Also count products that appeared in unscheduled orders (proxy: rush orders)
    for e in rush_orders:
        product_stress[e.get("product_id")] += 1

    for product_id, score in product_stress.most_common(3):
        if score >= 2:
            patterns.append({
                "type":       "inventory_drought",
                "severity":   "HIGH" if score >= 4 else "MEDIUM",
                "product_id": product_id,
                "stress_score": score,
                "message":    f"{product_id} has been under stock pressure across sessions "
                              f"(stress score {score}). Review reorder point and lead time.",
                "action":     f"Raise reorder point for {product_id} or pre-order before session",
            })

    # ── Pattern 3: Time-of-day clusters ──────────────────────────────────────
    shift_counts = Counter()
    for e in machine_downs:
        st = e.get("start_time", "")
        if st:
            try:
                hour = int(st.split(" ")[1].split(":")[0])
                if 6 <= hour < 14:
                    shift_counts["Morning (06-14h)"] += 1
                elif 14 <= hour < 22:
                    shift_counts["Afternoon (14-22h)"] += 1
                else:
                    shift_counts["Night (22-06h)"] += 1
            except Exception:
                pass

    if shift_counts:
        dominant_shift, dominant_count = shift_counts.most_common(1)[0]
        total_downs = sum(shift_counts.values())
        if dominant_count / max(total_downs, 1) >= 0.6 and total_downs >= 2:
            patterns.append({
                "type":     "time_of_day_cluster",
                "severity": "MEDIUM",
                "shift":    dominant_shift,
                "count":    dominant_count,
                "total":    total_downs,
                "message":  f"{dominant_count} of {total_downs} machine failures occurred during "
                            f"{dominant_shift}. Consider additional pre-shift checks during this window.",
                "action":   f"Add pre-shift inspection checklist for {dominant_shift}",
            })

    # ── Pattern 4: Session trend ──────────────────────────────────────────────
    if len(log) >= 3:
        recent = [s["count"] for s in log[-3:]]
        if recent[-1] > recent[0]:
            trend = "increasing"
            severity = "HIGH"
        elif recent[-1] < recent[0]:
            trend = "decreasing"
            severity = "LOW"
        else:
            trend = "stable"
            severity = "LOW"

        if trend == "increasing":
            patterns.append({
                "type":     "session_trend",
                "severity": severity,
                "trend":    trend,
                "recent_counts": recent,
                "message":  f"Disruption frequency is {trend}: {recent} in the last 3 sessions. "
                            f"Operational stability may be declining.",
                "action":   "Review maintenance backlog and operator workload",
            })

    # ── Summary ───────────────────────────────────────────────────────────────
    high_count   = sum(1 for p in patterns if p["severity"] == "HIGH")
    medium_count = sum(1 for p in patterns if p["severity"] == "MEDIUM")

    return {
        "has_history":      True,
        "sessions_analysed": len(log),
        "total_events":     len(all_events),
        "patterns":         patterns,
        "pattern_count":    len(patterns),
        "high_severity":    high_count,
        "medium_severity":  medium_count,
        "top_pattern":      patterns[0] if patterns else None,
    }


def get_disruption_history_summary() -> dict:
    """
    Returns a concise summary of disruption history for display in the UI.
    """
    log  = load_disruption_log()
    if not log:
        return {"sessions": 0, "total_disruptions": 0, "events": []}

    all_events = [d for s in log for d in s.get("disruptions", [])]
    by_type    = Counter(e.get("type") for e in all_events)
    by_line    = Counter(e.get("line_id") for e in all_events if e.get("line_id"))

    return {
        "sessions":          len(log),
        "total_disruptions": len(all_events),
        "by_type":           dict(by_type),
        "most_affected_line": by_line.most_common(1)[0] if by_line else None,
        "last_session":      log[-1]["timestamp"] if log else None,
    }


# ── Seed helper (for testing without real sessions) ───────────────────────────

def seed_demo_history():
    """
    Writes realistic fake history so the watchdog has patterns to detect
    even on a fresh install. Call once during demo setup.
    """
    sessions = [
        {
            "session_id": "demo_001", "timestamp": "2025-03-28T06:30:00",
            "count": 2,
            "disruptions": [
                {"type": "machine_down", "line_id": "L03",
                 "start_time": "2025-03-28 08:00", "duration_h": 3,
                 "reason": "Belt snapped", "impact": "L03 offline 3h"},
                {"type": "inventory_cut", "product_id": "P009",
                 "cut_pct": 40, "reason": "Supplier delay",
                 "impact": "P009 stock cut 40%"},
            ]
        },
        {
            "session_id": "demo_002", "timestamp": "2025-03-29T06:15:00",
            "count": 1,
            "disruptions": [
                {"type": "machine_down", "line_id": "L03",
                 "start_time": "2025-03-29 07:30", "duration_h": 2,
                 "reason": "Sensor fault", "impact": "L03 offline 2h"},
            ]
        },
        {
            "session_id": "demo_003", "timestamp": "2025-03-30T06:00:00",
            "count": 3,
            "disruptions": [
                {"type": "machine_down", "line_id": "L05",
                 "start_time": "2025-03-30 09:00", "duration_h": 4,
                 "reason": "Motor overheating", "impact": "L05 offline 4h"},
                {"type": "order_rush", "product_id": "P001",
                 "qty_kg": 900, "due_hours": 8,
                 "impact": "Rush order 900kg P001"},
                {"type": "inventory_cut", "product_id": "P009",
                 "cut_pct": 30, "reason": "Quality rejection",
                 "impact": "P009 stock cut 30%"},
            ]
        },
        {
            "session_id": "demo_004", "timestamp": "2025-03-31T06:00:00",
            "count": 2,
            "disruptions": [
                {"type": "machine_down", "line_id": "L03",
                 "start_time": "2025-03-31 08:30", "duration_h": 5,
                 "reason": "Planned inspection overrun", "impact": "L03 offline 5h"},
                {"type": "inventory_cut", "product_id": "P007",
                 "cut_pct": 50, "reason": "Batch rejection",
                 "impact": "P007 stock cut 50%"},
            ]
        },
    ]

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    LOG_PATH.write_text(json.dumps(sessions, indent=2))
    return {"seeded": len(sessions), "path": str(LOG_PATH)}


# ── Session outcome memory ─────────────────────────────────────────────────────

OUTCOMES_PATH = Path(os.environ.get("PLANT_DATA_DIR", "plant_data")).parent / "session_outcomes.json"


def save_session_outcome(
    final_strategy:      str,
    approved_kpis:       dict,
    negotiation_rounds:  int  = 0,
    tradeoff_accepted:   str  = None,   # proposal ID accepted e.g. "P1"
    what_if_used:        str  = None,   # what-if constraint used e.g. "maximize_throughput"
    disruptions_count:   int  = 0,
    session_id:          str  = None,
) -> dict:
    """
    Saves the outcome of an approved planning session.
    Called automatically by graph.py when planner approves a plan.
    """
    outcomes = _load_outcomes()

    record = {
        "session_id":         session_id or datetime.now().strftime("%Y%m%d_%H%M%S"),
        "timestamp":          datetime.now().isoformat(),
        "final_strategy":     final_strategy,
        "approved_kpis":      approved_kpis,
        "negotiation_rounds": negotiation_rounds,
        "tradeoff_accepted":  tradeoff_accepted,
        "what_if_used":       what_if_used,
        "disruptions_count":  disruptions_count,
    }
    outcomes.append(record)

    OUTCOMES_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTCOMES_PATH.write_text(json.dumps(outcomes, indent=2, default=str))
    return {"saved": True, "total_sessions": len(outcomes)}


def load_session_outcomes() -> list[dict]:
    """Load all past approved session outcomes."""
    return _load_outcomes()


def compute_learned_weights(min_sessions: int = 3) -> dict:
    """
    Analyses past approved sessions and returns adjusted KPI weights.

    Logic:
    - If planner consistently approves high-throughput plans → raise throughput weight
    - If planner accepts plans with high changeover → lower changeover weight
    - If planner tolerates late orders → lower late_orders_pct weight
    - If planner always negotiates to what-if → trust agent proposals more
    - Falls back to DEFAULT_WEIGHTS if not enough history

    Returns dict of weights ready to pass to KPIEvaluator.
    """
    DEFAULT = {
        "late_orders_pct":      0.35,
        "total_lateness_min":   0.20,
        "avg_utilization_pct":  0.15,
        "total_changeover_min": 0.15,
        "inventory_alerts":     0.10,
        "unscheduled_orders":   0.05,
    }

    outcomes = _load_outcomes()
    if len(outcomes) < min_sessions:
        return {"weights": DEFAULT, "learned": False,
                "reason": f"Only {len(outcomes)} sessions — need {min_sessions} to learn"}

    # ── Extract signals from approved KPIs ────────────────────────────────────
    late_rates      = [o["approved_kpis"].get("late_orders_pct", 0)        for o in outcomes if o.get("approved_kpis")]
    changeover_mins = [o["approved_kpis"].get("total_changeover_min", 0)    for o in outcomes if o.get("approved_kpis")]
    throughputs     = [o["approved_kpis"].get("throughput_kg", 0)           for o in outcomes if o.get("approved_kpis")]
    util_rates      = [o["approved_kpis"].get("avg_utilization_pct", 0)     for o in outcomes if o.get("approved_kpis")]

    avg_late        = sum(late_rates) / len(late_rates) if late_rates else 5
    avg_changeover  = sum(changeover_mins) / len(changeover_mins) if changeover_mins else 400
    avg_throughput  = sum(throughputs) / len(throughputs) if throughputs else 40000
    avg_util        = sum(util_rates) / len(util_rates) if util_rates else 42

    # Strategy preferences
    strategy_counts = Counter(o.get("final_strategy", "") for o in outcomes)
    top_strategy    = strategy_counts.most_common(1)[0][0] if strategy_counts else ""

    # What-if usage — signals planner preference for a constraint
    what_if_counts  = Counter(o.get("what_if_used") for o in outcomes if o.get("what_if_used"))
    top_what_if     = what_if_counts.most_common(1)[0][0] if what_if_counts else None

    # Negotiation behaviour — avg rounds before approval
    avg_rounds = sum(o.get("negotiation_rounds", 0) for o in outcomes) / len(outcomes)

    # ── Adjust weights based on signals ──────────────────────────────────────
    weights = dict(DEFAULT)
    reasons = []

    # Planner tolerates late orders (avg > 8%) → reduce weight
    if avg_late > 8:
        weights["late_orders_pct"] = max(0.15, DEFAULT["late_orders_pct"] - 0.10)
        weights["total_lateness_min"] = max(0.10, DEFAULT["total_lateness_min"] - 0.05)
        reasons.append(f"Planner accepts ~{avg_late:.1f}% late orders — reduced lateness weight")

    # Planner tolerates high changeover (avg > 600 min) → reduce weight
    if avg_changeover > 600:
        weights["total_changeover_min"] = max(0.05, DEFAULT["total_changeover_min"] - 0.07)
        reasons.append(f"Planner accepts {avg_changeover:.0f} min avg changeover — reduced changeover weight")

    # Planner prefers throughput → raise throughput proxy (utilisation)
    if "throughput" in top_strategy.lower() or top_what_if == "maximize_throughput":
        weights["avg_utilization_pct"] = min(0.30, DEFAULT["avg_utilization_pct"] + 0.10)
        reasons.append(f"Planner consistently picks throughput-first — raised utilisation weight")

    # Planner prefers changeover min → raise changeover weight
    if top_what_if == "minimize_changeover":
        weights["total_changeover_min"] = min(0.30, DEFAULT["total_changeover_min"] + 0.10)
        reasons.append("Planner prefers low changeover — raised changeover weight")

    # Normalise so weights sum to 1.0
    total = sum(weights.values())
    weights = {k: round(v / total, 4) for k, v in weights.items()}

    return {
        "weights":          weights,
        "learned":          True,
        "sessions_used":    len(outcomes),
        "top_strategy":     top_strategy,
        "top_what_if":      top_what_if,
        "avg_late_pct":     round(avg_late, 1),
        "avg_changeover":   round(avg_changeover, 0),
        "avg_rounds":       round(avg_rounds, 1),
        "adjustments":      reasons,
    }


def seed_demo_outcomes():
    """
    Seeds realistic approved-session outcomes for demo/testing.
    Shows the system learning a preference for throughput.
    """
    sessions = [
        {
            "session_id": "outcome_001", "timestamp": "2025-03-28T07:15:00",
            "final_strategy": "Throughput first", "negotiation_rounds": 2,
            "tradeoff_accepted": "P1", "what_if_used": "maximize_throughput",
            "disruptions_count": 0,
            "approved_kpis": {"late_orders_pct": 5.0, "total_lateness_min": 90,
                               "throughput_kg": 42023, "avg_utilization_pct": 42.5,
                               "total_changeover_min": 785, "inventory_alerts": 7},
        },
        {
            "session_id": "outcome_002", "timestamp": "2025-03-29T06:45:00",
            "final_strategy": "Throughput first", "negotiation_rounds": 1,
            "tradeoff_accepted": "P1", "what_if_used": "maximize_throughput",
            "disruptions_count": 1,
            "approved_kpis": {"late_orders_pct": 7.5, "total_lateness_min": 120,
                               "throughput_kg": 41500, "avg_utilization_pct": 41.0,
                               "total_changeover_min": 720, "inventory_alerts": 6},
        },
        {
            "session_id": "outcome_003", "timestamp": "2025-03-30T06:30:00",
            "final_strategy": "Priority+EDD", "negotiation_rounds": 1,
            "tradeoff_accepted": None, "what_if_used": None,
            "disruptions_count": 2,
            "approved_kpis": {"late_orders_pct": 2.5, "total_lateness_min": 45,
                               "throughput_kg": 40548, "avg_utilization_pct": 41.3,
                               "total_changeover_min": 383, "inventory_alerts": 6},
        },
        {
            "session_id": "outcome_004", "timestamp": "2025-03-31T06:00:00",
            "final_strategy": "Throughput first", "negotiation_rounds": 3,
            "tradeoff_accepted": "P1", "what_if_used": "maximize_throughput",
            "disruptions_count": 1,
            "approved_kpis": {"late_orders_pct": 5.0, "total_lateness_min": 90,
                               "throughput_kg": 42023, "avg_utilization_pct": 42.5,
                               "total_changeover_min": 785, "inventory_alerts": 7},
        },
    ]

    OUTCOMES_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTCOMES_PATH.write_text(json.dumps(sessions, indent=2))
    return {"seeded": len(sessions), "path": str(OUTCOMES_PATH)}


def _load_outcomes() -> list[dict]:
    if not OUTCOMES_PATH.exists():
        return []
    try:
        return json.loads(OUTCOMES_PATH.read_text())
    except Exception:
        return []