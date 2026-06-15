"""
scheduler.py
------------
Greedy priority-based scheduler.
Assigns orders to lines respecting all hard constraints.
Produces a Schedule object that agents can inspect, compare, and explain.
"""

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Optional
import pandas as pd

from constraint_validator import ConstraintValidator


# ── Data structures ──────────────────────────────────────────────────────────

@dataclass
class ScheduledTask:
    order_id:       str
    product_id:     str
    product_family: str
    line_id:        str
    start_time:     datetime
    end_time:       datetime
    qty_kg:         float
    priority:       str
    due_datetime:   datetime
    changeover_min: int      = 0
    is_late:        bool     = False
    lateness_min:   int      = 0

    @property
    def duration_h(self) -> float:
        return (self.end_time - self.start_time).total_seconds() / 3600


@dataclass
class UnscheduledOrder:
    order_id:   str
    product_id: str
    qty_kg:     float
    priority:   str
    reason:     str


@dataclass
class Schedule:
    name:           str
    created_at:     datetime
    planning_start: datetime
    planning_end:   datetime
    tasks:          list[ScheduledTask]  = field(default_factory=list)
    unscheduled:    list[UnscheduledOrder] = field(default_factory=list)
    kpis:           dict                 = field(default_factory=dict)

    @property
    def n_scheduled(self) -> int:
        return len(self.tasks)

    @property
    def n_unscheduled(self) -> int:
        return len(self.unscheduled)

    def tasks_by_line(self) -> dict[str, list[ScheduledTask]]:
        result: dict[str, list[ScheduledTask]] = {}
        for t in sorted(self.tasks, key=lambda x: x.start_time):
            result.setdefault(t.line_id, []).append(t)
        return result

    def to_dataframe(self) -> pd.DataFrame:
        if not self.tasks:
            return pd.DataFrame()
        return pd.DataFrame([
            {
                "order_id":       t.order_id,
                "product_id":     t.product_id,
                "product_family": t.product_family,
                "line_id":        t.line_id,
                "start_time":     t.start_time.strftime("%Y-%m-%d %H:%M"),
                "end_time":       t.end_time.strftime("%Y-%m-%d %H:%M"),
                "duration_h":     round(t.duration_h, 2),
                "qty_kg":         t.qty_kg,
                "priority":       t.priority,
                "due_datetime":   t.due_datetime.strftime("%Y-%m-%d %H:%M"),
                "changeover_min": t.changeover_min,
                "is_late":        t.is_late,
                "lateness_min":   t.lateness_min,
            }
            for t in self.tasks
        ])

    def summary(self) -> str:
        k = self.kpis
        lines = [
            f"Schedule : {self.name}",
            f"Orders   : {self.n_scheduled} scheduled / {self.n_unscheduled} unscheduled",
            f"KPIs:",
            f"  Late orders       : {k.get('late_orders', '?')} ({k.get('late_orders_pct', '?')}%)",
            f"  Total lateness    : {k.get('total_lateness_min', '?')} min",
            f"  Throughput        : {k.get('throughput_kg', '?'):,.0f} kg",
            f"  Avg utilization   : {k.get('avg_utilization_pct', '?')}%",
            f"  Total changeover  : {k.get('total_changeover_min', '?')} min",
            f"  Inventory alerts  : {k.get('inventory_alerts', '?')}",
        ]
        return "\n".join(lines)


# ── Scheduler ────────────────────────────────────────────────────────────────

class GreedyScheduler:
    """
    Priority-based greedy scheduler.

    Scheduling logic:
    1. Sort orders: High > Medium > Low priority, then by due date (earliest first)
    2. For each order, find feasible lines (validator)
    3. Pick the line with earliest available slot that minimises changeover
    4. Assign, update line state, move to next order
    5. If no feasible line exists, mark order as unscheduled with reason
    """

    PRIORITY_WEIGHT = {"High": 0, "Medium": 1, "Low": 2}

    def __init__(self, data: dict[str, pd.DataFrame], planning_start: datetime, planning_end: datetime):
        self.data           = data
        self.planning_start = planning_start
        self.planning_end   = planning_end
        self.validator      = ConstraintValidator(data)
        self.products       = data["products"].set_index("product_id")
        self.lines_df       = data["lines"].set_index("line_id")

    def run(self, orders: pd.DataFrame, name: str = "Schedule") -> Schedule:
        """Run the greedy scheduler and return a Schedule object."""
        schedule = Schedule(
            name=name,
            created_at=datetime.now(),
            planning_start=self.planning_start,
            planning_end=self.planning_end,
        )

        # Sort by priority then due date
        sorted_orders = orders.copy()
        sorted_orders["_priority_rank"] = sorted_orders["priority"].map(self.PRIORITY_WEIGHT)
        sorted_orders["_due_dt"]        = pd.to_datetime(sorted_orders["due_datetime"])
        sorted_orders = sorted_orders.sort_values(["_priority_rank", "_due_dt"]).drop(
            columns=["_priority_rank", "_due_dt"]
        )

        # Track line state: next available time, last product run
        line_ids                                 = list(self.lines_df.index)
        line_available: dict[str, datetime]      = {l: self.planning_start for l in line_ids}
        line_last_product: dict[str, Optional[str]] = {l: None for l in line_ids}

        for _, order in sorted_orders.iterrows():
            task = self._assign_order(
                order, line_available, line_last_product, schedule
            )
            if task:
                line_available[task.line_id]    = task.end_time
                line_last_product[task.line_id] = task.product_id

        schedule.kpis = self._compute_kpis(schedule, line_available)
        return schedule

    def run_scenarios(self, orders: pd.DataFrame, n: int = 3) -> list[Schedule]:
        """
        Generate n candidate schedules with different ordering strategies.
        Returns a list sorted by score (best first).
        """
        strategies = [
            ("Priority+EDD",     orders),
            ("EDD only",         orders.sort_values("due_datetime")),
            ("Throughput first", orders.sort_values("qty_kg", ascending=False)),
            ("Changeover min",   self._changeover_sorted(orders)),
        ]
        schedules = []
        for name, ordered in strategies[:n]:
            s = self.run(ordered, name=name)
            schedules.append(s)
        return schedules

    # ── Internal helpers ───────────────────────────────────────────────────────

    def _assign_order(
        self,
        order: pd.Series,
        line_available: dict[str, datetime],
        line_last_product: dict[str, Optional[str]],
        schedule: Schedule,
    ) -> Optional[ScheduledTask]:

        product   = self.products.loc[order["product_id"]]
        due       = datetime.strptime(order["due_datetime"], "%Y-%m-%d %H:%M")
        best_task = None
        best_score = float("inf")

        for line_id in self.lines_df.index:
            prev_product = line_last_product[line_id]

            # Changeover time
            co_min = self.validator.get_changeover_time(
                prev_product, order["product_id"]
            ) if prev_product else 0

            start = line_available[line_id] + timedelta(minutes=co_min)
            if start >= self.planning_end:
                continue

            result = self.validator.validate(order, line_id, start, prev_product)
            if not result.valid:
                continue

            eff      = self.lines_df.loc[line_id, "efficiency_pct"]
            prod_h   = order["qty_kg"] / (product["rate_kg_h"] * eff)
            end_time = start + timedelta(hours=prod_h)

            if end_time > self.planning_end:
                continue  # Doesn't fit in window

            # Score: lateness + changeover penalty
            lateness = max(0, (end_time - due).total_seconds() / 60)
            score    = lateness + co_min * 0.5
            if score < best_score:
                best_score = score
                best_task  = ScheduledTask(
                    order_id=order["order_id"],
                    product_id=order["product_id"],
                    product_family=order["product_family"],
                    line_id=line_id,
                    start_time=start,
                    end_time=end_time,
                    qty_kg=order["qty_kg"],
                    priority=order["priority"],
                    due_datetime=due,
                    changeover_min=co_min,
                    is_late=end_time > due,
                    lateness_min=max(0, int((end_time - due).total_seconds() / 60)),
                )

        if best_task:
            schedule.tasks.append(best_task)
            return best_task
        else:
            # Build reason from first line's validation
            line_id   = list(self.lines_df.index)[0]
            prev      = line_last_product[line_id]
            result    = self.validator.validate(order, line_id, line_available[line_id], prev)
            reason    = "; ".join(result.violations) if result.violations else "No feasible line found"
            schedule.unscheduled.append(UnscheduledOrder(
                order_id=order["order_id"],
                product_id=order["product_id"],
                qty_kg=order["qty_kg"],
                priority=order["priority"],
                reason=reason,
            ))
            return None

    def _compute_kpis(self, schedule: Schedule, line_available: dict) -> dict:
        tasks = schedule.tasks
        if not tasks:
            return {}

        n_total    = len(tasks) + len(schedule.unscheduled)
        late_tasks = [t for t in tasks if t.is_late]
        total_h    = (self.planning_end - self.planning_start).total_seconds() / 3600

        # Line utilization
        util = []
        for line_id in self.lines_df.index:
            line_tasks  = [t for t in tasks if t.line_id == line_id]
            productive_h = sum(t.duration_h for t in line_tasks)
            util.append(round(productive_h / total_h * 100, 1))

        # Inventory alerts (orders that will push stock below reorder)
        inv_alerts = 0
        inv = self.data["inventory"].set_index("product_id")
        for t in tasks:
            if t.product_id in inv.index:
                row         = inv.loc[t.product_id]
                stock_after = row["stock_kg"] - t.qty_kg
                if stock_after < row["reorder_point_kg"]:
                    inv_alerts += 1

        return {
            "scheduled_orders":    len(tasks),
            "unscheduled_orders":  len(schedule.unscheduled),
            "late_orders":         len(late_tasks),
            "late_orders_pct":     round(len(late_tasks) / n_total * 100, 1),
            "total_lateness_min":  sum(t.lateness_min for t in late_tasks),
            "throughput_kg":       round(sum(t.qty_kg for t in tasks), 1),
            "avg_utilization_pct": round(sum(util) / len(util), 1),
            "max_utilization_pct": max(util),
            "min_utilization_pct": min(util),
            "total_changeover_min": sum(t.changeover_min for t in tasks),
            "n_changeovers":       sum(1 for t in tasks if t.changeover_min > 0),
            "inventory_alerts":    inv_alerts,
        }

    def _changeover_sorted(self, orders: pd.DataFrame) -> pd.DataFrame:
        """Sort orders to minimise total changeover (greedy family grouping)."""
        result = []
        remaining = orders.copy()
        current_family = None

        while not remaining.empty:
            if current_family:
                same = remaining[remaining["product_family"] == current_family]
                if not same.empty:
                    row = same.iloc[0]
                else:
                    row = remaining.iloc[0]
            else:
                row = remaining.iloc[0]
            result.append(row)
            current_family = row["product_family"]
            remaining = remaining.drop(row.name)

        return pd.DataFrame(result)
