"""
kpi_evaluator.py
----------------
Scores and compares Schedule objects.
Produces ranked recommendations with human-readable explanations.
This is the output layer that agents will use to explain tradeoffs.
"""

from dataclasses import dataclass
from typing import Optional
from scheduler import Schedule


# ── Weights (tuneable per business context) ──────────────────────────────────
DEFAULT_WEIGHTS = {
    "late_orders_pct":      0.35,   # Most important: avoid late deliveries
    "total_lateness_min":   0.20,   # Total lateness magnitude
    "avg_utilization_pct":  0.15,   # Keep lines busy (inverted — low util is bad)
    "total_changeover_min": 0.15,   # Less changeover = more productive time
    "inventory_alerts":     0.10,   # Inventory risk
    "unscheduled_orders":   0.05,   # Penalise dropped orders
}


@dataclass
class ScoredSchedule:
    schedule:    Schedule
    score:       float          # 0–100, higher = better
    rank:        int
    strengths:   list[str]
    weaknesses:  list[str]
    explanation: str


class KPIEvaluator:
    """
    Evaluates one or more schedules, scores them, and produces
    ranked recommendations with plain-language explanations.
    """

    def __init__(self, weights: Optional[dict] = None):
        self.weights = weights or DEFAULT_WEIGHTS

    # ── Public API ────────────────────────────────────────────────────────────

    def evaluate(self, schedule: Schedule) -> ScoredSchedule:
        """Evaluate a single schedule."""
        return self._score_one(schedule, [schedule])

    def rank(self, schedules: list[Schedule]) -> list[ScoredSchedule]:
        """
        Rank multiple schedules best-to-worst.
        Returns list of ScoredSchedule sorted by rank (1 = best).
        """
        scored = [self._score_one(s, schedules) for s in schedules]
        scored.sort(key=lambda x: x.score, reverse=True)
        for i, s in enumerate(scored):
            s.rank = i + 1
        return scored

    def comparison_table(self, scored: list[ScoredSchedule]) -> str:
        """Return a formatted comparison table for display / agent use."""
        headers = ["Rank", "Name", "Score", "Late", "Lateness(min)",
                   "Throughput(kg)", "Util%", "Changeover(min)", "Inv.Alerts"]
        rows = []
        for ss in scored:
            k = ss.schedule.kpis
            rows.append([
                f"#{ss.rank}",
                ss.schedule.name,
                f"{ss.score:.1f}",
                f"{k.get('late_orders', '?')} ({k.get('late_orders_pct', '?')}%)",
                str(k.get('total_lateness_min', '?')),
                f"{k.get('throughput_kg', 0):,.0f}",
                f"{k.get('avg_utilization_pct', '?')}%",
                str(k.get('total_changeover_min', '?')),
                str(k.get('inventory_alerts', '?')),
            ])

        col_widths = [
            max(len(h), max(len(r[i]) for r in rows))
            for i, h in enumerate(headers)
        ]

        def fmt_row(r):
            return "  ".join(v.ljust(w) for v, w in zip(r, col_widths))

        sep = "  ".join("-" * w for w in col_widths)
        lines = [fmt_row(headers), sep] + [fmt_row(r) for r in rows]
        return "\n".join(lines)

    def recommendation_text(self, scored: list[ScoredSchedule]) -> str:
        """
        Plain-language recommendation suitable for planners.
        This is what the Explainer agent will deliver.
        """
        if not scored:
            return "No schedules to evaluate."

        best = scored[0]
        lines = [
            f"RECOMMENDATION: {best.schedule.name}  (Score: {best.score:.1f}/100)",
            "",
            f"Why this plan:",
        ]
        for s in best.strengths:
            lines.append(f"  ✓ {s}")

        if best.weaknesses:
            lines.append("")
            lines.append("What was deprioritised:")
            for w in best.weaknesses:
                lines.append(f"  ✗ {w}")

        lines.append("")
        lines.append(best.explanation)

        if len(scored) > 1:
            lines.append("")
            lines.append("Alternatives considered:")
            for ss in scored[1:]:
                delta_late = (
                    ss.schedule.kpis.get("late_orders", 0)
                    - best.schedule.kpis.get("late_orders", 0)
                )
                delta_co   = (
                    ss.schedule.kpis.get("total_changeover_min", 0)
                    - best.schedule.kpis.get("total_changeover_min", 0)
                )
                lines.append(
                    f"  • {ss.schedule.name} (Score {ss.score:.1f}): "
                    f"{'+' if delta_late>=0 else ''}{delta_late} late orders, "
                    f"{'+' if delta_co>=0 else ''}{delta_co} min changeover"
                )

        return "\n".join(lines)

    # ── Internal scoring ──────────────────────────────────────────────────────

    def _score_one(self, schedule: Schedule, all_schedules: list[Schedule]) -> ScoredSchedule:
        k = schedule.kpis
        if not k:
            return ScoredSchedule(
                schedule=schedule, score=0.0, rank=99,
                strengths=[], weaknesses=[], explanation="No KPIs available."
            )

        # Normalise each KPI relative to the range across all schedules
        scores = {}
        for metric, weight in self.weights.items():
            values = [s.kpis.get(metric, 0) for s in all_schedules]
            v      = k.get(metric, 0)
            mn, mx = min(values), max(values)

            if mx == mn:
                normalised = 1.0  # All schedules equal on this metric
            else:
                normalised = (v - mn) / (mx - mn)

            # For metrics where LOWER is better, invert
            if metric in ("late_orders_pct", "total_lateness_min",
                          "total_changeover_min", "inventory_alerts",
                          "unscheduled_orders"):
                normalised = 1.0 - normalised

            scores[metric] = normalised * weight

        total_score = sum(scores.values()) / sum(self.weights.values()) * 100

        strengths, weaknesses = self._explain(k, all_schedules)
        explanation = self._build_explanation(schedule, k, scores)

        return ScoredSchedule(
            schedule=schedule,
            score=round(total_score, 1),
            rank=1,
            strengths=strengths,
            weaknesses=weaknesses,
            explanation=explanation,
        )

    def _explain(self, k: dict, all_schedules: list[Schedule]) -> tuple[list, list]:
        strengths  = []
        weaknesses = []

        all_late   = [s.kpis.get("late_orders", 0)         for s in all_schedules]
        all_co     = [s.kpis.get("total_changeover_min", 0) for s in all_schedules]
        all_util   = [s.kpis.get("avg_utilization_pct", 0)  for s in all_schedules]
        all_unsched= [s.kpis.get("unscheduled_orders", 0)   for s in all_schedules]

        if k.get("late_orders", 0) == min(all_late):
            strengths.append(f"Fewest late orders: {k['late_orders']} ({k['late_orders_pct']}%)")
        elif k.get("late_orders", 0) == max(all_late):
            weaknesses.append(f"Most late orders: {k['late_orders']} ({k['late_orders_pct']}%)")

        if k.get("total_changeover_min", 0) == min(all_co):
            strengths.append(f"Lowest changeover time: {k['total_changeover_min']} min total")
        elif k.get("total_changeover_min", 0) == max(all_co):
            weaknesses.append(f"Highest changeover time: {k['total_changeover_min']} min")

        if k.get("avg_utilization_pct", 0) == max(all_util):
            strengths.append(f"Best line utilisation: {k['avg_utilization_pct']}% average")
        elif k.get("avg_utilization_pct", 0) == min(all_util):
            weaknesses.append(f"Lowest utilisation: {k['avg_utilization_pct']}% average")

        if k.get("unscheduled_orders", 0) == min(all_unsched):
            strengths.append(f"All orders scheduled" if k["unscheduled_orders"] == 0
                             else f"Fewest dropped orders: {k['unscheduled_orders']}")
        elif k.get("unscheduled_orders", 0) > 0:
            weaknesses.append(f"{k['unscheduled_orders']} orders could not be scheduled")

        if k.get("inventory_alerts", 0) == 0:
            strengths.append("No inventory risk — all materials above reorder point")
        elif k.get("inventory_alerts", 0) > 2:
            weaknesses.append(f"{k['inventory_alerts']} products will fall below reorder point")

        return strengths, weaknesses

    def _build_explanation(self, schedule: Schedule, k: dict, scores: dict) -> str:
        dominant = max(scores, key=lambda m: scores[m] * self.weights[m])
        label_map = {
            "late_orders_pct":      "on-time delivery",
            "total_lateness_min":   "total delay reduction",
            "avg_utilization_pct":  "line utilisation",
            "total_changeover_min": "changeover efficiency",
            "inventory_alerts":     "inventory safety",
            "unscheduled_orders":   "order coverage",
        }
        return (
            f"This schedule scores highest primarily on {label_map.get(dominant, dominant)}. "
            f"It schedules {k.get('scheduled_orders', 0)} orders producing "
            f"{k.get('throughput_kg', 0):,.0f} kg across the 24-hour window. "
            f"Assumptions: orders sorted by stated priority, lines assigned to minimise "
            f"combined lateness and changeover. "
            f"Key risk: {k.get('inventory_alerts', 0)} material replenishment alerts "
            f"that may require procurement action within the planning window."
        )
