"""
run_engine.py
-------------
End-to-end test of the scheduling engine.
Loads simulated data → runs 3 candidate schedules → ranks and explains them.
"""

import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import pandas as pd
from datetime import datetime
from scheduler import GreedyScheduler
from kpi_evaluator import KPIEvaluator

DATA_DIR       = "./plant_data"
PLANNING_START = datetime(2025, 4, 1, 6, 0)
PLANNING_END   = PLANNING_START + pd.Timedelta(hours=24)

# ── Load data ────────────────────────────────────────────────────────────────
print("Loading plant data...")
data = {
    "products":    pd.read_csv(f"{DATA_DIR}/products.csv"),
    "lines":       pd.read_csv(f"{DATA_DIR}/lines.csv"),
    "shifts":      pd.read_csv(f"{DATA_DIR}/shifts.csv"),
    "maintenance": pd.read_csv(f"{DATA_DIR}/maintenance.csv"),
    "changeover":  pd.read_csv(f"{DATA_DIR}/changeover.csv"),
    "inventory":   pd.read_csv(f"{DATA_DIR}/inventory.csv"),
    "orders":      pd.read_csv(f"{DATA_DIR}/orders.csv"),
}
print(f"  {len(data['orders'])} orders | {len(data['lines'])} lines | "
      f"{len(data['maintenance'])} maintenance windows\n")

# ── Run scheduler ────────────────────────────────────────────────────────────
scheduler = GreedyScheduler(data, PLANNING_START, PLANNING_END)
evaluator = KPIEvaluator()

print("Generating 3 candidate schedules...")
schedules = scheduler.run_scenarios(data["orders"], n=3)

# ── Evaluate and rank ─────────────────────────────────────────────────────────
scored = evaluator.rank(schedules)

# ── Print results ─────────────────────────────────────────────────────────────
print("\n" + "="*65)
print("SCHEDULE COMPARISON")
print("="*65)
print(evaluator.comparison_table(scored))

print("\n" + "="*65)
print("PLANNER RECOMMENDATION")
print("="*65)
print(evaluator.recommendation_text(scored))

print("\n" + "="*65)
print("BEST SCHEDULE — TASK DETAIL (first 15 tasks)")
print("="*65)
best_df = scored[0].schedule.to_dataframe()
print(best_df[["order_id","line_id","product_family","start_time",
               "end_time","qty_kg","priority","is_late","lateness_min",
               "changeover_min"]].head(15).to_string(index=False))

print("\n" + "="*65)
print("UNSCHEDULED ORDERS")
print("="*65)
for u in scored[0].schedule.unscheduled:
    print(f"  {u.order_id} | {u.product_id} | {u.qty_kg:.0f} kg | "
          f"{u.priority} | Reason: {u.reason}")
if not scored[0].schedule.unscheduled:
    print("  None — all orders scheduled ✓")

# ── Save best schedule ────────────────────────────────────────────────────────
out_path = "./plant_data/best_schedule.csv"
best_df.to_csv(out_path, index=False)
print(f"\nBest schedule saved to: {out_path}")
