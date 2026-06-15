import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
import os

random.seed(42)
np.random.seed(42)

PLANNING_START = datetime(2025, 4, 1, 6, 0)  # Day starts at 06:00
PLANNING_END   = PLANNING_START + timedelta(hours=24)
N_LINES        = 8
OUTPUT_DIR     = "/home/claude/plant_data"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ── Products ────────────────────────────────────────────────────────────────
PRODUCTS = [
    {"product_id": f"P{i:03d}", "description": desc, "family": fam,
     "unit": "kg", "rate_kg_h": rate}
    for i, (desc, fam, rate) in enumerate([
        ("Red Paint A",      "Paint",    800),
        ("Blue Paint B",     "Paint",    750),
        ("Green Paint C",    "Paint",    700),
        ("White Primer X",   "Primer",   900),
        ("Grey Primer Y",    "Primer",   850),
        ("Varnish Clear",    "Varnish",  600),
        ("Varnish Matte",    "Varnish",  580),
        ("Solvent Base S1",  "Solvent",  1100),
        ("Solvent Base S2",  "Solvent",  1050),
        ("Adhesive Type A",  "Adhesive", 400),
        ("Adhesive Type B",  "Adhesive", 380),
        ("Coating UV1",      "Coating",  650),
    ], start=1)
]
df_products = pd.DataFrame(PRODUCTS)

# ── Production Lines ─────────────────────────────────────────────────────────
LINES = []
for i in range(1, N_LINES + 1):
    cap = random.choice([800, 900, 1000, 1100])
    families = random.sample(["Paint","Primer","Varnish","Solvent","Adhesive","Coating"], k=random.randint(3,5))
    LINES.append({
        "line_id":            f"L{i:02d}",
        "description":        f"Production Line {i:02d}",
        "capacity_kg_h":      cap,
        "allowed_families":   "|".join(families),
        "efficiency_pct":     round(random.uniform(0.82, 0.97), 2),
    })
df_lines = pd.DataFrame(LINES)

# ── Labor Shifts ─────────────────────────────────────────────────────────────
SHIFTS = [
    {"shift_id": "S1", "name": "Morning",   "start": "06:00", "end": "14:00", "workers_per_line": 4},
    {"shift_id": "S2", "name": "Afternoon", "start": "14:00", "end": "22:00", "workers_per_line": 4},
    {"shift_id": "S3", "name": "Night",     "start": "22:00", "end": "06:00", "workers_per_line": 3},
]
df_shifts = pd.DataFrame(SHIFTS)

# ── Maintenance Windows ───────────────────────────────────────────────────────
MAINTENANCE = []
for line in LINES:
    if random.random() < 0.45:
        maint_start = PLANNING_START + timedelta(hours=random.randint(1, 18))
        duration    = random.randint(1, 3)
        MAINTENANCE.append({
            "line_id":    line["line_id"],
            "start_time": maint_start.strftime("%Y-%m-%d %H:%M"),
            "end_time":   (maint_start + timedelta(hours=duration)).strftime("%Y-%m-%d %H:%M"),
            "type":       random.choice(["Preventive", "Cleaning", "Inspection"]),
        })
df_maintenance = pd.DataFrame(MAINTENANCE)

# ── Changeover Matrix ─────────────────────────────────────────────────────────
# Changeover time depends on product family transitions
FAMILY_ORDER = ["Paint","Primer","Varnish","Solvent","Adhesive","Coating"]
FAMILY_MATRIX = {
    ("Paint",    "Paint"):    15,  ("Paint",    "Primer"):   45,
    ("Paint",    "Varnish"):  60,  ("Paint",    "Solvent"):  90,
    ("Paint",    "Adhesive"): 120, ("Paint",    "Coating"):  75,
    ("Primer",   "Paint"):    30,  ("Primer",   "Primer"):   10,
    ("Primer",   "Varnish"):  45,  ("Primer",   "Solvent"):  60,
    ("Primer",   "Adhesive"): 90,  ("Primer",   "Coating"):  60,
    ("Varnish",  "Paint"):    60,  ("Varnish",  "Primer"):   45,
    ("Varnish",  "Varnish"):  15,  ("Varnish",  "Solvent"):  45,
    ("Varnish",  "Adhesive"): 90,  ("Varnish",  "Coating"):  30,
    ("Solvent",  "Paint"):    90,  ("Solvent",  "Primer"):   60,
    ("Solvent",  "Varnish"):  45,  ("Solvent",  "Solvent"):  10,
    ("Solvent",  "Adhesive"): 60,  ("Solvent",  "Coating"):  45,
    ("Adhesive", "Paint"):    120, ("Adhesive", "Primer"):   90,
    ("Adhesive", "Varnish"):  90,  ("Adhesive", "Solvent"):  60,
    ("Adhesive", "Adhesive"): 20,  ("Adhesive", "Coating"):  75,
    ("Coating",  "Paint"):    75,  ("Coating",  "Primer"):   60,
    ("Coating",  "Varnish"):  30,  ("Coating",  "Solvent"):  45,
    ("Coating",  "Adhesive"): 75,  ("Coating",  "Coating"):  15,
}

rows = []
for p1 in PRODUCTS:
    for p2 in PRODUCTS:
        base = FAMILY_MATRIX.get((p1["family"], p2["family"]), 60)
        jitter = random.randint(-5, 10)
        rows.append({
            "from_product": p1["product_id"],
            "to_product":   p2["product_id"],
            "changeover_min": max(0, base + jitter) if p1["product_id"] != p2["product_id"] else 0,
        })
df_changeover = pd.DataFrame(rows)

# ── Inventory ─────────────────────────────────────────────────────────────────
MATERIALS = [
    {"material_id": f"M{i:03d}", "product_id": p["product_id"],
     "description": f"Raw material for {p['description']}",
     "stock_kg": round(random.uniform(500, 8000), 1),
     "reorder_point_kg": round(random.uniform(300, 1000), 1),
     "lead_time_h": random.choice([2, 4, 6, 8])}
    for i, p in enumerate(PRODUCTS, start=1)
]
df_inventory = pd.DataFrame(MATERIALS)

# ── Orders ────────────────────────────────────────────────────────────────────
ORDERS = []
for i in range(1, 41):
    product = random.choice(PRODUCTS)
    qty     = round(random.uniform(200, 3000), 1)
    urgency = random.choices(["High","Medium","Low"], weights=[0.25, 0.5, 0.25])[0]
    hours_to_due = {"High": random.randint(4, 12),
                    "Medium": random.randint(10, 20),
                    "Low": random.randint(18, 30)}[urgency]
    due = PLANNING_START + timedelta(hours=hours_to_due)
    ORDERS.append({
        "order_id":       f"ORD{i:04d}",
        "product_id":     product["product_id"],
        "product_family": product["family"],
        "qty_kg":         qty,
        "due_datetime":   due.strftime("%Y-%m-%d %H:%M"),
        "priority":       urgency,
        "customer":       f"Customer_{random.randint(1,15):02d}",
        "status":         "Released",
    })
df_orders = pd.DataFrame(ORDERS)

# ── Save all CSVs ─────────────────────────────────────────────────────────────
files = {
    "products.csv":     df_products,
    "lines.csv":        df_lines,
    "shifts.csv":       df_shifts,
    "maintenance.csv":  df_maintenance,
    "changeover.csv":   df_changeover,
    "inventory.csv":    df_inventory,
    "orders.csv":       df_orders,
}

for fname, df in files.items():
    df.to_csv(f"{OUTPUT_DIR}/{fname}", index=False)

# ── Summary ───────────────────────────────────────────────────────────────────
print("=== Simulation Summary ===")
print(f"Planning window : {PLANNING_START}  →  {PLANNING_END}")
print(f"Production lines: {len(df_lines)}")
print(f"Products        : {len(df_products)}")
print(f"Orders          : {len(df_orders)}  |  Total qty: {df_orders['qty_kg'].sum():,.0f} kg")
print(f"  High priority : {(df_orders.priority=='High').sum()}")
print(f"  Medium        : {(df_orders.priority=='Medium').sum()}")
print(f"  Low           : {(df_orders.priority=='Low').sum()}")
print(f"Maintenance jobs: {len(df_maintenance)}")
print(f"Inventory items : {len(df_inventory)}")
print(f"\nFiles written to: {OUTPUT_DIR}/")
for f in files:
    print(f"  ✓ {f}")
