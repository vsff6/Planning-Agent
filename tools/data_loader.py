"""
data_loader.py
--------------
Singleton data loader. All tools import from here — data is loaded once
and shared across the tool layer. Avoids repeated CSV reads per agent call.
"""

import pandas as pd
from pathlib import Path
from datetime import datetime

DATA_DIR       = Path("./plant_data")
PLANNING_START = datetime(2025, 4, 1, 6, 0)
PLANNING_END   = datetime(2025, 4, 2, 6, 0)

_cache: dict | None = None


def load_data(data_dir: Path = DATA_DIR) -> dict[str, pd.DataFrame]:
    """Load all plant CSVs into a shared dict. Cached after first call."""
    global _cache
    if _cache is not None:
        return _cache
    _cache = {
        "products":    pd.read_csv(data_dir / "products.csv"),
        "lines":       pd.read_csv(data_dir / "lines.csv"),
        "shifts":      pd.read_csv(data_dir / "shifts.csv"),
        "maintenance": pd.read_csv(data_dir / "maintenance.csv"),
        "changeover":  pd.read_csv(data_dir / "changeover.csv"),
        "inventory":   pd.read_csv(data_dir / "inventory.csv"),
        "orders":      pd.read_csv(data_dir / "orders.csv"),
    }
    return _cache


def reset_cache():
    """Force reload on next call (used after disruptions mutate data)."""
    global _cache
    _cache = None
