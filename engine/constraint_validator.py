"""
constraint_validator.py
-----------------------
Validates whether an order can be assigned to a line at a given time slot.
Returns structured results so the scheduler and agents can reason about failures.
"""

from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Optional
import pandas as pd


@dataclass
class ValidationResult:
    valid: bool
    order_id: str
    line_id: str
    violations: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def __repr__(self):
        status = "✓ VALID" if self.valid else "✗ INVALID"
        msg = f"[{status}] Order {self.order_id} → Line {self.line_id}"
        if self.violations:
            msg += "\n  Violations: " + " | ".join(self.violations)
        if self.warnings:
            msg += "\n  Warnings:   " + " | ".join(self.warnings)
        return msg


class ConstraintValidator:
    """
    Validates hard and soft constraints for order-to-line assignment.

    Hard constraints (block assignment):
        - Product family not allowed on line
        - Maintenance window overlap
        - Insufficient inventory

    Soft constraints (warnings only):
        - Inventory below reorder point after production
        - Order will likely be late given start time
        - Line efficiency below threshold
    """

    def __init__(self, data: dict[str, pd.DataFrame]):
        self.lines      = data["lines"].set_index("line_id")
        self.products   = data["products"].set_index("product_id")
        self.inventory  = data["inventory"].set_index("product_id")
        self.shifts     = data["shifts"]
        self.changeover = data["changeover"]
        self.maintenance = data["maintenance"]

        # Pre-build changeover lookup: (from_product, to_product) → minutes
        self._changeover_lookup = {
            (row.from_product, row.to_product): row.changeover_min
            for row in self.changeover.itertuples()
        }

    # ── Public API ────────────────────────────────────────────────────────────

    def validate(
        self,
        order: pd.Series,
        line_id: str,
        start_time: datetime,
        prev_product_id: Optional[str] = None,
    ) -> ValidationResult:
        """
        Validate a single order-line-time assignment.

        Parameters
        ----------
        order           : row from orders DataFrame
        line_id         : target line
        start_time      : proposed start datetime
        prev_product_id : last product run on this line (for changeover check)
        """
        result = ValidationResult(
            valid=True,
            order_id=order["order_id"],
            line_id=line_id,
        )

        if line_id not in self.lines.index:
            result.valid = False
            result.violations.append(f"Line {line_id} does not exist")
            return result

        line    = self.lines.loc[line_id]
        product = self.products.loc[order["product_id"]]

        self._check_family(order, line, result)
        self._check_maintenance(order, line_id, start_time, product, result)
        self._check_inventory(order, product, result)
        self._check_shift_coverage(start_time, product, order, result)

        if prev_product_id:
            self._check_changeover(order, prev_product_id, start_time, result)

        self._warn_lateness(order, start_time, product, line, result)
        self._warn_inventory_reorder(order, product, result)

        return result

    def validate_batch(
        self,
        orders: pd.DataFrame,
        line_id: str,
        start_times: list[datetime],
        prev_products: list[Optional[str]],
    ) -> list[ValidationResult]:
        """Validate multiple orders against a line in sequence."""
        return [
            self.validate(order, line_id, st, prev)
            for (_, order), st, prev in zip(
                orders.iterrows(), start_times, prev_products
            )
        ]

    def feasible_lines(
        self,
        order: pd.Series,
        start_time: datetime,
        prev_products: dict[str, Optional[str]],
    ) -> list[str]:
        """
        Return list of line_ids where this order CAN be assigned at start_time.
        prev_products: {line_id: last_product_id_or_None}
        """
        feasible = []
        for line_id in self.lines.index:
            prev = prev_products.get(line_id)
            r = self.validate(order, line_id, start_time, prev)
            if r.valid:
                feasible.append(line_id)
        return feasible

    def get_changeover_time(
        self, from_product: str, to_product: str
    ) -> int:
        """Return changeover minutes between two products."""
        if from_product == to_product:
            return 0
        return self._changeover_lookup.get((from_product, to_product), 60)

    # ── Hard constraint checks ─────────────────────────────────────────────────

    def _check_family(self, order, line, result):
        allowed = set(line["allowed_families"].split("|"))
        if order["product_family"] not in allowed:
            result.valid = False
            result.violations.append(
                f"Family '{order['product_family']}' not allowed on {result.line_id} "
                f"(allowed: {', '.join(sorted(allowed))})"
            )

    def _check_maintenance(self, order, line_id, start_time, product, result):
        if self.maintenance.empty:
            return
        line_maint = self.maintenance[self.maintenance["line_id"] == line_id]
        if line_maint.empty:
            return

        prod_time_h = order["qty_kg"] / product["rate_kg_h"]
        end_time    = start_time + timedelta(hours=prod_time_h)

        for _, mw in line_maint.iterrows():
            mw_start = datetime.strptime(mw["start_time"], "%Y-%m-%d %H:%M")
            mw_end   = datetime.strptime(mw["end_time"],   "%Y-%m-%d %H:%M")
            if start_time < mw_end and end_time > mw_start:
                result.valid = False
                result.violations.append(
                    f"Maintenance window [{mw['type']}] "
                    f"{mw['start_time']} → {mw['end_time']} overlaps production slot"
                )

    def _check_inventory(self, order, product, result):
        if order["product_id"] not in self.inventory.index:
            result.valid = False
            result.violations.append(
                f"No inventory record for product {order['product_id']}"
            )
            return
        stock = self.inventory.loc[order["product_id"], "stock_kg"]
        if stock < order["qty_kg"]:
            result.valid = False
            result.violations.append(
                f"Insufficient inventory: need {order['qty_kg']:.0f} kg, "
                f"have {stock:.0f} kg"
            )

    def _check_shift_coverage(self, start_time, product, order, result):
        """Ensure at least one shift covers the start of production."""
        shift_map = {
            "S1": (6,  14),
            "S2": (14, 22),
            "S3": (22, 30),  # Night shift spans midnight → treat as 22–30h
        }
        hour = start_time.hour
        covered = any(
            s <= hour < e for s, e in shift_map.values()
        )
        if not covered:
            result.valid = False
            result.violations.append(
                f"No shift coverage at {start_time.strftime('%H:%M')}"
            )

    def _check_changeover(self, order, prev_product_id, start_time, result):
        co_min = self.get_changeover_time(prev_product_id, order["product_id"])
        if co_min > 120:
            result.warnings.append(
                f"High changeover from {prev_product_id} → {order['product_id']}: "
                f"{co_min} min"
            )

    # ── Soft constraint warnings ───────────────────────────────────────────────

    def _warn_lateness(self, order, start_time, product, line, result):
        prod_h   = order["qty_kg"] / (product["rate_kg_h"] * line["efficiency_pct"])
        end_time = start_time + timedelta(hours=prod_h)
        due      = datetime.strptime(order["due_datetime"], "%Y-%m-%d %H:%M")
        if end_time > due:
            late_min = (end_time - due).seconds // 60 + (end_time - due).days * 1440
            result.warnings.append(
                f"Order will be late by ~{late_min} min "
                f"(due {order['due_datetime']}, ends {end_time.strftime('%H:%M')})"
            )

    def _warn_inventory_reorder(self, order, product, result):
        if order["product_id"] not in self.inventory.index:
            return
        inv_row      = self.inventory.loc[order["product_id"]]
        stock_after  = inv_row["stock_kg"] - order["qty_kg"]
        reorder      = inv_row["reorder_point_kg"]
        if stock_after < reorder:
            result.warnings.append(
                f"Stock after production ({stock_after:.0f} kg) below reorder point "
                f"({reorder:.0f} kg) — replenishment needed "
                f"(lead time: {inv_row['lead_time_h']}h)"
            )
