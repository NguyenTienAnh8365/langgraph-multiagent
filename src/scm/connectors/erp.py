"""ERP connector — đơn hàng, tồn kho tổng, ràng buộc tài chính (như SAP/Oracle)."""

from __future__ import annotations

from typing import Any

from .base import SimConnector


class ERPConnector(SimConnector):
    system_name = "ERP"

    def get_inventory(self, sku: str) -> dict[str, Any]:
        inv = self.state.inventory[sku]
        return {
            "sku": inv.sku,
            "description": inv.description,
            "on_hand_units": inv.on_hand_units,
            "safety_stock_units": inv.safety_stock_units,
            "avg_daily_demand_units": inv.avg_daily_demand_units,
            "demand_trend_pct": inv.demand_trend_pct,
            "daily_demand_eff": round(inv.daily_demand_eff(), 1),
        }

    def get_open_orders(self, sku: str) -> list[dict[str, Any]]:
        return [
            {
                "order_id": o.order_id,
                "customer": o.customer,
                "units": o.units,
                "sla_days": o.sla_days,
                "critical": o.critical,
            }
            for o in self.state.open_orders(sku)
        ]

    def get_constraints(self) -> dict[str, Any]:
        s = self.state
        return {
            "budget_premium_pct": s.budget_premium_pct,
            "critical_sla_days": s.critical_sla_days,
            "min_inventory": f"Không để tồn xuống dưới safety stock",
        }
