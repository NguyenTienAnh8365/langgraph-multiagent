"""Demand Planning connector — forecast nhu cầu (như Kinaxis/o9/SAP IBP)."""

from __future__ import annotations

from typing import Any

from .base import SimConnector


class DemandPlanningConnector(SimConnector):
    system_name = "DemandPlanning"

    def get_forecast(self, sku: str, horizon_days: int) -> dict[str, Any]:
        inv = self.state.inventory[sku]
        daily = inv.daily_demand_eff()
        return {
            "sku": sku,
            "daily_demand_eff": round(daily, 1),
            "forecast_14d_units": round(daily * 14),
            "forecast_30d_units": round(daily * 30),
            "forecast_horizon_units": round(daily * horizon_days),
            "trend_pct": inv.demand_trend_pct,
        }
