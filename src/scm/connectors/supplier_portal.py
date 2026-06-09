"""Supplier Portal / EDI connector — trạng thái PO, lead time, nguồn thay thế."""

from __future__ import annotations

from typing import Any

from .base import SimConnector


class SupplierPortalConnector(SimConnector):
    system_name = "SupplierPortal"

    def get_primary_status(self, sku: str) -> dict[str, Any]:
        sup = self.state.primary_supplier(sku)
        if sup is None:
            return {}
        open_po = [
            {"po_id": po.po_id, "units": po.units, "eta_day": po.eta_day, "status": po.status}
            for po in self.state.purchase_orders
            if po.supplier_id == sup.supplier_id and po.status == "in_transit"
        ]
        return {
            "supplier_id": sup.supplier_id,
            "name": sup.name,
            "lead_time_days": sup.lead_time_days,
            "status": sup.status,
            "delay_days": sup.delay_days,
            "open_pos": open_po,
        }

    def get_supplier_options(self, sku: str) -> list[dict[str, Any]]:
        return [
            {
                "supplier_id": s.supplier_id,
                "name": s.name,
                "lead_time_days": s.lead_time_days,
                "unit_cost_premium_pct": s.unit_cost_premium_pct,
                "capacity_units": s.capacity_units,
            }
            for s in self.state.alt_suppliers(sku)
        ]

    def get_inbound_pos(self, sku: str, by_day: int) -> dict[str, Any]:
        rows = [
            {"po_id": po.po_id, "supplier_id": po.supplier_id, "units": po.units,
             "eta_day": po.eta_day, "expedited": po.expedited}
            for po in self.state.purchase_orders
            if po.sku == sku and po.status == "in_transit" and po.eta_day <= by_day
        ]
        return {"total_units": sum(r["units"] for r in rows), "pos": rows}
