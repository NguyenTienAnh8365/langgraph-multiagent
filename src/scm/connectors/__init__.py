"""Tầng KẾT NỐI: adapter cho từng hệ thống ngoài (mock đọc world; mai sau trỏ
vào SAP/WMS/TMS thật mà agent không phải đổi).

assemble_context() = gom snapshot từ các connector thành 'context' mà agent đọc
=> mô phỏng luồng dữ liệu chảy từ hệ thống nghiệp vụ vào multi-agent.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..world import World
from .demand_planning import DemandPlanningConnector
from .erp import ERPConnector
from .supplier_portal import SupplierPortalConnector
from .tms import TMSConnector
from .wms import WMSConnector


@dataclass
class Connectors:
    erp: ERPConnector
    wms: WMSConnector
    tms: TMSConnector
    supplier: SupplierPortalConnector
    demand: DemandPlanningConnector

    @classmethod
    def for_world(cls, world: World) -> "Connectors":
        return cls(
            erp=ERPConnector(world),
            wms=WMSConnector(world),
            tms=TMSConnector(world),
            supplier=SupplierPortalConnector(world),
            demand=DemandPlanningConnector(world),
        )


def assemble_context(conn: Connectors, sku: str, day: int, horizon: int = 30) -> dict[str, Any]:
    """Gom dữ liệu đa hệ thống thành 1 context snapshot cho agent graph."""
    return {
        "day": day,
        "sku": sku,
        "inventory": conn.erp.get_inventory(sku),
        "stock_by_location": conn.wms.get_stock_by_location(sku),
        "open_orders": conn.erp.get_open_orders(sku),
        "inbound": conn.supplier.get_inbound_pos(sku, by_day=day + horizon),
        "forecast": conn.demand.get_forecast(sku, horizon_days=horizon),
        "primary_supplier": conn.supplier.get_primary_status(sku),
        "alt_suppliers": conn.supplier.get_supplier_options(sku),
        "transport_options": conn.tms.get_transport_options(),
        "constraints": conn.erp.get_constraints(),
    }


__all__ = [
    "Connectors",
    "assemble_context",
    "ERPConnector",
    "WMSConnector",
    "TMSConnector",
    "SupplierPortalConnector",
    "DemandPlanningConnector",
]
