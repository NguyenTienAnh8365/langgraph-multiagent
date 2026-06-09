"""Mô hình dữ liệu của world (pydantic v2).

Đây là 'sự thật' của chuỗi cung ứng mà connector sẽ đọc ra. Khi chuyển sang
hệ thật, các connector trỏ vào SAP/WMS/TMS thay vì world này — model có thể giữ
nguyên làm DTO.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

EventKind = Literal[
    "supplier_delay",
    "demand_spike",
    "transport_disruption",
    "inventory_shortage",
    "mixed",
]


class InventoryItem(BaseModel):
    sku: str
    description: str
    on_hand_units: int
    safety_stock_units: int
    avg_daily_demand_units: int
    demand_trend_pct: float = 0.0  # +30 nghĩa là nhu cầu cao hơn baseline 30%

    def daily_demand_eff(self) -> float:
        return self.avg_daily_demand_units * (1 + self.demand_trend_pct / 100.0)


class CustomerOrder(BaseModel):
    order_id: str
    customer: str
    sku: str
    units: int
    sla_days: int
    placed_day: int = 0
    critical: bool = False
    fulfilled: bool = False


class Supplier(BaseModel):
    supplier_id: str
    name: str
    sku: str
    lead_time_days: int
    unit_cost_premium_pct: float = 0.0  # so với NCC chính
    capacity_units: int = 0
    is_primary: bool = False
    status: str = "normal"  # normal | delayed
    delay_days: int = 0


class PurchaseOrder(BaseModel):
    po_id: str
    supplier_id: str
    sku: str
    units: int
    ordered_day: int
    eta_day: int
    status: str = "in_transit"  # in_transit | arrived | cancelled
    expedited: bool = False


class TransportOption(BaseModel):
    mode: str
    transit_days: int
    cost_index: float  # 1.0 = baseline (sea)


class DisruptionEvent(BaseModel):
    event_id: str
    day: int
    kind: EventKind
    description: str
    payload: dict[str, Any] = Field(default_factory=dict)


class WorldState(BaseModel):
    day: int = 0
    inventory: dict[str, InventoryItem] = Field(default_factory=dict)
    orders: list[CustomerOrder] = Field(default_factory=list)
    suppliers: list[Supplier] = Field(default_factory=list)
    purchase_orders: list[PurchaseOrder] = Field(default_factory=list)
    transport_options: list[TransportOption] = Field(default_factory=list)

    # Ràng buộc kinh doanh
    budget_premium_pct: float = 15.0  # chi phí phát sinh tối đa
    critical_sla_days: int = 14

    log: list[str] = Field(default_factory=list)

    # --- tiện ích truy vấn ---
    def primary_supplier(self, sku: str) -> Supplier | None:
        for s in self.suppliers:
            if s.sku == sku and s.is_primary:
                return s
        return None

    def alt_suppliers(self, sku: str) -> list[Supplier]:
        return [s for s in self.suppliers if s.sku == sku and not s.is_primary]

    def open_orders(self, sku: str) -> list[CustomerOrder]:
        return [o for o in self.orders if o.sku == sku and not o.fulfilled]

    def inbound_units(self, sku: str, by_day: int) -> int:
        """Tổng units PO đang về sẽ đến trước/đúng ngày by_day."""
        return sum(
            po.units
            for po in self.purchase_orders
            if po.sku == sku and po.status == "in_transit" and po.eta_day <= by_day
        )
