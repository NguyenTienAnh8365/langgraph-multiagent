"""Engine mô phỏng: clock + tiến hóa world theo từng ngày + áp sự kiện/quyết định.

World.step() = 1 ngày trôi qua:
  1. PO đang về mà tới ETA -> nhập kho (+units)
  2. Tồn kho hao theo nhu cầu ngày (có nhân hệ số xu hướng)
  3. Trả về các sự kiện gián đoạn được lên lịch cho ngày đó

Control tower gọi step() mỗi ngày; khi có sự kiện thì chạy agent graph, rồi
(tùy chọn) áp quyết định bằng schedule_inbound() -> tạo PO bổ sung sẽ về sau.
"""

from __future__ import annotations

from .models import DisruptionEvent, PurchaseOrder, WorldState


class World:
    def __init__(self, state: WorldState, events: list[DisruptionEvent] | None = None):
        self.state = state
        self._events = sorted(events or [], key=lambda e: e.day)
        self._po_counter = 0  # đánh số riêng cho PO tự đặt (PO-AUTO-00n)

    # ------------------------------------------------------------------ clock
    def step(self) -> list[DisruptionEvent]:
        """Tiến 1 ngày. Trả về sự kiện gián đoạn phát sinh trong ngày."""
        s = self.state
        s.day += 1
        day = s.day

        # 1. Nhập các PO tới ETA
        for po in s.purchase_orders:
            if po.status == "in_transit" and po.eta_day <= day:
                inv = s.inventory.get(po.sku)
                if inv is not None:
                    inv.on_hand_units += po.units
                po.status = "arrived"
                tag = " (expedite)" if po.expedited else ""
                s.log.append(
                    f"D{day}: PO {po.po_id} về kho +{po.units} {po.sku}{tag}"
                )

        # 2. Hao tồn theo nhu cầu ngày
        for sku, inv in s.inventory.items():
            consumed = min(inv.on_hand_units, round(inv.daily_demand_eff()))
            inv.on_hand_units -= consumed

        # 3. Sự kiện gián đoạn đến hạn
        due = [e for e in self._events if e.day == day]
        for ev in due:
            self.apply_event(ev)
        return due

    # ------------------------------------------------------------------ events
    def apply_event(self, ev: DisruptionEvent) -> None:
        s = self.state
        s.log.append(f"D{s.day}: ⚠ EVENT [{ev.kind}] {ev.description}")

        if ev.kind in ("supplier_delay", "transport_disruption"):
            sup_id = ev.payload.get("supplier_id")
            delay = int(ev.payload.get("delay_days", 0))
            for sup in s.suppliers:
                if sup.supplier_id == sup_id:
                    sup.status = "delayed"
                    sup.delay_days += delay
            # Đẩy ETA các PO đang về của NCC này
            for po in s.purchase_orders:
                if po.supplier_id == sup_id and po.status == "in_transit":
                    po.eta_day += delay

        elif ev.kind == "demand_spike":
            sku = ev.payload.get("sku")
            bump = float(ev.payload.get("trend_bump_pct", 0))
            inv = s.inventory.get(sku)
            if inv is not None:
                inv.demand_trend_pct += bump

    def pending_events(self, day: int) -> list[DisruptionEvent]:
        return [e for e in self._events if e.day == day]

    # -------------------------------------------------------------- decisions
    def schedule_inbound(
        self,
        *,
        supplier_id: str,
        sku: str,
        units: int,
        lead_time_days: int,
        expedited: bool = False,
    ) -> PurchaseOrder:
        """Đặt 1 PO bổ sung (mô phỏng việc 'hành động' của hệ thống)."""
        self._po_counter += 1
        po = PurchaseOrder(
            po_id=f"PO-AUTO-{self._po_counter:03d}",
            supplier_id=supplier_id,
            sku=sku,
            units=units,
            ordered_day=self.state.day,
            eta_day=self.state.day + lead_time_days,
            status="in_transit",
            expedited=expedited,
        )
        self.state.purchase_orders.append(po)
        self.state.log.append(
            f"D{self.state.day}: ▶ ĐẶT {po.po_id} {units} {sku} từ {supplier_id} "
            f"(về D{po.eta_day}{', expedite' if expedited else ''})"
        )
        return po
