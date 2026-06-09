"""Tool cho conversational agent (Supply Chain Control Tower).

Agent TỰ quyết gọi tool nào: đọc dữ liệu, phân tích rủi ro, đề xuất phương án,
mô phỏng what-if, hay THỰC THI đặt PO. Mọi con số tính bằng engine deterministic
(compute_signals / choose_sourcing / choose_logistics) — agent không bịa số.
"""

from __future__ import annotations

from typing import Any, Dict, List

from langchain_core.tools import StructuredTool

from .agents.nodes import choose_logistics, choose_sourcing, compute_signals
from .connectors import Connectors, assemble_context
from .tools import build_tools
from .world import World
from .world.models import DisruptionEvent


def build_agent_tools(world: World) -> List[StructuredTool]:
    conn = Connectors.for_world(world)
    read = build_tools(conn)

    def _transit(ctx: Dict[str, Any]):
        t = ctx["transport_options"]
        air = min(t, key=lambda x: x["transit_days"])["transit_days"]
        sea = min(t, key=lambda x: x["cost_index"])["transit_days"]
        return air, sea

    # --------------------------------------------------- phân tích
    def assess_sku(sku: str) -> dict:
        """Đánh giá rủi ro tồn kho 1 SKU tại thời điểm hiện tại: days_of_cover,
        stockout_in_days, urgent_shortage (thiếu khẩn theo SLA khách trọng yếu),
        below_safety_stock. Dùng để trả lời 'SKU X có rủi ro không'."""
        return compute_signals(assemble_context(conn, sku, world.state.day))

    def propose_replenishment(sku: str) -> dict:
        """Đề xuất phương án bổ sung cho 1 SKU (chọn NCC + vận tải + kiểm ràng buộc).
        KHÔNG đặt hàng. Trả về proposed_orders, valid, violations, requires_approval
        (HITL khi premium vượt trần hoặc thủng safety). Gọi khi user muốn xử lý/ứng phó."""
        ctx = assemble_context(conn, sku, world.state.day)
        sig = compute_signals(ctx)
        sourcing = choose_sourcing(sig, ctx["alt_suppliers"])
        log = choose_logistics(sig, ctx)
        air, sea = _transit(ctx)
        budget = ctx["constraints"]["budget_premium_pct"]

        decisions: List[Dict[str, Any]] = []
        for i, s in enumerate(sourcing):
            expedite = log["expedited"] and i == 0
            eff = s["lead_time_days"] + (air if expedite else sea)
            decisions.append({
                "supplier_id": s["supplier_id"], "units": s["units"],
                "expedited": expedite, "eta_in_days": eff,
                "cost_premium_pct": s["cost_premium_pct"],
            })

        violations: List[str] = []
        approval: List[str] = []
        if sig["urgent_shortage"] > 0:
            covered = sum(d["units"] for d in decisions)
            if not decisions:
                violations.append("thiếu khẩn nhưng không có nguồn thay thế khả dụng")
            elif covered < sig["urgent_shortage"]:
                violations.append(f"chưa phủ đủ phần khẩn ({covered}/{sig['urgent_shortage']} đv)")
            if decisions and not any(d["eta_in_days"] <= sig["critical_sla_days"] for d in decisions):
                violations.append("không phương án nào về kịp SLA khách trọng yếu")
        if decisions:
            tot = sum(d["units"] for d in decisions) or 1
            wavg = sum(d["units"] * d["cost_premium_pct"] for d in decisions) / tot
            if wavg > budget:
                approval.append(f"premium bình quân ~{wavg:.0f}% > trần {budget:.0f}% — cần duyệt")
        if sig["below_safety_stock"] and decisions:
            approval.append("chấp nhận thủng safety stock tạm thời — không tránh được trong cửa sổ lead-time")

        return {
            "sku": sku, "urgent_shortage": sig["urgent_shortage"],
            "below_safety_stock": sig["below_safety_stock"],
            "critical_sla_days": sig["critical_sla_days"],
            "recommended_mode": log["recommended_mode"],
            "proposed_orders": decisions,
            "valid": len(violations) == 0,
            "violations": violations,
            "requires_approval": approval,
        }

    def place_purchase_order(sku: str, supplier_id: str, units: int,
                             expedited: bool = False) -> dict:
        """THỰC THI: đặt 1 PO bổ sung thật (mô phỏng hành động). CHỈ gọi SAU KHI
        user đã đồng ý rõ ràng. Trả về po_id + ngày dự kiến về (eta_day)."""
        sup = next((s for s in world.state.suppliers
                    if s.supplier_id == supplier_id and s.sku == sku), None)
        if sup is None:
            return {"error": f"Không tìm thấy NCC {supplier_id} cho {sku}"}
        ctx = assemble_context(conn, sku, world.state.day)
        air, sea = _transit(ctx)
        eff = sup.lead_time_days + (air if expedited else sea)
        po = world.schedule_inbound(supplier_id=supplier_id, sku=sku, units=units,
                                    lead_time_days=eff, expedited=expedited)
        return {"po_id": po.po_id, "sku": sku, "supplier_id": supplier_id,
                "units": units, "eta_day": po.eta_day, "expedited": expedited}

    # --------------------------------------------------- portfolio / what-if
    def rank_portfolio_risk() -> list:
        """Xếp hạng TOÀN BỘ SKU theo rủi ro (stockout sớm + thiếu khẩn). Dùng để
        trả lời 'SKU nào rủi ro cao nhất'."""
        rows = []
        for sku in world.state.inventory:
            sg = compute_signals(assemble_context(conn, sku, world.state.day))
            rows.append({"sku": sku, "days_of_cover": sg["days_of_cover"],
                         "stockout_in_days": sg["stockout_in_days"],
                         "below_safety_stock": sg["below_safety_stock"],
                         "urgent_shortage": sg["urgent_shortage"]})
        rows.sort(key=lambda r: (r["stockout_in_days"], -r["urgent_shortage"]))
        return rows

    def list_suppliers_over_budget() -> list:
        """Liệt kê NCC có premium VƯỢT trần ngân sách (dùng sẽ cần phê duyệt HITL)."""
        budget = world.state.budget_premium_pct
        return [{"supplier_id": s.supplier_id, "sku": s.sku,
                 "premium_pct": s.unit_cost_premium_pct, "lead_time_days": s.lead_time_days}
                for s in world.state.suppliers if s.unit_cost_premium_pct > budget]

    def portfolio_overview() -> list:
        """Tồn kho hiện tại toàn bộ SKU (on_hand, safety, cover, dưới safety?)."""
        out = []
        for sku, inv in world.state.inventory.items():
            daily = max(inv.daily_demand_eff(), 1.0)
            out.append({"sku": sku, "on_hand": inv.on_hand_units,
                        "safety": inv.safety_stock_units,
                        "cover_days": round(inv.on_hand_units / daily, 1),
                        "below_safety": inv.on_hand_units < inv.safety_stock_units})
        return out

    def simulate_disruption(sku: str, supplier_id: str = "", delay_days: int = 0,
                            demand_spike_pct: float = 0.0) -> dict:
        """Mô phỏng WHAT-IF lên thế giới (mutating): NCC trễ (supplier_id+delay_days)
        hoặc nhu cầu tăng (demand_spike_pct). Trả về tình trạng SKU sau khi áp."""
        if delay_days and supplier_id:
            world.apply_event(DisruptionEvent(event_id="WHATIF", day=world.state.day,
                              kind="supplier_delay", description="what-if",
                              payload={"supplier_id": supplier_id, "delay_days": delay_days}))
        if demand_spike_pct:
            world.apply_event(DisruptionEvent(event_id="WHATIF", day=world.state.day,
                              kind="demand_spike", description="what-if",
                              payload={"sku": sku, "trend_bump_pct": demand_spike_pct}))
        sig = compute_signals(assemble_context(conn, sku, world.state.day))
        return {"applied": True, "day": world.state.day, **sig}

    def advance_time(days: int = 1) -> dict:
        """Tua thời gian N ngày (hàng về theo PO, tồn hao theo nhu cầu)."""
        for _ in range(max(1, days)):
            world.step()
        return {"day": world.state.day, "recent_log": world.state.log[-8:]}

    keep_read = ["get_inventory", "get_open_orders", "get_supplier_options",
                 "get_primary_supplier_status", "get_transport_options"]
    tools: List[StructuredTool] = [read[k] for k in keep_read if k in read]
    tools += [StructuredTool.from_function(f) for f in (
        assess_sku, propose_replenishment, place_purchase_order,
        rank_portfolio_risk, list_suppliers_over_budget, portfolio_overview,
        simulate_disruption, advance_time,
    )]
    return tools
