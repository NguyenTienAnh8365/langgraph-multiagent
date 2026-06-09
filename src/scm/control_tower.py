"""Control Tower — vòng lặp điều phối liên tục.

Mỗi ngày: world.step(). Khi có sự kiện gián đoạn -> gom context từ connector ->
chạy agent graph -> kiểm tra validation -> (tùy chọn) áp quyết định lên world
(mô phỏng 'hành động'), có cổng phê duyệt HITL khi vượt ngân sách/thủng safety.
"""

from __future__ import annotations

from typing import Any, Dict, List

from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from .config import SimConfig
from .connectors import Connectors, assemble_context
from .llm import LLMClient
from .world import World
from .world.seed import SKU as DEFAULT_SKU

console = Console(legacy_windows=False)


def _empty_state(day: int, event: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "day": day, "event": event, "context": ctx,
        "event_type": "", "severity": "", "activated_agents": [], "agent_trace": [],
        "demand_analysis": {}, "inventory_analysis": {}, "supplier_analysis": {},
        "logistics_analysis": {}, "aggregated": {}, "risk_assessment": {},
        "action_plan": "", "decisions": [], "validation_result": {}, "final_plan": "",
        "retry_count": 0, "max_retries": 2,
    }


def _sku_for_event(world: World, event: Dict[str, Any]) -> str:
    payload = event.get("payload") or {}
    sku = payload.get("sku")
    if sku in world.state.inventory:
        return sku

    supplier_id = payload.get("supplier_id")
    if supplier_id:
        for supplier in world.state.suppliers:
            if supplier.supplier_id == supplier_id:
                return supplier.sku

    return DEFAULT_SKU


def _portfolio_line(world: World) -> str:
    rows = []
    below_safety = 0
    for sku, inv in world.state.inventory.items():
        daily = max(inv.daily_demand_eff(), 1.0)
        cover = inv.on_hand_units / daily
        rows.append((cover, sku, inv.on_hand_units, inv.safety_stock_units))
        if inv.on_hand_units < inv.safety_stock_units:
            below_safety += 1

    hot = sorted(rows)[:3]
    hot_txt = ", ".join(
        f"{sku}:{cover:.1f}d/{on_hand}u" for cover, sku, on_hand, _ in hot
    )
    return f"portfolio={len(rows)} SKU · below_safety={below_safety} · thấp nhất: {hot_txt}"


def _inv_line(world: World, sku: str) -> str:
    inv = world.state.inventory[sku]
    flag = "🔴" if inv.on_hand_units < inv.safety_stock_units else "🟢"
    return (
        f"{flag} {sku} tồn={inv.on_hand_units:>5} "
        f"(safety {inv.safety_stock_units}) · nhu cầu/ngày≈{inv.daily_demand_eff():.0f}"
    )


def _apply_decisions(world: World, decisions: List[Dict[str, Any]], approved: bool) -> None:
    for d in decisions:
        world.schedule_inbound(
            supplier_id=d["supplier_id"], sku=d["sku"], units=d["units"],
            lead_time_days=d["lead_time_days"], expedited=d["expedited"],
        )


async def run_control_tower(world: World, graph, sim: SimConfig, llm: LLMClient) -> None:
    conn = Connectors.for_world(world)
    console.rule(f"[bold]CONTROL TOWER  ·  LLM={llm.mode}  ·  agent={sim.agent_mode}  ·  horizon={sim.horizon_days}d  ·  auto_apply={sim.auto_apply}[/bold]")

    for _ in range(sim.horizon_days):
        events = world.step()
        day = world.state.day
        console.print(f"[dim]D{day:>2}[/dim]  {_portfolio_line(world)}")

        if not events:
            continue

        for ev in events:
            event = ev.model_dump()
            sku = _sku_for_event(world, event)
            console.print(Panel.fit(
                f"[yellow]⚠ {ev.kind}[/yellow] — {ev.description}\n{_inv_line(world, sku)}",
                title=f"Day {day} · {sku} · sự kiện",
                border_style="yellow",
            ))

            ctx = assemble_context(conn, sku, day)
            result = await graph.ainvoke(_empty_state(day, event, ctx))
            _render_result(result)

            v = result["validation_result"]
            decisions = result["decisions"]
            if not decisions:
                continue
            if not v["valid"]:
                console.print("[red]⛔ Không áp quyết định (kế hoạch chưa đạt ràng buộc cứng).[/red]\n")
                continue
            if v["requires_approval"]:
                if sim.auto_apply:
                    console.print("[magenta][HITL] tự phê duyệt (mô phỏng) các điểm cần duyệt:[/magenta]")
                    for r in v["requires_approval"]:
                        console.print(f"     • {r}")
                    _apply_decisions(world, decisions, approved=True)
                else:
                    console.print("[yellow]⏸ Giữ chờ người duyệt (auto_apply=off).[/yellow]\n")
                    continue
            else:
                _apply_decisions(world, decisions, approved=True)
            console.print()

    console.rule("[bold]KẾT THÚC[/bold]")
    _render_world_log(world)


def _render_result(result: Dict[str, Any]) -> None:
    sev = result["severity"]
    risk = result["risk_assessment"]
    color = {"critical": "red", "high": "red", "medium": "yellow", "low": "green"}.get(sev, "white")

    t = Table(show_header=True, header_style="bold", box=None, padding=(0, 1))
    t.add_column("Agent"); t.add_column("Kết quả")
    inv = result["inventory_analysis"]
    t.add_row("Inventory", f"cover {inv['days_of_cover']}d · stockout sau {inv['stockout_in_days']}d · thiếu khẩn {inv['urgent_shortage_units']} đv")
    sup = result["supplier_analysis"]
    srcs = ", ".join(f"{s['supplier_id']}×{s['units']}" for s in sup["recommended_sourcing"]) or "—"
    t.add_row("Supplier", f"{sup['primary_impact']} → nguồn: {srcs}")
    lg = result["logistics_analysis"]
    t.add_row("Logistics", f"{lg['recommended_mode']} · expedite {lg['expedite_units']} đv · transit {lg['est_transit_days']}d")
    t.add_row("Risk", f"[{color}]{sev.upper()}[/{color}] · " + "; ".join(risk["key_risks"]))

    console.print(t)
    _render_tool_calls(result)
    console.print(Panel(result["final_plan"], title="Action Plan", border_style=color))
    v = result["validation_result"]
    console.print(f"Validator: valid={v['valid']} · {v['recommendation']}")


def _render_tool_calls(result: Dict[str, Any]) -> None:
    """In các tool mà specialist agent đã tự gọi (chỉ có ở agent_mode=tool_calling)."""
    rows = []
    for role in ("demand", "inventory", "supplier", "logistics"):
        trace = result.get(f"{role}_analysis", {}).get("tool_trace")
        if trace:
            names = ", ".join(c["tool"] for c in trace)
            rows.append((role, names))
    if not rows:
        return
    console.print("[cyan]🔧 Tool calls (agent tự gọi):[/cyan]")
    for role, names in rows:
        console.print(f"     [bold]{role:<10}[/bold] → {names}")


def _render_world_log(world: World) -> None:
    t = Table(title="Nhật ký world", show_header=False, box=None)
    for line in world.state.log:
        t.add_row(line)
    console.print(t)
