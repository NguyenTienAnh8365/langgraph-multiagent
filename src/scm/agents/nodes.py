"""LangGraph nodes cho control tower.

Thiết kế: SỐ LIỆU tính bằng Python (deterministic, đáng tin); LLM chỉ viết
diễn giải/kế hoạch. Specialist chạy song song nên mỗi node tự tính 'signals' từ
context dùng chung (parallel-safe), không phụ thuộc output node song song khác.
"""

from __future__ import annotations

import math
import operator
from typing import Annotated, Any, Dict, List, TypedDict

from ..llm import LLMClient
from ..tools import tools_for_role
from . import prompts


# ============================================================ State
class SCState(TypedDict):
    # input
    day: int
    event: Dict[str, Any]
    context: Dict[str, Any]

    # orchestration
    event_type: str
    severity: str
    activated_agents: List[str]
    agent_trace: Annotated[List[Dict[str, Any]], operator.add]

    # specialists
    demand_analysis: Dict[str, Any]
    inventory_analysis: Dict[str, Any]
    supplier_analysis: Dict[str, Any]
    logistics_analysis: Dict[str, Any]

    # synthesis
    aggregated: Dict[str, Any]
    risk_assessment: Dict[str, Any]
    action_plan: str
    decisions: List[Dict[str, Any]]
    validation_result: Dict[str, Any]
    final_plan: str
    retry_count: int
    max_retries: int


# ============================================================ Deterministic core
def compute_signals(ctx: Dict[str, Any]) -> Dict[str, Any]:
    """Mọi con số phái sinh dùng chung cho các specialist."""
    inv = ctx["inventory"]
    on_hand = inv["on_hand_units"]
    safety = inv["safety_stock_units"]
    daily = max(inv["daily_demand_eff"], 1.0)

    open_orders = ctx["open_orders"]
    
    open_units = sum(o["units"] for o in open_orders)
    inbound_30d = ctx["inbound"]["total_units"]

    constraints = ctx["constraints"]
    critical_orders = [o for o in open_orders if o["critical"]]
    critical_units = sum(o["units"] for o in critical_orders)
    min_critical_sla = min(
        (o["sla_days"] for o in critical_orders),
        default=constraints["critical_sla_days"],
    )

    # inbound đến KỊP hạn SLA của khách trọng yếu (timing, không chỉ tổng lượng)
    deadline_day = ctx["day"] + min_critical_sla
    inbound_by_deadline = sum(
        p["units"] for p in ctx["inbound"]["pos"] if p["eta_day"] <= deadline_day
    )

    days_of_cover = on_hand / daily
    stockout_in_days = int(on_hand // daily)
    days_to_safety = max(0, int((on_hand - safety) // daily))

    # Thiếu tổng (30d) vs thiếu KHẨN cho đơn trọng yếu (theo SLA)
    shortage_30d = max(0, open_units - (on_hand + inbound_30d))
    available_for_critical = max(0.0, on_hand - daily * min_critical_sla) + inbound_by_deadline
    urgent_shortage = max(0, math.ceil(critical_units - available_for_critical))

    return {
        "on_hand": on_hand,
        "safety": safety,
        "daily_eff": round(daily, 1),
        "open_units": open_units,
        "inbound_30d": inbound_30d,
        "days_of_cover": round(days_of_cover, 1),
        "stockout_in_days": stockout_in_days,
        "days_to_safety": days_to_safety,
        "below_safety_stock": days_to_safety < min_critical_sla,
        "shortage_30d": shortage_30d,
        "critical_units": critical_units,
        "critical_sla_days": min_critical_sla,
        "urgent_shortage": urgent_shortage,
    }


def choose_sourcing(signals: Dict[str, Any], alts: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Phủ phần thiếu, ưu tiên lead-time ngắn rồi phí thấp."""
    need = max(signals["urgent_shortage"], signals["shortage_30d"])
    if need <= 0:
        return []
    ranked = sorted(alts, key=lambda s: (s["lead_time_days"], s["unit_cost_premium_pct"]))
    out: List[Dict[str, Any]] = []
    remaining = need
    for i, s in enumerate(ranked):
        if remaining <= 0:
            break
        take = min(remaining, s["capacity_units"])
        if take <= 0:
            continue
        out.append({
            "supplier_id": s["supplier_id"],
            "units": take,
            "lead_time_days": s["lead_time_days"],
            "cost_premium_pct": s["unit_cost_premium_pct"],
            "reason": "lead-time ngắn nhất cho phần khẩn" if i == 0 else "bổ sung công suất còn thiếu",
        })
        remaining -= take
    return out


def choose_logistics(signals: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
    transport = ctx["transport_options"]
    fastest = min(transport, key=lambda t: t["transit_days"])
    cheapest = min(transport, key=lambda t: t["cost_index"])
    alts = ctx["alt_suppliers"]
    fastest_lead = min((s["lead_time_days"] for s in alts), default=999)
    sla = signals["critical_sla_days"]

    need_expedite = signals["urgent_shortage"] > 0 and (fastest_lead + cheapest["transit_days"]) > sla
    mode = fastest if need_expedite else cheapest
    return {
        "recommended_mode": mode["mode"],
        "expedite_units": signals["urgent_shortage"] if need_expedite else 0,
        "est_transit_days": mode["transit_days"],
        "cost_index": mode["cost_index"],
        "sea_transit_days": cheapest["transit_days"],
        "air_transit_days": fastest["transit_days"],
        "expedited": need_expedite,
    }


# ============================================================ Analyzers (thuần)
# Tách phần TÍNH số liệu ra hàm thuần để cả 2 mode (deterministic & tool_calling)
# dùng chung -> số liệu luôn nhất quán, robust dù LLM gọi tool đúng/sai.
def analyze_demand(ctx: Dict[str, Any]) -> Dict[str, Any]:
    sig = compute_signals(ctx)
    f = ctx["forecast"]
    at_risk = [o["customer"] for o in ctx["open_orders"]
               if o["critical"] or sig["shortage_30d"] > 0]
    return {
        "type": "demand",
        "forecast_14d_units": f["forecast_14d_units"],
        "forecast_30d_units": f["forecast_30d_units"],
        "at_risk_orders": at_risk,
    }


def analyze_inventory(ctx: Dict[str, Any]) -> Dict[str, Any]:
    sig = compute_signals(ctx)
    return {
        "type": "inventory",
        "days_of_cover": sig["days_of_cover"],
        "stockout_in_days": sig["stockout_in_days"],
        "days_to_safety": sig["days_to_safety"],
        "urgent_shortage_units": sig["urgent_shortage"],
        "shortage_30d_units": sig["shortage_30d"],
        "below_safety_stock": sig["below_safety_stock"],
    }


def analyze_supplier(ctx: Dict[str, Any]) -> Dict[str, Any]:
    sig = compute_signals(ctx)
    sourcing = choose_sourcing(sig, ctx["alt_suppliers"])
    primary = ctx["primary_supplier"]
    return {
        "type": "supplier",
        "primary_impact": f"{primary.get('name')} {primary.get('status')} (+{primary.get('delay_days')}d)",
        "recommended_sourcing": sourcing,
    }


def analyze_logistics(ctx: Dict[str, Any]) -> Dict[str, Any]:
    sig = compute_signals(ctx)
    log = choose_logistics(sig, ctx)
    log["type"] = "logistics"
    return log


_ANALYZERS = {
    "demand": analyze_demand,
    "inventory": analyze_inventory,
    "supplier": analyze_supplier,
    "logistics": analyze_logistics,
}

_COT_MARKERS = ("thinking process", "analyze the request", "drafting the content",
                "check constraints", "let's", "i need to")


def clean_plan(text: str, draft: str) -> str:
    """Reasoning model (Qwen) hay rò chuỗi suy nghĩ vào output. Nếu phát hiện
    nhiễm CoT hoặc không bắt đầu bằng '1.', dùng bản draft sạch (quyết định đã
    do agent ở trên chốt nên draft là chuẩn)."""
    t = (text or "").strip()
    low = t.lower()
    if not t or any(m in low for m in _COT_MARKERS) or not t.lstrip().startswith("1"):
        return draft
    return t
_NOTE_PROMPTS = {
    "demand": prompts.DEMAND_NOTE,
    "inventory": prompts.INVENTORY_NOTE,
    "supplier": prompts.SUPPLIER_NOTE,
    "logistics": prompts.LOGISTICS_NOTE,
}


# ============================================================ Node factory
def build_nodes(llm: LLMClient, agent_mode: str = "deterministic",
                all_tools: Dict[str, Any] | None = None,
                react_agents: Dict[str, Any] | None = None) -> Dict[str, Any]:
    """Trả về dict node functions (closure giữ llm/tools/agents).

    agent_mode='deterministic': specialist tính bằng Python + LLM viết note.
    agent_mode='tool_calling'  : specialist TỰ gọi tool (mock/vLLM); số liệu vẫn
                                 chốt bằng analyzer để graph robust.
    agent_mode='react'         : specialist = create_react_agent — số liệu do
                                 MODEL quyết (structured output); fallback analyzer
                                 nếu thiếu agent (vd mock) hoặc parse lỗi.
    """

    async def orchestrator(state: SCState) -> Dict[str, Any]:
        sig = compute_signals(state["context"])
        if sig["urgent_shortage"] > 0 and sig["below_safety_stock"]:
            severity = "critical"
        elif sig["shortage_30d"] > 0 or sig["below_safety_stock"]:
            severity = "high"
        elif sig["days_of_cover"] < sig["critical_sla_days"]:
            severity = "medium"
        else:
            severity = "low"
        return {
            "event_type": state["event"].get("kind", "mixed"),
            "severity": severity,
            "activated_agents": ["demand", "inventory", "supplier", "logistics"],
            "agent_trace": [{"agent": "orchestrator", "severity": severity}],
        }

    def _note_user(data: Dict[str, Any]) -> str:
        return str({k: v for k, v in data.items() if k not in ("notes", "tool_trace")})

    def make_deterministic(role: str):
        analyzer = _ANALYZERS[role]
        note_prompt = _NOTE_PROMPTS[role]

        async def node(state: SCState) -> Dict[str, Any]:
            data = analyzer(state["context"])
            data["notes"] = await llm.think(role=role, system=note_prompt, user=_note_user(data))
            return {f"{role}_analysis": data, "agent_trace": [{"agent": role, "output": data}]}

        return node

    def make_tool_calling(role: str):
        analyzer = _ANALYZERS[role]
        role_tools = tools_for_role(all_tools or {}, role)

        async def node(state: SCState) -> Dict[str, Any]:
            ctx = state["context"]
            params = {"sku": ctx["sku"], "day": ctx["day"]}
            user = (f"Phân tích vai trò '{role}' cho {ctx['sku']} tại ngày {ctx['day']}. "
                    f"Dùng tool để lấy dữ liệu cần thiết rồi nêu nhận định ngắn.")
            res = await llm.run_agent(role=role, system=prompts.TOOL_SYSTEM[role],
                                      user=user, tools=role_tools, params=params)
            data = analyzer(ctx)  # số liệu chốt bằng Python (robust)
            data["notes"] = res.final_text or "(agent đã thu thập dữ liệu qua tools)"
            data["tool_trace"] = [{"tool": c.tool, "args": c.args} for c in res.tool_calls]
            return {
                f"{role}_analysis": data,
                "agent_trace": [{"agent": role, "tools": [c.tool for c in res.tool_calls]}],
            }

        return node

    def make_react(role: str):
        agent = (react_agents or {}).get(role)
        analyzer = _ANALYZERS[role]

        async def node(state: SCState) -> Dict[str, Any]:
            ctx = state["context"]
            if agent is None:  # vd chạy mock -> fallback deterministic, không crash
                data = analyzer(ctx)
                data["notes"] = "(react agent N/A — fallback deterministic)"
                return {f"{role}_analysis": data, "agent_trace": [{"agent": role, "output": data}]}

            user = (f"Phân tích vai trò '{role}' cho SKU {ctx['sku']} tại ngày {ctx['day']}. "
                    f"Dùng các tool được cấp để lấy dữ liệu cần thiết rồi đưa kết luận.")
            result = await agent.ainvoke({"messages": [("user", user)]})
            sr = result.get("structured_response")
            data = sr.model_dump() if sr is not None else analyzer(ctx)
            data["type"] = role
            tools_used = [tc["name"] for m in result.get("messages", [])
                          for tc in (getattr(m, "tool_calls", None) or [])]
            data["tool_trace"] = [{"tool": t} for t in tools_used]
            return {f"{role}_analysis": data,
                    "agent_trace": [{"agent": role, "tools": tools_used}]}

        return node

    _make = {
        "tool_calling": make_tool_calling,
        "react": make_react,
    }.get(agent_mode, make_deterministic)
    demand = _make("demand")
    inventory = _make("inventory")
    supplier = _make("supplier")
    logistics = _make("logistics")

    def aggregate(state: SCState) -> Dict[str, Any]:
        agg = {
            "demand": state.get("demand_analysis", {}),
            "inventory": state.get("inventory_analysis", {}),
            "supplier": state.get("supplier_analysis", {}),
            "logistics": state.get("logistics_analysis", {}),
        }
        return {"aggregated": agg, "agent_trace": [{"agent": "aggregate", "output": list(agg.keys())}]}

    async def risk(state: SCState) -> Dict[str, Any]:
        sig = compute_signals(state["context"])
        inv = state["aggregated"]["inventory"]
        key_risks, tradeoffs = [], []
        if inv["below_safety_stock"]:
            key_risks.append("Thủng safety stock trước khi hàng bổ sung về")
        if inv["urgent_shortage_units"] > 0:
            key_risks.append(f"Thiếu {inv['urgent_shortage_units']} đơn vị cho đơn trọng yếu theo SLA")
            tradeoffs.append("Tốc độ (air, NCC đắt) vs chi phí (budget premium)")
        overall = state["severity"]  # đã tính ở orchestrator
        note = await llm.think(role="risk", system=prompts.RISK_NOTE,
                               user=f"risk={overall} risks={len(key_risks)}")
        data = {
            "type": "risk",
            "overall_risk": overall,
            "key_risks": key_risks or ["Không có rủi ro nghiêm trọng"],
            "tradeoffs": tradeoffs or ["—"],
            "recommendation_priority": ["Bảo vệ SLA khách trọng yếu", "Tối thiểu hóa chi phí phát sinh"],
            "notes": note,
        }
        return {"risk_assessment": data, "agent_trace": [{"agent": "risk", "output": data}]}

    async def planner(state: SCState) -> Dict[str, Any]:
        ctx = state["context"]
        sig = compute_signals(ctx)
        sourcing = state["aggregated"]["supplier"].get("recommended_sourcing", [])
        log = state["aggregated"].get("logistics", {})
        prev_validation = state.get("validation_result") or {}
        retry_count = int(state.get("retry_count", 0))
        repairing = bool(prev_validation and not prev_validation.get("valid", True))
        next_retry_count = retry_count + 1 if repairing else retry_count

        # Transit days suy từ ctx (robust, không phụ thuộc shape output của agent)
        transport = ctx["transport_options"]
        air_transit = min(transport, key=lambda t: t["transit_days"])["transit_days"]
        sea_transit = min(transport, key=lambda t: t["cost_index"])["transit_days"]
        expedited = bool(log.get("expedited"))
        mode_name = log.get("recommended_mode", "Air (cấp tốc)")

        if repairing:
            # Retry path: ưu tiên phủ phần khẩn bằng tất cả nguồn có thể về kịp SLA.
            need = max(sig["urgent_shortage"], sig["shortage_30d"])
            urgent_need = sig["urgent_shortage"]
            deadline = sig["critical_sla_days"]
            alts = ctx["alt_suppliers"]
            feasible = [
                s for s in alts
                if int(s.get("lead_time_days", 999)) + air_transit <= deadline
            ]
            late = [s for s in alts if s not in feasible]

            repaired: List[Dict[str, Any]] = []
            remaining = need
            urgent_remaining = urgent_need
            for s in sorted(feasible, key=lambda x: (x["unit_cost_premium_pct"], x["lead_time_days"])):
                if remaining <= 0:
                    break
                take = min(remaining, int(s["capacity_units"]))
                if take <= 0:
                    continue
                repaired.append({
                    "supplier_id": s["supplier_id"],
                    "units": take,
                    "lead_time_days": s["lead_time_days"],
                    "cost_premium_pct": s["unit_cost_premium_pct"],
                    "reason": "retry: phủ phần khẩn bằng nguồn về kịp SLA",
                    "force_expedite": urgent_remaining > 0,
                })
                remaining -= take
                urgent_remaining = max(0, urgent_remaining - take)

            for s in sorted(late, key=lambda x: (x["lead_time_days"], x["unit_cost_premium_pct"])):
                if remaining <= 0:
                    break
                take = min(remaining, int(s["capacity_units"]))
                if take <= 0:
                    continue
                repaired.append({
                    "supplier_id": s["supplier_id"],
                    "units": take,
                    "lead_time_days": s["lead_time_days"],
                    "cost_premium_pct": s["unit_cost_premium_pct"],
                    "reason": "retry: best-effort vì nguồn còn lại không kịp SLA",
                    "force_expedite": urgent_remaining > 0,
                })
                remaining -= take
                urgent_remaining = max(0, urgent_remaining - take)

            sourcing = repaired
            expedited = True
            mode_name = min(transport, key=lambda t: t["transit_days"])["mode"]

        # Dựng decisions có cấu trúc (để áp lên world) + bản nháp kế hoạch
        decisions: List[Dict[str, Any]] = []
        lines: List[str] = []
        for i, s in enumerate(sourcing):
            expedite = bool(s.get("force_expedite", False)) or (expedited and i == 0)
            transit = air_transit if expedite else sea_transit
            lead = int(s.get("lead_time_days", 0))
            premium = float(s.get("cost_premium_pct", 0))
            eff_lead = lead + transit
            decisions.append({
                "supplier_id": s.get("supplier_id", "?"),
                "sku": ctx["sku"],
                "units": int(s.get("units", 0)),
                "lead_time_days": eff_lead,
                "expedited": expedite,
                "cost_premium_pct": premium,
            })
            mode = mode_name if expedite else "Sea (mặc định)"
            lines.append(
                f"{i+1}. Đặt {s.get('units', 0)} đv {ctx['sku']} từ {s.get('supplier_id', '?')} "
                f"(lead {lead}d) đi {mode} → về sau ~{eff_lead} ngày. "
                f"Phí phát sinh +{premium:.0f}%. Lý do: {s.get('reason', '')}."
            )
        if not decisions:
            lines.append("1. Không cần can thiệp nguồn cung — tồn kho/PO hiện đủ phủ đơn trong SLA.")

        draft = "KẾ HOẠCH HÀNH ĐỘNG:\n" + "\n".join(lines)
        if repairing:
            violations = "; ".join(prev_validation.get("violations", []))
            draft = f"TỰ SỬA KẾ HOẠCH LẦN {next_retry_count}: {violations}\n" + draft
        raw = await llm.think(role="planner", system=prompts.PLANNER_PROMPT, user=draft, expect="plan")
        plan = clean_plan(raw, draft)
        return {
            "action_plan": plan,
            "decisions": decisions,
            "retry_count": next_retry_count,
            "agent_trace": [{"agent": "planner", "output": {
                "decisions": decisions,
                "retry_count": next_retry_count,
            }}],
        }

    def validator(state: SCState) -> Dict[str, Any]:
        sig = compute_signals(state["context"])
        constraints = state["context"]["constraints"]
        decisions = state["decisions"]
        violations: List[str] = []
        requires_approval: List[str] = []

        # 1. SLA khách trọng yếu (HARD): phải có line về kịp hạn nếu khả thi
        if sig["urgent_shortage"] > 0:
            covered = sum(d["units"] for d in decisions)
            if covered < sig["urgent_shortage"]:
                violations.append(
                    f"Chưa phủ đủ phần khẩn ({covered}/{sig['urgent_shortage']} đv)")
            covered_in_time = sum(
                d["units"] for d in decisions
                if d["lead_time_days"] <= sig["critical_sla_days"]
            )
            if covered_in_time < sig["urgent_shortage"]:
                violations.append(
                    f"Chưa đủ hàng về kịp SLA khách trọng yếu "
                    f"({covered_in_time}/{sig['urgent_shortage']} đv)"
                )

        # 2. Ngân sách (SOFT -> cần duyệt): premium bình quân > trần
        if decisions:
            tot = sum(d["units"] for d in decisions) or 1
            wavg = sum(d["units"] * d["cost_premium_pct"] for d in decisions) / tot
            if wavg > constraints["budget_premium_pct"]:
                requires_approval.append(
                    f"Phí phát sinh bình quân ~{wavg:.0f}% vượt trần {constraints['budget_premium_pct']:.0f}% — cần duyệt")

        # 3. Min inventory (SOFT nếu không tránh được): vẫn thủng safety dù đã chọn nhanh nhất
        if sig["below_safety_stock"] and decisions:
            earliest = min((d["lead_time_days"] for d in decisions), default=999)
            requires_approval.append(
                f"Chấp nhận thủng safety stock tạm thời (~{min(earliest, sig['stockout_in_days'])} ngày) — không tránh được trong cửa sổ lead-time")

        valid = len(violations) == 0
        return {
            "validation_result": {
                "valid": valid,
                "violations": violations,
                "requires_approval": requires_approval,
                "recommendation": "Duyệt và thực thi" if valid and not requires_approval
                else ("Cần phê duyệt (HITL) trước khi thực thi" if valid else "Sửa kế hoạch"),
            },
            "agent_trace": [{"agent": "validator", "output": {"valid": valid}}],
        }

    def final(state: SCState) -> Dict[str, Any]:
        v = state["validation_result"]
        plan = state["action_plan"]
        if not v["valid"]:
            retries = state.get("retry_count", 0)
            plan = (
                f"⛔ KẾ HOẠCH CHƯA ĐẠT sau {retries} lần tự sửa:\n"
                + "\n".join(v["violations"])
                + "\n\n--- Bản nháp cuối ---\n"
                + plan
            )
        return {"final_plan": plan, "agent_trace": [{"agent": "final", "output": "done"}]}

    return {
        "orchestrator": orchestrator,
        "demand": demand,
        "inventory": inventory,
        "supplier": supplier,
        "logistics": logistics,
        "aggregate": aggregate,
        "risk": risk,
        "planner": planner,
        "validator": validator,
        "final": final,
    }
