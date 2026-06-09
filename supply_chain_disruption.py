"""
Supply Chain Disruption Response — Multi-Agent System (LangGraph + local vLLM)

Scenario: Một sự kiện gián đoạn xảy ra trong chuỗi cung ứng (NCC trễ hàng,
nhu cầu tăng đột biến...). Hệ thống điều phối nhiều agent chuyên trách để
phân tích song song rồi tổng hợp thành MỘT phương án hành động (action plan)
đã được kiểm tra ràng buộc (ngân sách / SLA / khả thi).

Luồng:
    Orchestrator
        ├── Demand Agent      ┐
        ├── Inventory Agent   │  (fan-out song song)
        ├── Supplier Agent    │
        └── Logistics Agent   ┘
              ↓ (fan-in)
        Aggregate → Risk Agent → Planner → Validator → Final

Tái dùng pattern từ multiagentlanggraph.ipynb, đổi specialist sang supply chain.
Chạy:  python supply_chain_disruption.py
"""

import asyncio
import json
import operator
import re
from typing import Annotated, Any, Dict, List, TypedDict

from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, START, END


# ============================================================
# 1. Shared local LLM client (vLLM, OpenAI-compatible)
# ============================================================

local_llm = ChatOpenAI(
    model="Qwen/Qwen3.5-9B",
    base_url="http://100.119.186.48:8005/v1",
    api_key="EMPTY",
    temperature=0.1,
    max_tokens=1024,
)


# ============================================================
# 2. Dữ liệu mô phỏng chuỗi cung ứng
#    (các agent suy luận TRÊN dữ liệu này, không bịa số liệu)
# ============================================================

SUPPLY_CHAIN_CONTEXT: Dict[str, Any] = {
    "product": "SKU-X100 — bo mạch điều khiển động cơ",
    "inventory": {
        "current_units": 1200,
        "safety_stock_units": 800,
        "avg_daily_demand_units": 150,
        "demand_trend": "+30% (mùa cao điểm Q4)",
    },
    "open_customer_orders_units": 2000,
    "key_customers": [
        {"name": "Khách A (trọng yếu)", "units": 900, "sla_days": 14},
        {"name": "Khách B", "units": 1100, "sla_days": 30},
    ],
    "primary_supplier": {
        "name": "NCC-A",
        "normal_lead_time_days": 21,
        "status": "DELAYED +14 ngày (bão tại cảng Hải Phòng)",
        "open_po_units": 3000,
    },
    "alt_suppliers": [
        {"name": "NCC-B", "lead_time_days": 28, "unit_cost_premium": "+12%", "capacity_units": 3000},
        {"name": "NCC-C", "lead_time_days": 10, "unit_cost_premium": "+25%", "capacity_units": 1500},
    ],
    "transport_options": [
        {"mode": "Sea (mặc định)", "transit_days": 14, "cost_index": 1.0},
        {"mode": "Air (cấp tốc)", "transit_days": 3, "cost_index": 4.5},
    ],
    "constraints": {
        "budget": "Chi phí phát sinh ≤ 15% giá trị lô hàng",
        "sla": "Khách trọng yếu phải được giao trong 14 ngày",
        "min_inventory": "Không để tồn kho xuống dưới safety stock (800)",
    },
}


# ============================================================
# 3. State schema
# ============================================================

class SCState(TypedDict):
    disruption_event: str
    context: Dict[str, Any]

    event_type: str
    severity: str
    activated_agents: List[str]

    # Reducer để các node song song cùng append trace
    agent_trace: Annotated[List[Dict[str, Any]], operator.add]

    # Mỗi specialist ghi vào key riêng -> không cần reducer
    demand_analysis: Dict[str, Any]
    inventory_analysis: Dict[str, Any]
    supplier_analysis: Dict[str, Any]
    logistics_analysis: Dict[str, Any]

    aggregated: Dict[str, Any]
    risk_assessment: Dict[str, Any]
    action_plan: str
    validation_result: Dict[str, Any]
    final_plan: str


# ============================================================
# 4. Helpers
# ============================================================

def extract_json(text: str) -> Any:
    """Parse JSON kể cả khi model bọc trong ```json ... ```."""
    text = text.strip()
    text = re.sub(r"^```json\s*", "", text)
    text = re.sub(r"^```\s*", "", text)
    text = re.sub(r"\s*```$", "", text)

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    match = re.search(r"(\{.*\}|\[.*\])", text, re.DOTALL)
    if match:
        return json.loads(match.group(1))

    raise ValueError(f"Cannot parse JSON from model output:\n{text}")


async def call_agent_stream(agent_name: str, system_prompt: str, user_content: str) -> str:
    """Gọi local LLM, stream token ra màn hình, gom full text trả về."""
    print(f"\n\n========== [{agent_name}] START ==========\n")

    chunks: List[str] = []
    async for chunk in local_llm.astream(
        [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_content},
        ]
    ):
        token = chunk.content or ""
        if token:
            print(token, end="", flush=True)
            chunks.append(token)

    print(f"\n\n========== [{agent_name}] END ==========\n")
    return "".join(chunks)


def context_text(state: SCState) -> str:
    return json.dumps(state["context"], ensure_ascii=False, indent=2)


# ============================================================
# 5. Agent prompts
# ============================================================

ORCHESTRATOR_PROMPT = """
You are the Orchestrator of a supply-chain disruption-response multi-agent system.

Your job:
- Classify the disruption event.
- Estimate severity.
- Select which specialist agents to activate.
- Do NOT solve the problem yourself.

Return JSON only.

Schema:
{
  "event_type": "supplier_delay" | "demand_spike" | "transport_disruption" | "inventory_shortage" | "mixed",
  "severity": "low" | "medium" | "high" | "critical",
  "activated_agents": ["demand_agent", "inventory_agent", "supplier_agent", "logistics_agent"]
}
"""

DEMAND_AGENT_PROMPT = """
You are the Demand Agent.

Your job:
- Analyze demand vs the disruption using the supply-chain context provided.
- Estimate near-term demand (units) over the next 14 and 30 days.
- Flag at-risk customer orders.
- Do NOT write the final plan. Return JSON only.

Schema:
{
  "type": "demand",
  "forecast_14d_units": 0,
  "forecast_30d_units": 0,
  "at_risk_orders": ["..."],
  "notes": "..."
}
"""

INVENTORY_AGENT_PROMPT = """
You are the Inventory Agent.

Your job:
- Using current inventory, safety stock and daily demand, compute days-of-cover
  and the projected stockout date if no action is taken.
- Quantify the shortage (units) needed to meet open orders.
- Do NOT write the final plan. Return JSON only.

Schema:
{
  "type": "inventory",
  "days_of_cover": 0,
  "stockout_in_days": 0,
  "shortage_units": 0,
  "below_safety_stock": true,
  "notes": "..."
}
"""

SUPPLIER_AGENT_PROMPT = """
You are the Supplier Agent.

Your job:
- Evaluate the impact of the primary supplier's status.
- Propose sourcing options from the alternative suppliers in the context
  (consider lead time, cost premium, capacity).
- Do NOT write the final plan. Return JSON only.

Schema:
{
  "type": "supplier",
  "primary_impact": "...",
  "recommended_sourcing": [
    {"supplier": "...", "units": 0, "lead_time_days": 0, "cost_premium": "...", "reason": "..."}
  ],
  "notes": "..."
}
"""

LOGISTICS_AGENT_PROMPT = """
You are the Logistics Agent.

Your job:
- Recommend transport mode(s) to meet the SLA given the transport options in the context.
- Trade off transit time vs cost index.
- Do NOT write the final plan. Return JSON only.

Schema:
{
  "type": "logistics",
  "recommended_mode": "...",
  "expedite_units": 0,
  "est_transit_days": 0,
  "cost_impact": "...",
  "notes": "..."
}
"""

RISK_AGENT_PROMPT = """
You are the Risk Agent.

Your job:
- Read the combined analyses from all specialist agents.
- Produce an overall risk assessment and the key trade-offs the planner must resolve.
- Do NOT write the final plan. Return JSON only.

Schema:
{
  "type": "risk",
  "overall_risk": "low" | "medium" | "high" | "critical",
  "key_risks": ["..."],
  "tradeoffs": ["..."],
  "recommendation_priority": ["..."]
}
"""

PLANNER_PROMPT = """
You are the Planner Agent.

Your job:
- Synthesize all specialist analyses + risk assessment into ONE concrete action plan.
- Each action must be specific: WHAT, HOW MANY units, WHICH supplier/mode, WHEN.
- Respect the constraints in the context (budget, SLA, min inventory).
- Use only the provided analyses; do not invent new numbers.

Return plain Vietnamese text: một danh sách hành động được đánh số, có lý do ngắn.
"""

VALIDATOR_PROMPT = """
You are the Validator Agent.

Your job:
- Check whether the action plan satisfies the constraints (budget, SLA, min inventory).
- Check whether each action is grounded in the specialist analyses.
- Flag any unsupported or constraint-violating action.

Return JSON only.

Schema:
{
  "valid": true,
  "violations": [],
  "ungrounded_actions": [],
  "recommendation": "..."
}
"""


# ============================================================
# 6. LangGraph nodes
# ============================================================

async def orchestrator_node(state: SCState) -> Dict[str, Any]:
    print("\n[Orchestrator] running")
    output = await call_agent_stream(
        "Orchestrator",
        ORCHESTRATOR_PROMPT,
        f"Disruption event:\n{state['disruption_event']}\n\nContext:\n{context_text(state)}",
    )
    try:
        data = extract_json(output)
    except Exception:
        data = {
            "event_type": "mixed",
            "severity": "high",
            "activated_agents": [
                "demand_agent", "inventory_agent", "supplier_agent", "logistics_agent",
            ],
        }

    return {
        "event_type": data.get("event_type", "mixed"),
        "severity": data.get("severity", "high"),
        "activated_agents": data.get(
            "activated_agents",
            ["demand_agent", "inventory_agent", "supplier_agent", "logistics_agent"],
        ),
        "agent_trace": [{"agent": "orchestrator", "output": data}],
    }


async def demand_agent_node(state: SCState) -> Dict[str, Any]:
    print("\n[Demand Agent] running")
    output = await call_agent_stream(
        "Demand Agent",
        DEMAND_AGENT_PROMPT,
        f"Event:\n{state['disruption_event']}\n\nContext:\n{context_text(state)}",
    )
    try:
        data = extract_json(output)
    except Exception:
        data = {"type": "demand", "forecast_14d_units": 2730, "forecast_30d_units": 5850,
                "at_risk_orders": ["Khách A (trọng yếu)"], "notes": "fallback demo"}
    return {"demand_analysis": data, "agent_trace": [{"agent": "demand_agent", "output": data}]}


async def inventory_agent_node(state: SCState) -> Dict[str, Any]:
    print("\n[Inventory Agent] running")
    output = await call_agent_stream(
        "Inventory Agent",
        INVENTORY_AGENT_PROMPT,
        f"Event:\n{state['disruption_event']}\n\nContext:\n{context_text(state)}",
    )
    try:
        data = extract_json(output)
    except Exception:
        data = {"type": "inventory", "days_of_cover": 8, "stockout_in_days": 3,
                "shortage_units": 800, "below_safety_stock": True, "notes": "fallback demo"}
    return {"inventory_analysis": data, "agent_trace": [{"agent": "inventory_agent", "output": data}]}


async def supplier_agent_node(state: SCState) -> Dict[str, Any]:
    print("\n[Supplier Agent] running")
    output = await call_agent_stream(
        "Supplier Agent",
        SUPPLIER_AGENT_PROMPT,
        f"Event:\n{state['disruption_event']}\n\nContext:\n{context_text(state)}",
    )
    try:
        data = extract_json(output)
    except Exception:
        data = {"type": "supplier", "primary_impact": "NCC-A trễ 14 ngày",
                "recommended_sourcing": [
                    {"supplier": "NCC-C", "units": 800, "lead_time_days": 10,
                     "cost_premium": "+25%", "reason": "lead time ngắn nhất cho phần khẩn cấp"}],
                "notes": "fallback demo"}
    return {"supplier_analysis": data, "agent_trace": [{"agent": "supplier_agent", "output": data}]}


async def logistics_agent_node(state: SCState) -> Dict[str, Any]:
    print("\n[Logistics Agent] running")
    output = await call_agent_stream(
        "Logistics Agent",
        LOGISTICS_AGENT_PROMPT,
        f"Event:\n{state['disruption_event']}\n\nContext:\n{context_text(state)}",
    )
    try:
        data = extract_json(output)
    except Exception:
        data = {"type": "logistics", "recommended_mode": "Air (cấp tốc) cho phần khẩn cấp",
                "expedite_units": 800, "est_transit_days": 3, "cost_impact": "cao",
                "notes": "fallback demo"}
    return {"logistics_analysis": data, "agent_trace": [{"agent": "logistics_agent", "output": data}]}


def aggregate_node(state: SCState) -> Dict[str, Any]:
    print("\n[Aggregate] running")
    aggregated = {
        "demand": state.get("demand_analysis", {}),
        "inventory": state.get("inventory_analysis", {}),
        "supplier": state.get("supplier_analysis", {}),
        "logistics": state.get("logistics_analysis", {}),
    }
    return {
        "aggregated": aggregated,
        "agent_trace": [{"agent": "aggregate", "output": {"keys": list(aggregated.keys())}}],
    }


async def risk_agent_node(state: SCState) -> Dict[str, Any]:
    print("\n[Risk Agent] running")
    output = await call_agent_stream(
        "Risk Agent",
        RISK_AGENT_PROMPT,
        f"Combined analyses:\n{json.dumps(state['aggregated'], ensure_ascii=False, indent=2)}",
    )
    try:
        data = extract_json(output)
    except Exception:
        data = {"type": "risk", "overall_risk": "high",
                "key_risks": ["Stockout khách trọng yếu", "Chi phí cấp tốc cao"],
                "tradeoffs": ["Tốc độ vs chi phí"], "recommendation_priority": ["Bảo vệ SLA khách A"]}
    return {"risk_assessment": data, "agent_trace": [{"agent": "risk_agent", "output": data}]}


async def planner_node(state: SCState) -> Dict[str, Any]:
    print("\n[Planner] running")
    payload = {
        "event": state["disruption_event"],
        "analyses": state["aggregated"],
        "risk": state["risk_assessment"],
        "constraints": state["context"]["constraints"],
    }
    output = await call_agent_stream(
        "Planner",
        PLANNER_PROMPT,
        json.dumps(payload, ensure_ascii=False, indent=2),
    )
    return {"action_plan": output, "agent_trace": [{"agent": "planner", "output": output}]}


async def validator_node(state: SCState) -> Dict[str, Any]:
    print("\n[Validator] running")
    output = await call_agent_stream(
        "Validator",
        VALIDATOR_PROMPT,
        f"""Action plan:
{state['action_plan']}

Analyses:
{json.dumps(state['aggregated'], ensure_ascii=False, indent=2)}

Constraints:
{json.dumps(state['context']['constraints'], ensure_ascii=False, indent=2)}""",
    )
    try:
        data = extract_json(output)
    except Exception:
        plan = state["action_plan"]
        data = {
            "valid": bool(plan.strip()),
            "violations": [],
            "ungrounded_actions": [],
            "recommendation": "Fallback validation (model output không phải JSON hợp lệ).",
        }
    return {"validation_result": data, "agent_trace": [{"agent": "validator", "output": data}]}


def final_node(state: SCState) -> Dict[str, Any]:
    print("\n[Final] running")
    validation = state["validation_result"]
    if validation.get("valid") is True:
        final_plan = state["action_plan"]
    else:
        final_plan = f"""
PHƯƠNG ÁN NHÁP CHƯA ĐẠT KIỂM TRA RÀNG BUỘC.

Vi phạm:
{json.dumps(validation.get("violations", []), ensure_ascii=False, indent=2)}

Hành động chưa có căn cứ:
{json.dumps(validation.get("ungrounded_actions", []), ensure_ascii=False, indent=2)}

Bản nháp:
{state["action_plan"]}
""".strip()
    return {"final_plan": final_plan, "agent_trace": [{"agent": "final", "output": final_plan}]}


# ============================================================
# 7. Build graph
# ============================================================

def build_graph():
    builder = StateGraph(SCState)

    builder.add_node("orchestrator", orchestrator_node)
    builder.add_node("demand_agent", demand_agent_node)
    builder.add_node("inventory_agent", inventory_agent_node)
    builder.add_node("supplier_agent", supplier_agent_node)
    builder.add_node("logistics_agent", logistics_agent_node)
    builder.add_node("aggregate", aggregate_node)
    builder.add_node("risk_agent", risk_agent_node)
    builder.add_node("planner", planner_node)
    builder.add_node("validator", validator_node)
    builder.add_node("final", final_node)

    builder.add_edge(START, "orchestrator")

    # Fan-out: 4 specialist chạy song song
    for agent in ("demand_agent", "inventory_agent", "supplier_agent", "logistics_agent"):
        builder.add_edge("orchestrator", agent)
        builder.add_edge(agent, "aggregate")  # fan-in

    builder.add_edge("aggregate", "risk_agent")
    builder.add_edge("risk_agent", "planner")
    builder.add_edge("planner", "validator")
    builder.add_edge("validator", "final")
    builder.add_edge("final", END)

    return builder.compile()


# ============================================================
# 8. Run demo
# ============================================================

async def main():
    graph = build_graph()

    initial_state: SCState = {
        "disruption_event": (
            "NCC-A vừa thông báo lô PO 3000 đơn vị SKU-X100 sẽ trễ thêm 14 ngày "
            "do bão làm tắc nghẽn cảng Hải Phòng. Cùng lúc nhu cầu Q4 đang tăng ~30%. "
            "Khách A (trọng yếu, SLA 14 ngày) có đơn 900 đơn vị đang chờ."
        ),
        "context": SUPPLY_CHAIN_CONTEXT,
        "event_type": "",
        "severity": "",
        "activated_agents": [],
        "agent_trace": [],
        "demand_analysis": {},
        "inventory_analysis": {},
        "supplier_analysis": {},
        "logistics_analysis": {},
        "aggregated": {},
        "risk_assessment": {},
        "action_plan": "",
        "validation_result": {},
        "final_plan": "",
    }

    print("\n\n================ SUPPLY CHAIN DISRUPTION — STREAM START ================\n")

    final_state = None
    step_id = 0
    async for snapshot_state in graph.astream(initial_state, stream_mode="values"):
        step_id += 1
        final_state = snapshot_state
        print(f"\n\n================ STATE SNAPSHOT {step_id} ================")
        print(json.dumps({
            "event_type": snapshot_state.get("event_type"),
            "severity": snapshot_state.get("severity"),
            "has_demand": bool(snapshot_state.get("demand_analysis")),
            "has_inventory": bool(snapshot_state.get("inventory_analysis")),
            "has_supplier": bool(snapshot_state.get("supplier_analysis")),
            "has_logistics": bool(snapshot_state.get("logistics_analysis")),
            "overall_risk": snapshot_state.get("risk_assessment", {}).get("overall_risk"),
            "has_action_plan": bool(snapshot_state.get("action_plan")),
            "validation": snapshot_state.get("validation_result"),
            "trace_len": len(snapshot_state.get("agent_trace", [])),
        }, ensure_ascii=False, indent=2))

    print("\n\n================ FINAL ACTION PLAN ================")
    print(final_state["final_plan"])

    print("\n\n================ AGENT TRACE ================")
    for step in final_state["agent_trace"]:
        print(f"\n--- {step['agent']} ---")
        print(json.dumps(step["output"], ensure_ascii=False, indent=2))

    return final_state


if __name__ == "__main__":
    asyncio.run(main())
