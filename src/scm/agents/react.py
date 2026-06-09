"""ReAct specialists: mỗi agent là create_react_agent TỰ gọi tool + TỰ sinh
phân tích có cấu trúc (response_format). Số liệu do MODEL quyết (LLM-driven),
khác với deterministic mode. Cần vLLM bật --enable-auto-tool-choice + tool parser.

Validator vẫn giữ deterministic (guardrail) — không để LLM tự chấm ràng buộc.
"""

from __future__ import annotations

from typing import Any, Dict, List

from pydantic import BaseModel, Field

from . import prompts
from ..tools import tools_for_role


# --------- Schema kết quả mà mỗi agent BẮT BUỘC trả (response_format) ---------
class DemandAnalysis(BaseModel):
    forecast_14d_units: int = Field(description="Nhu cầu dự báo 14 ngày tới (units)")
    forecast_30d_units: int = Field(description="Nhu cầu dự báo 30 ngày tới (units)")
    at_risk_orders: List[str] = Field(default_factory=list, description="Khách/đơn có nguy cơ trễ")
    notes: str = Field(description="Nhận định ngắn")


class InventoryAnalysis(BaseModel):
    days_of_cover: float = Field(description="Số ngày tồn kho còn phủ được")
    stockout_in_days: int = Field(description="Còn bao nhiêu ngày thì hết hàng")
    urgent_shortage_units: int = Field(description="Thiếu khẩn cho đơn trọng yếu theo SLA")
    below_safety_stock: bool = Field(description="Có nguy cơ xuống dưới safety stock")
    notes: str


class SourcingLine(BaseModel):
    supplier_id: str
    units: int
    lead_time_days: int
    cost_premium_pct: float = Field(description="% phí phát sinh so với NCC chính")
    reason: str


class SupplierAnalysis(BaseModel):
    primary_impact: str = Field(description="Tác động của NCC chính")
    recommended_sourcing: List[SourcingLine] = Field(default_factory=list)
    notes: str


class LogisticsAnalysis(BaseModel):
    recommended_mode: str = Field(description="Phương thức vận tải đề xuất")
    expedite_units: int = Field(description="Số units cần đi cấp tốc")
    est_transit_days: int
    expedited: bool
    notes: str


RESPONSE_MODELS: Dict[str, type[BaseModel]] = {
    "demand": DemandAnalysis,
    "inventory": InventoryAnalysis,
    "supplier": SupplierAnalysis,
    "logistics": LogisticsAnalysis,
}


def build_react_agents(chat_model: Any, all_tools: Dict[str, Any]) -> Dict[str, Any]:
    """Tạo 1 react agent cho mỗi specialist (tools theo role + structured output)."""
    from langgraph.prebuilt import create_react_agent

    agents: Dict[str, Any] = {}
    for role, model in RESPONSE_MODELS.items():
        agents[role] = create_react_agent(
            chat_model,
            tools=tools_for_role(all_tools, role),
            prompt=prompts.TOOL_SYSTEM[role],
            response_format=model,
        )
    return agents
