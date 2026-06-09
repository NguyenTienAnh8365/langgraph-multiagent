"""Bọc connector thành LangChain tools để agent (LLM) tự gọi (tool-calling).

build_tools(conn) -> dict[name, StructuredTool]. Docstring của mỗi hàm chính là
'description' mà model nhìn thấy để quyết định gọi tool nào.

ROLE_TOOLS: mỗi specialist chỉ được cấp subset tool liên quan (giảm nhiễu, sát
thực tế phân quyền theo vai trò).
"""

from __future__ import annotations

from typing import Any, Dict, List

from langchain_core.tools import StructuredTool

from .connectors import Connectors


def build_tools(conn: Connectors) -> Dict[str, StructuredTool]:
    def get_inventory(sku: str) -> dict:
        """Tồn kho hiện tại của SKU: on_hand, safety stock, nhu cầu/ngày (ERP)."""
        return conn.erp.get_inventory(sku)

    def get_open_orders(sku: str) -> list:
        """Đơn khách đang mở của SKU: units, SLA ngày, có phải khách trọng yếu (ERP)."""
        return conn.erp.get_open_orders(sku)

    def get_constraints() -> dict:
        """Ràng buộc kinh doanh: trần % phí phát sinh, SLA khách trọng yếu (ERP)."""
        return conn.erp.get_constraints()

    def get_demand_forecast(sku: str, horizon_days: int = 30) -> dict:
        """Dự báo nhu cầu của SKU trong horizon_days ngày (Demand Planning)."""
        return conn.demand.get_forecast(sku, horizon_days)

    def get_primary_supplier_status(sku: str) -> dict:
        """Trạng thái NCC chính: lead time, delay, PO đang về (Supplier Portal)."""
        return conn.supplier.get_primary_status(sku)

    def get_supplier_options(sku: str) -> list:
        """NCC thay thế: lead time, % phí phát sinh, công suất (Supplier Portal)."""
        return conn.supplier.get_supplier_options(sku)

    def get_inbound_pos(sku: str, by_day: int) -> dict:
        """PO đang về sẽ tới trước/đúng ngày by_day (Supplier Portal)."""
        return conn.supplier.get_inbound_pos(sku, by_day)

    def get_transport_options() -> list:
        """Phương án vận tải: transit days, chỉ số cước (TMS)."""
        return conn.tms.get_transport_options()

    def get_stock_by_location(sku: str) -> list:
        """Tồn kho chia theo kho/vị trí (WMS)."""
        return conn.wms.get_stock_by_location(sku)

    fns = [
        get_inventory, get_open_orders, get_constraints, get_demand_forecast,
        get_primary_supplier_status, get_supplier_options, get_inbound_pos,
        get_transport_options, get_stock_by_location,
    ]
    return {f.__name__: StructuredTool.from_function(f) for f in fns}


# Mỗi vai trò chỉ thấy tool liên quan
ROLE_TOOLS: Dict[str, List[str]] = {
    "demand": ["get_demand_forecast", "get_open_orders", "get_inventory"],
    "inventory": ["get_inventory", "get_open_orders", "get_inbound_pos", "get_stock_by_location"],
    "supplier": ["get_primary_supplier_status", "get_supplier_options", "get_open_orders",
                 "get_inventory", "get_inbound_pos"],
    "logistics": ["get_transport_options", "get_supplier_options", "get_open_orders"],
}


def tools_for_role(all_tools: Dict[str, StructuredTool], role: str) -> List[StructuredTool]:
    return [all_tools[n] for n in ROLE_TOOLS.get(role, []) if n in all_tools]


