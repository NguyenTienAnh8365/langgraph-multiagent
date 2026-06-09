"""WMS connector — tồn kho theo vị trí/kho (như Manhattan/Blue Yonder WMS).

Mô phỏng: chia tồn tổng thành 2 kho để minh họa dữ liệu chi tiết hơn ERP.
"""

from __future__ import annotations

from typing import Any

from .base import SimConnector


class WMSConnector(SimConnector):
    system_name = "WMS"

    def get_stock_by_location(self, sku: str) -> list[dict[str, Any]]:
        on_hand = self.state.inventory[sku].on_hand_units
        # Phân bổ mô phỏng: 60% kho chính, 40% kho vệ tinh
        main = round(on_hand * 0.6)
        sat = on_hand - main
        return [
            {"location": "DC-Hanoi", "units": main, "pickable": True},
            {"location": "DC-HCM", "units": sat, "pickable": True},
        ]
