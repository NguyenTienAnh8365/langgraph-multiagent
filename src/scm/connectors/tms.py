"""TMS connector — phương án vận tải, transit time, chỉ số cước (như SAP TM)."""

from __future__ import annotations

from typing import Any

from .base import SimConnector


class TMSConnector(SimConnector):
    system_name = "TMS"

    def get_transport_options(self) -> list[dict[str, Any]]:
        return [
            {"mode": t.mode, "transit_days": t.transit_days, "cost_index": t.cost_index}
            for t in self.state.transport_options
        ]

    def fastest_mode(self) -> dict[str, Any]:
        opts = self.state.transport_options
        t = min(opts, key=lambda x: x.transit_days)
        return {"mode": t.mode, "transit_days": t.transit_days, "cost_index": t.cost_index}

    def cheapest_mode(self) -> dict[str, Any]:
        opts = self.state.transport_options
        t = min(opts, key=lambda x: x.cost_index)
        return {"mode": t.mode, "transit_days": t.transit_days, "cost_index": t.cost_index}
