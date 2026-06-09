"""Base cho connector. Mock đọc trực tiếp từ World; bản thật sẽ override methods
để gọi API/DB ngoài nhưng giữ nguyên chữ ký -> agent không phải sửa.
"""

from __future__ import annotations

from ..world import World


class SimConnector:
    """Connector mô phỏng — nguồn dữ liệu là World."""

    system_name: str = "sim"

    def __init__(self, world: World):
        self._world = world

    @property
    def state(self):
        return self._world.state
