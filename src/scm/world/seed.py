"""Seed world: bộ dữ liệu supply chain synthetic nhưng sát nghiệp vụ.

Repo hiện chạy simulation-first, chưa nối SAP/WMS/TMS thật. File này đóng vai
trò "nguồn dữ liệu nghiệp vụ" cho connectors mock: ERP đọc inventory/order,
Supplier Portal đọc NCC/PO, TMS đọc mode vận tải, Demand Planning đọc forecast.
"""

from __future__ import annotations

from .engine import World
from .models import (
    CustomerOrder,
    DisruptionEvent,
    InventoryItem,
    PurchaseOrder,
    Supplier,
    TransportOption,
    WorldState,
)

# SKU mặc định để giữ tương thích với các module cũ.
SKU = "SKU-X100"

ALL_SKUS = (
    "SKU-X100",
    "SKU-X200",
    "SKU-X310",
    "SKU-X420",
    "SKU-X530",
    "SKU-X640",
    "SKU-X750",
    "SKU-X860",
    "SKU-X970",
    "SKU-P110",
    "SKU-P220",
    "SKU-S330",
)


def _inventory() -> dict[str, InventoryItem]:
    rows = [
        ("SKU-X100", "Bo mạch điều khiển động cơ", 1200, 800, 150, 30.0),
        ("SKU-X200", "Module nguồn AC/DC 500W", 840, 650, 95, 18.0),
        ("SKU-X310", "Cảm biến nhiệt công nghiệp", 620, 500, 72, 12.0),
        ("SKU-X420", "Màn hình HMI 7 inch", 450, 360, 46, 22.0),
        ("SKU-X530", "Cụm dây harness robot", 1800, 1200, 145, 8.0),
        ("SKU-X640", "Van servo thủy lực", 360, 280, 34, 16.0),
        ("SKU-X750", "Biến tần 3 pha 15kW", 290, 260, 28, 25.0),
        ("SKU-X860", "Camera kiểm tra AOI", 155, 120, 14, 35.0),
        ("SKU-X970", "Pin lithium pack 48V", 980, 700, 110, 20.0),
        ("SKU-P110", "Bao bì carton chống ẩm", 6800, 4200, 720, 5.0),
        ("SKU-P220", "Khay nhựa ESD", 3600, 1600, 260, 10.0),
        ("SKU-S330", "Bộ seal gasket silicone", 3100, 2200, 340, 14.0),
    ]
    return {
        sku: InventoryItem(
            sku=sku,
            description=desc,
            on_hand_units=on_hand,
            safety_stock_units=safety,
            avg_daily_demand_units=daily,
            demand_trend_pct=trend,
        )
        for sku, desc, on_hand, safety, daily, trend in rows
    }


def _orders() -> list[CustomerOrder]:
    rows = [
        ("SO-A001", "Khách A - OEM xe điện", "SKU-X100", 900, 14, True),
        ("SO-A002", "Khách A - OEM xe điện", "SKU-X970", 720, 12, True),
        ("SO-B010", "Khách B - nhà máy Bắc Ninh", "SKU-X200", 650, 18, True),
        ("SO-B011", "Khách B - nhà máy Bắc Ninh", "SKU-X420", 360, 20, False),
        ("SO-C020", "Khách C - dây chuyền thực phẩm", "SKU-X310", 520, 21, False),
        ("SO-D030", "Khách D - tích hợp robot", "SKU-X530", 2400, 10, True),
        ("SO-D031", "Khách D - tích hợp robot", "SKU-X860", 120, 14, True),
        ("SO-E040", "Khách E - bảo trì nhà máy thép", "SKU-X640", 280, 14, True),
        ("SO-F050", "Khách F - trung tâm phân phối", "SKU-X750", 240, 16, True),
        ("SO-G060", "Khách G - lắp ráp điện tử", "SKU-P220", 1800, 30, False),
        ("SO-H070", "Khách H - FMCG miền Nam", "SKU-P110", 5200, 21, False),
        ("SO-I080", "Khách I - thiết bị y tế", "SKU-S330", 2600, 18, True),
        ("SO-J090", "Khách J - dự án xuất khẩu", "SKU-X100", 1100, 30, False),
        ("SO-K100", "Khách K - retrofit dây chuyền", "SKU-X200", 720, 28, False),
        ("SO-L110", "Khách L - cụm kho miền Trung", "SKU-X310", 460, 15, True),
        ("SO-M120", "Khách M - bảo hành", "SKU-X420", 210, 10, True),
        ("SO-N130", "Khách N - xe chuyên dụng", "SKU-X970", 640, 18, False),
        ("SO-O140", "Khách O - MRO Hải Phòng", "SKU-X640", 180, 14, False),
        ("SO-P150", "Khách P - panel điện", "SKU-X750", 190, 21, False),
        ("SO-Q160", "Khách Q - mở rộng line SMT", "SKU-X860", 90, 12, True),
        ("SO-R170", "Khách R - sản xuất lô Tết", "SKU-P110", 3800, 18, True),
        ("SO-S180", "Khách S - đóng gói xuất khẩu", "SKU-P220", 2200, 25, False),
        ("SO-T190", "Khách T - cao su kỹ thuật", "SKU-S330", 1700, 20, False),
        ("SO-U200", "Khách U - dự phòng bảo trì", "SKU-X530", 950, 35, False),
    ]
    return [
        CustomerOrder(
            order_id=order_id,
            customer=customer,
            sku=sku,
            units=units,
            sla_days=sla,
            critical=critical,
        )
        for order_id, customer, sku, units, sla, critical in rows
    ]


def _suppliers() -> list[Supplier]:
    rows = [
        ("NCC-A", "NCC-A Hải Phòng (chính)", "SKU-X100", 21, 0.0, 5000, True),
        ("NCC-B", "NCC-B Bình Dương", "SKU-X100", 18, 12.0, 3200, False),
        ("NCC-C", "NCC-C Thâm Quyến", "SKU-X100", 10, 25.0, 1500, False),
        ("NCC-D", "NCC-D Malaysia", "SKU-X200", 24, 0.0, 4200, True),
        ("NCC-E", "NCC-E Bắc Giang", "SKU-X200", 14, 9.0, 1800, False),
        ("NCC-F", "NCC-F Singapore", "SKU-X200", 8, 22.0, 900, False),
        ("NCC-G", "NCC-G Đà Nẵng", "SKU-X310", 16, 0.0, 2500, True),
        ("NCC-H", "NCC-H Thái Lan", "SKU-X310", 12, 11.0, 1400, False),
        ("NCC-I", "NCC-I Nhật Bản", "SKU-X310", 9, 28.0, 700, False),
        ("NCC-J", "NCC-J Hàn Quốc", "SKU-X420", 28, 0.0, 1600, True),
        ("NCC-K", "NCC-K TP.HCM", "SKU-X420", 11, 14.0, 900, False),
        ("NCC-L", "NCC-L Đài Loan", "SKU-X420", 7, 31.0, 450, False),
        ("NCC-M", "NCC-M Long An", "SKU-X530", 12, 0.0, 5200, True),
        ("NCC-N", "NCC-N Đồng Nai", "SKU-X530", 9, 8.0, 2600, False),
        ("NCC-O", "NCC-O Quảng Đông", "SKU-X530", 6, 12.0, 1500, False),
        ("NCC-P", "NCC-P Đức", "SKU-X640", 35, 0.0, 900, True),
        ("NCC-Q", "NCC-Q Singapore", "SKU-X640", 9, 14.0, 360, False),
        ("NCC-R", "NCC-R Nhật Bản", "SKU-X640", 8, 12.0, 260, False),
        ("NCC-S", "NCC-S Trung Quốc", "SKU-X750", 30, 0.0, 1100, True),
        ("NCC-T", "NCC-T Bắc Ninh", "SKU-X750", 15, 13.0, 520, False),
        ("NCC-U", "NCC-U Singapore", "SKU-X750", 9, 24.0, 300, False),
        ("NCC-V", "NCC-V Hàn Quốc", "SKU-X860", 32, 0.0, 420, True),
        ("NCC-W", "NCC-W Thượng Hải", "SKU-X860", 10, 17.0, 180, False),
        ("NCC-X", "NCC-X Nhật Bản", "SKU-X860", 8, 35.0, 90, False),
        ("NCC-Y", "NCC-Y Bình Dương", "SKU-X970", 20, 0.0, 3600, True),
        ("NCC-Z", "NCC-Z Indonesia", "SKU-X970", 14, 10.0, 1600, False),
        ("NCC-AA", "NCC-AA Hàn Quốc", "SKU-X970", 8, 26.0, 900, False),
        ("NCC-AB", "NCC-AB Hưng Yên", "SKU-P110", 7, 0.0, 18000, True),
        ("NCC-AC", "NCC-AC Đồng Nai", "SKU-P110", 5, 6.0, 9000, False),
        ("NCC-AD", "NCC-AD Thái Bình", "SKU-P110", 4, 9.0, 6000, False),
        ("NCC-AE", "NCC-AE Bắc Ninh", "SKU-P220", 9, 0.0, 8000, True),
        ("NCC-AF", "NCC-AF Long An", "SKU-P220", 6, 7.0, 4200, False),
        ("NCC-AG", "NCC-AG Malaysia", "SKU-P220", 5, 15.0, 2400, False),
        ("NCC-AH", "NCC-AH Bình Phước", "SKU-S330", 10, 0.0, 9000, True),
        ("NCC-AI", "NCC-AI Thái Lan", "SKU-S330", 7, 8.0, 4200, False),
        ("NCC-AJ", "NCC-AJ Nhật Bản", "SKU-S330", 6, 14.0, 2100, False),
    ]
    return [
        Supplier(
            supplier_id=supplier_id,
            name=name,
            sku=sku,
            lead_time_days=lead,
            unit_cost_premium_pct=premium,
            capacity_units=capacity,
            is_primary=is_primary,
        )
        for supplier_id, name, sku, lead, premium, capacity, is_primary in rows
    ]


def _purchase_orders() -> list[PurchaseOrder]:
    rows = [
        ("PO-OPEN-A100-1", "NCC-A", "SKU-X100", 3000, -6, 15, False),
        ("PO-OPEN-A100-2", "NCC-B", "SKU-X100", 1200, -2, 18, False),
        ("PO-OPEN-D200-1", "NCC-D", "SKU-X200", 1800, -8, 17, False),
        ("PO-OPEN-E200-1", "NCC-E", "SKU-X200", 700, -1, 13, False),
        ("PO-OPEN-G310-1", "NCC-G", "SKU-X310", 1100, -5, 11, False),
        ("PO-OPEN-H310-1", "NCC-H", "SKU-X310", 600, -3, 16, False),
        ("PO-OPEN-J420-1", "NCC-J", "SKU-X420", 800, -10, 19, False),
        ("PO-OPEN-K420-1", "NCC-K", "SKU-X420", 300, -1, 10, True),
        ("PO-OPEN-M530-1", "NCC-M", "SKU-X530", 2400, -4, 9, False),
        ("PO-OPEN-N530-1", "NCC-N", "SKU-X530", 1300, -1, 12, False),
        ("PO-OPEN-P640-1", "NCC-P", "SKU-X640", 500, -12, 25, False),
        ("PO-OPEN-Q640-1", "NCC-Q", "SKU-X640", 220, -2, 13, True),
        ("PO-OPEN-S750-1", "NCC-S", "SKU-X750", 620, -7, 20, False),
        ("PO-OPEN-T750-1", "NCC-T", "SKU-X750", 260, -1, 14, False),
        ("PO-OPEN-V860-1", "NCC-V", "SKU-X860", 260, -9, 22, False),
        ("PO-OPEN-W860-1", "NCC-W", "SKU-X860", 90, -1, 11, True),
        ("PO-OPEN-Y970-1", "NCC-Y", "SKU-X970", 2200, -6, 15, False),
        ("PO-OPEN-Z970-1", "NCC-Z", "SKU-X970", 900, -2, 14, False),
        ("PO-OPEN-AB110-1", "NCC-AB", "SKU-P110", 9000, -3, 7, False),
        ("PO-OPEN-AC110-1", "NCC-AC", "SKU-P110", 4200, -1, 6, False),
        ("PO-OPEN-AE220-1", "NCC-AE", "SKU-P220", 4200, -4, 8, False),
        ("PO-OPEN-AF220-1", "NCC-AF", "SKU-P220", 2100, -1, 6, False),
        ("PO-OPEN-AH330-1", "NCC-AH", "SKU-S330", 4800, -5, 9, False),
        ("PO-OPEN-AI330-1", "NCC-AI", "SKU-S330", 2000, -1, 8, False),
    ]
    return [
        PurchaseOrder(
            po_id=po_id,
            supplier_id=supplier_id,
            sku=sku,
            units=units,
            ordered_day=ordered_day,
            eta_day=eta_day,
            status="in_transit",
            expedited=expedited,
        )
        for po_id, supplier_id, sku, units, ordered_day, eta_day, expedited in rows
    ]


def _transport_options() -> list[TransportOption]:
    rows = [
        ("Sea FCL - Cát Lái/Hải Phòng", 14, 1.0),
        ("Sea LCL gom hàng", 18, 0.82),
        ("Road nội địa Bắc-Nam", 5, 1.35),
        ("Rail Bắc-Nam", 6, 1.12),
        ("Air cargo priority", 3, 4.5),
        ("Air charter khẩn", 2, 7.2),
    ]
    return [
        TransportOption(mode=mode, transit_days=days, cost_index=cost)
        for mode, days, cost in rows
    ]


def _events() -> list[DisruptionEvent]:
    rows = [
        (
            "EV-STORM-HPH",
            2,
            "supplier_delay",
            "Bão làm nghẽn cảng Hải Phòng, PO của NCC-A cho SKU-X100 trễ +14 ngày.",
            {"supplier_id": "NCC-A", "sku": "SKU-X100", "delay_days": 14},
        ),
        (
            "EV-Q4-X970",
            3,
            "demand_spike",
            "Đơn xe điện tăng đột biến, nhu cầu pack pin SKU-X970 tăng thêm +18%.",
            {"sku": "SKU-X970", "trend_bump_pct": 18.0},
        ),
        (
            "EV-CUSTOMS-X200",
            4,
            "transport_disruption",
            "Lô module nguồn SKU-X200 của NCC-D bị giữ kiểm hóa, trễ +9 ngày.",
            {"supplier_id": "NCC-D", "sku": "SKU-X200", "delay_days": 9},
        ),
        (
            "EV-SMT-X860",
            5,
            "demand_spike",
            "Khách mở thêm line SMT, camera AOI SKU-X860 tăng nhu cầu +22%.",
            {"sku": "SKU-X860", "trend_bump_pct": 22.0},
        ),
        (
            "EV-SAFETY-X640",
            6,
            "inventory_shortage",
            "Van servo SKU-X640 xuống gần safety stock do đơn bảo trì gấp.",
            {"sku": "SKU-X640"},
        ),
        (
            "EV-LABOR-P110",
            7,
            "supplier_delay",
            "Thiếu lao động ca đêm tại NCC-AB, PO bao bì SKU-P110 trễ +4 ngày.",
            {"supplier_id": "NCC-AB", "sku": "SKU-P110", "delay_days": 4},
        ),
        (
            "EV-PROMO-X420",
            8,
            "demand_spike",
            "Chương trình retrofit HMI làm nhu cầu SKU-X420 tăng thêm +16%.",
            {"sku": "SKU-X420", "trend_bump_pct": 16.0},
        ),
        (
            "EV-PORT-X750",
            9,
            "transport_disruption",
            "Tắc cảng xuất tại tuyến Trung Quốc, PO biến tần SKU-X750 trễ +10 ngày.",
            {"supplier_id": "NCC-S", "sku": "SKU-X750", "delay_days": 10},
        ),
        (
            "EV-MATERIAL-S330",
            10,
            "supplier_delay",
            "Thiếu nguyên liệu silicone tại NCC-AH, SKU-S330 trễ +6 ngày.",
            {"supplier_id": "NCC-AH", "sku": "SKU-S330", "delay_days": 6},
        ),
        (
            "EV-QUALITY-X310",
            11,
            "supplier_delay",
            "NCC-G cách ly lô cảm biến SKU-X310 để kiểm định chất lượng, trễ +5 ngày.",
            {"supplier_id": "NCC-G", "sku": "SKU-X310", "delay_days": 5},
        ),
        (
            "EV-ESD-P220",
            12,
            "demand_spike",
            "Nhà máy điện tử tăng ca, nhu cầu khay ESD SKU-P220 tăng thêm +14%.",
            {"sku": "SKU-P220", "trend_bump_pct": 14.0},
        ),
        (
            "EV-MIXED-X530",
            13,
            "mixed",
            "SKU-X530 vừa tăng đơn robot vừa có rủi ro thiếu xe tải nội địa.",
            {"sku": "SKU-X530"},
        ),
        (
            "EV-AIRSPACE-X860",
            14,
            "transport_disruption",
            "Hạn chế slot bay làm lô SKU-X860 từ NCC-V trễ +7 ngày.",
            {"supplier_id": "NCC-V", "sku": "SKU-X860", "delay_days": 7},
        ),
        (
            "EV-Q4-X100",
            15,
            "demand_spike",
            "Khách xuất khẩu chốt thêm forecast, SKU-X100 tăng nhu cầu +15%.",
            {"sku": "SKU-X100", "trend_bump_pct": 15.0},
        ),
        (
            "EV-SAFETY-X750",
            16,
            "inventory_shortage",
            "Biến tần SKU-X750 dưới ngưỡng an toàn trước khi PO chính về.",
            {"sku": "SKU-X750"},
        ),
        (
            "EV-BORDER-X970",
            18,
            "transport_disruption",
            "Ùn ứ cửa khẩu làm PO SKU-X970 từ NCC-Y trễ +8 ngày.",
            {"supplier_id": "NCC-Y", "sku": "SKU-X970", "delay_days": 8},
        ),
    ]
    return [
        DisruptionEvent(
            event_id=event_id,
            day=day,
            kind=kind,
            description=description,
            payload=payload,
        )
        for event_id, day, kind, description, payload in rows
    ]


def build_seed_world() -> World:
    state = WorldState(
        inventory=_inventory(),
        orders=_orders(),
        suppliers=_suppliers(),
        purchase_orders=_purchase_orders(),
        transport_options=_transport_options(),
        budget_premium_pct=15.0,
        critical_sla_days=14,
    )
    return World(state, _events())
