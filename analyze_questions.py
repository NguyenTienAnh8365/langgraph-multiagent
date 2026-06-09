"""Trả lời 10 câu hỏi của user bằng ENGINE deterministic của hệ (compute_signals,
choose_sourcing, choose_logistics) trên seed world. Số liệu chuẩn, chạy nhanh.

Mỗi câu dùng 1 world MỚI (hypothetical độc lập, không cộng dồn disruption).
"""

from __future__ import annotations

import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent / "src"))

from scm.agents.nodes import choose_logistics, choose_sourcing, compute_signals  # noqa: E402
from scm.connectors import Connectors, assemble_context  # noqa: E402
from scm.world.models import DisruptionEvent  # noqa: E402
from scm.world.seed import ALL_SKUS, build_seed_world  # noqa: E402


def fresh_ctx(sku, *, delay_supplier=None, delay_days=0, spike_sku=None, spike_pct=0.0):
    w = build_seed_world()
    if delay_supplier:
        w.apply_event(DisruptionEvent(event_id="q", day=0, kind="supplier_delay",
                      description="", payload={"supplier_id": delay_supplier, "delay_days": delay_days}))
    if spike_sku:
        w.apply_event(DisruptionEvent(event_id="q", day=0, kind="demand_spike",
                      description="", payload={"sku": spike_sku, "trend_bump_pct": spike_pct}))
    conn = Connectors.for_world(w)
    return w, conn, assemble_context(conn, sku, 0)


def hdr(n, q):
    print(f"\n{'='*78}\nQ{n}. {q}\n{'-'*78}")


# Q1 ---------------------------------------------------------------------------
hdr(1, "SKU-X100 có rủi ro thiếu hàng? NCC-A trễ 14 ngày thì xử lý thế nào?")
w, conn, ctx = fresh_ctx("SKU-X100", delay_supplier="NCC-A", delay_days=14)
s = compute_signals(ctx)
print(f"on_hand={s['on_hand']} safety={s['safety']} cover={s['days_of_cover']}d "
      f"stockout sau {s['stockout_in_days']}d · below_safety_in_SLA={s['below_safety_stock']}")
print(f"Đơn trọng yếu {s['critical_units']}đv SLA {s['critical_sla_days']}d → THIẾU KHẨN {s['urgent_shortage']}đv")
src = choose_sourcing(s, ctx["alt_suppliers"]); lg = choose_logistics(s, ctx)
print("→ Nguồn:", ", ".join(f"{x['supplier_id']}×{x['units']} (lead {x['lead_time_days']}d,+{x['cost_premium_pct']:.0f}%)" for x in src) or "—")
print(f"→ Vận tải: {lg['recommended_mode']} (transit {lg['est_transit_days']}d), expedite {lg['expedite_units']}đv")

# Q2 ---------------------------------------------------------------------------
hdr(2, "SKU-X970 nếu nhu cầu +18%, tồn kho đủ cho đơn critical không?")
w, conn, ctx = fresh_ctx("SKU-X970", spike_sku="SKU-X970", spike_pct=18.0)
s = compute_signals(ctx)
crit = [o for o in ctx["open_orders"] if o["critical"]]
print(f"on_hand={s['on_hand']} nhu cầu/ngày(sau spike)={s['daily_eff']} cover={s['days_of_cover']}d")
print(f"Đơn critical: {', '.join(o['customer']+' '+str(o['units'])+'đv SLA'+str(o['sla_days'])+'d' for o in crit)}")
print(f"THIẾU KHẨN (theo SLA) = {s['urgent_shortage']}đv → "
      + ("ĐỦ" if s['urgent_shortage'] == 0 else "KHÔNG ĐỦ, cần bổ sung"))

# Q3 ---------------------------------------------------------------------------
hdr(3, "Phương án nguồn cung thay thế tốt nhất cho SKU-X860 khi cần gấp.")
w, conn, ctx = fresh_ctx("SKU-X860")
s = compute_signals(ctx)
alts = sorted(ctx["alt_suppliers"], key=lambda a: (a["lead_time_days"], a["unit_cost_premium_pct"]))
print(f"Thiếu khẩn {s['urgent_shortage']}đv. NCC thay thế xếp theo lead-time:")
for a in alts:
    print(f"  - {a['supplier_id']}: lead {a['lead_time_days']}d, +{a['unit_cost_premium_pct']:.0f}%, cap {a['capacity_units']}đv")
src = choose_sourcing(s, ctx["alt_suppliers"])
print("→ Đề xuất:", ", ".join(f"{x['supplier_id']}×{x['units']}" for x in src) or "không cần")

# Q4 ---------------------------------------------------------------------------
hdr(4, "SKU-X640 đáp ứng SLA khách critical trong 10 ngày? Thiếu bao nhiêu?")
w, conn, ctx = fresh_ctx("SKU-X640")
s = compute_signals(ctx)
print(f"on_hand={s['on_hand']} cover={s['days_of_cover']}d · đơn critical SLA={s['critical_sla_days']}d "
      f"({s['critical_units']}đv)")
print(("✅ ĐÁP ỨNG được trong SLA" if s['urgent_shortage'] == 0
       else f"❌ KHÔNG đủ — thiếu {s['urgent_shortage']}đv cho đơn critical"))

# Q5 ---------------------------------------------------------------------------
hdr(5, "So sánh vận tải sea / road / rail / air cho đơn cần về nhanh.")
modes = ctx["transport_options"]
have = {m["mode"].split()[0].lower() for m in modes}
for m in sorted(modes, key=lambda x: x["transit_days"]):
    print(f"  - {m['mode']}: transit {m['transit_days']}d, cost_index {m['cost_index']}")
missing = [x for x in ("road", "rail") if not any(x in m["mode"].lower() for m in modes)]
note = f"thiếu: {', '.join(missing)}" if missing else "đủ cả sea/road/rail/air"
print(f"→ Có {len(modes)} mode ({note}). Cần GẤP: Air (2-3d) đắt nhất; "
      f"Road/Rail (5-6d, ~1.1-1.35x) là điểm cân bằng tốc độ/chi phí; Sea (14-18d) rẻ nhất.")

# Q6 ---------------------------------------------------------------------------
hdr(6, "NCC-D delay 9 ngày với SKU-X200 → đơn khách nào nguy cơ trễ SLA?")
w, conn, ctx = fresh_ctx("SKU-X200", delay_supplier="NCC-D", delay_days=9)
s = compute_signals(ctx)
on_hand = s['on_hand']; daily = s['daily_eff']
orders = sorted(ctx["open_orders"], key=lambda o: o["sla_days"])
cum = 0
for o in orders:
    deadline = o["sla_days"]
    inbound_by = sum(p["units"] for p in ctx["inbound"]["pos"] if p["eta_day"] <= deadline)
    avail = max(0.0, on_hand - daily * deadline) + inbound_by
    cum += o["units"]
    risk = cum > avail
    print(f"  - {o['order_id']} {o['customer']} {o['units']}đv SLA{deadline}d "
          f"{'critical' if o['critical'] else ''}: avail≈{avail:.0f} (tích luỹ cần {cum}) → "
          + ("⚠ NGUY CƠ TRỄ" if risk else "ok"))

# Q7 ---------------------------------------------------------------------------
hdr(7, "Kế hoạch hành động SKU-S330 khi NCC-AH thiếu NL, PO trễ 6 ngày.")
w, conn, ctx = fresh_ctx("SKU-S330", delay_supplier="NCC-AH", delay_days=6)
s = compute_signals(ctx)
src = choose_sourcing(s, ctx["alt_suppliers"]); lg = choose_logistics(s, ctx)
print(f"Thiếu khẩn {s['urgent_shortage']}đv (đơn critical SLA {s['critical_sla_days']}d).")
if src:
    for i, x in enumerate(src, 1):
        print(f"  {i}. Đặt {x['units']}đv từ {x['supplier_id']} (lead {x['lead_time_days']}d, +{x['cost_premium_pct']:.0f}%) — {x['reason']}")
    print(f"  Vận tải: {lg['recommended_mode']}, expedite {lg['expedite_units']}đv")
else:
    print("  Không cần can thiệp — tồn/PO đủ phủ trong SLA.")

# Q8 ---------------------------------------------------------------------------
hdr(8, "Phương án nào vượt ngân sách premium 15% → cần phê duyệt HITL?")
w = build_seed_world()
budget = w.state.budget_premium_pct
over = [sp for sp in w.state.suppliers if sp.unit_cost_premium_pct > budget]
print(f"Trần premium = {budget:.0f}%. NCC khi được dùng sẽ KÍCH HOẠT HITL (premium > trần):")
for sp in sorted(over, key=lambda x: -x.unit_cost_premium_pct):
    print(f"  - {sp.supplier_id} ({sp.sku}): +{sp.unit_cost_premium_pct:.0f}% — thường là nguồn nhanh (lead {sp.lead_time_days}d)")

# Q9 ---------------------------------------------------------------------------
hdr(9, "30 ngày tới, SKU nào nguy cơ stockout / thủng safety cao nhất?")
w = build_seed_world(); conn = Connectors.for_world(w)
rows = []
for sku in ALL_SKUS:
    c = assemble_context(conn, sku, 0)
    sg = compute_signals(c)
    rows.append((sg['stockout_in_days'], sg['days_of_cover'], sku, sg['below_safety_stock'], sg['urgent_shortage']))
rows.sort()
print(f"{'SKU':<10} {'stockout(d)':>11} {'cover(d)':>9} {'below_safety':>13} {'thiếu_khẩn':>11}")
for so, cov, sku, below, urg in rows:
    print(f"{sku:<10} {so:>11} {cov:>9} {str(below):>13} {urg:>11}")
print("→ Rủi ro cao nhất: " + ", ".join(r[2] for r in rows[:3]))

# Q10 --------------------------------------------------------------------------
hdr(10, "Vì sao đặt PO-AUTO SKU-X100 từ NCC-C thay vì chờ NCC-A?")
w, conn, ctx = fresh_ctx("SKU-X100", delay_supplier="NCC-A", delay_days=14)
s = compute_signals(ctx)
primary = ctx["primary_supplier"]
deadline = 0 + s['critical_sla_days']
print(f"- NCC-A (chính): PO đang về ETA ngày {primary['open_pos'][0]['eta_day'] if primary['open_pos'] else '?'} "
      f"> hạn SLA khách trọng yếu (ngày {deadline}) → KHÔNG kịp.")
for a in sorted(ctx["alt_suppliers"], key=lambda x: x["lead_time_days"]):
    air = min(t["transit_days"] for t in ctx["transport_options"])
    eff = a["lead_time_days"] + air
    verdict = "KỊP" if eff <= s['critical_sla_days'] else "không kịp"
    print(f"- {a['supplier_id']}: lead {a['lead_time_days']}d + air {air}d = {eff}d vs SLA {s['critical_sla_days']}d → {verdict} (+{a['unit_cost_premium_pct']:.0f}%)")
print("→ Chọn NCC nhanh nhất KỊP SLA dù premium cao; chấp nhận HITL duyệt vượt ngân sách.")
