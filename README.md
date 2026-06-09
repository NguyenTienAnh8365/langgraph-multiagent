# Supply Chain Control Tower — Multi-Agent (LangGraph, simulation-first)

Hệ multi-agent điều phối ứng phó gián đoạn chuỗi cung ứng. **Iteration 1**: dựng
tầng *kết nối* (connectors) + *mô phỏng luồng* (world engine có clock & sự kiện),
chạy theo mô hình **control tower** liên tục. Chưa nối hệ thống thật.

## Kiến trúc

```
world/        # MÔ PHỎNG: ground-truth + clock (step theo ngày) + event timeline
connectors/   # KẾT NỐI: ERP / WMS / TMS / SupplierPortal / DemandPlanning
              #   (mock đọc world; mai sau trỏ vào SAP/TMS thật, agent KHÔNG đổi)
agents/       # LangGraph nodes: số liệu tính bằng Python, LLM lo diễn giải/kế hoạch
graph.py      # Orchestrator → fan-out 4 specialist → Aggregate → Risk → Planner → Validator → Final
control_tower.py  # vòng lặp: step world → có sự kiện thì chạy graph → áp quyết định
```

Nguyên tắc: **deterministic dùng Python, reasoning dùng LLM**. Nhờ vậy chạy được
offline (mock LLM) mà luồng vẫn đúng số; bật vLLM chỉ làm narrative/kế hoạch giàu hơn.

## Chạy

```powershell
# mock LLM (offline, mặc định)
.venv\Scripts\python.exe main.py

# dùng model thật
$env:SCM_LLM_MODE = "vllm"; .venv\Scripts\python.exe main.py

# bật tool-calling: specialist agent TỰ gọi tool để lấy dữ liệu
$env:SCM_AGENT_MODE = "tool_calling"; .venv\Scripts\python.exe main.py
```

Cấu hình qua biến môi trường — xem `.env.example`.

### Hai chế độ agent (`SCM_AGENT_MODE`)

| Mode | Cách lấy dữ liệu | Số liệu | Dùng khi |
|---|---|---|---|
| `deterministic` (default) | control tower nhét sẵn `context` | Python tính | mô phỏng luồng nhanh, ổn định |
| `tool_calling` | agent tự gọi `@tool` (mock giả lập / vLLM thật `bind_tools`) | vẫn chốt bằng Python (robust) | nghiên cứu hành vi tool-use |

Connector được bọc thành LangChain tools trong [src/scm/tools.py](src/scm/tools.py); mỗi
vai trò chỉ thấy subset tool liên quan (`ROLE_TOOLS`). Vòng tool-calling ở
[src/scm/llm.py](src/scm/llm.py) (`run_agent`).

## Kịch bản seed

Bão tắc cảng Hải Phòng làm PO 3000 của NCC chính (NCC-A) trễ +14 ngày, đúng mùa
Q4 nhu cầu +30%. Khách A trọng yếu (SLA 14 ngày, 900 đv). Control tower phát hiện
thiếu khẩn theo SLA → đề xuất nguồn thay thế + vận tải nhanh → cổng phê duyệt HITL
(khi vượt ngân sách / thủng safety stock) → đặt PO bổ sung → tồn kho phục hồi.
```
