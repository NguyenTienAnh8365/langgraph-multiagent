# Tổng hợp MCP Server từ cơ bản đến triển khai

> Tài liệu này tập trung vào **Model Context Protocol (MCP)** và cách xây dựng **MCP Server** để cung cấp tools/resources/prompts cho AI application, agent harness, LangChain/LangGraph hoặc các client khác.

---

## Mục lục

1. [MCP là gì?](#1-mcp-là-gì)
2. [MCP giải quyết vấn đề gì?](#2-mcp-giải-quyết-vấn-đề-gì)
3. [Kiến trúc MCP: Host, Client, Server](#3-kiến-trúc-mcp-host-client-server)
4. [MCP Server là gì?](#4-mcp-server-là-gì)
5. [Tools, Resources, Prompts](#5-tools-resources-prompts)
6. [Transports: stdio, HTTP, SSE/Streamable HTTP](#6-transports-stdio-http-ssestreamable-http)
7. [Lifecycle: MCP đã trở thành stateless](#7-lifecycle-mcp-đã-trở-thành-stateless)
8. [Tool schema và protocol messages](#8-tool-schema-và-protocol-messages)
9. [Python SDK v2](#9-python-sdk-v2)
10. [Code mẫu MCP Server tối giản](#10-code-mẫu-mcp-server-tối-giản)
11. [MCP Client test server](#11-mcp-client-test-server)
12. [Tích hợp MCP với Agent Harness](#12-tích-hợp-mcp-với-agent-harness)
13. [Tích hợp MCP với LangChain/LangGraph/vLLM](#13-tích-hợp-mcp-với-langchainlanggraphvllm)
14. [Thiết kế MCP Server cho RAG/DB/File/OCR](#14-thiết-kế-mcp-server-cho-ragdbfileocr)
15. [Security và Trust Boundary](#15-security-và-trust-boundary)
16. [Error handling, retry, timeout](#16-error-handling-retry-timeout)
17. [Observability và logging](#17-observability-và-logging)
18. [Production checklist](#18-production-checklist)
19. [Troubleshooting](#19-troubleshooting)
20. [Tóm tắt tư duy thiết kế](#20-tóm-tắt-tư-duy-thiết-kế)
21. [Nguồn tham khảo](#21-nguồn-tham-khảo)

---

# 1. MCP là gì?

**MCP** là viết tắt của **Model Context Protocol**.

Đây là một giao thức mở dùng để chuẩn hóa cách AI applications kết nối với dữ liệu, công cụ và hệ thống bên ngoài.

Cách hiểu ngắn:

```text
MCP = chuẩn giao tiếp giữa AI application và external tools/data sources
```

Một ví dụ:

```text
AI Chat App / Agent
↓
MCP Client
↓
MCP Server
↓
Database / File system / API / Vector DB / Search service
```

Nếu không có MCP, mỗi tool thường cần integration riêng:

```text
Tool A → custom API
Tool B → custom SDK
Tool C → custom auth
Tool D → custom schema
```

Có MCP:

```text
AI app chỉ cần biết MCP protocol.
Nhiều tool/server có thể plug vào theo cùng chuẩn.
```

MCP thường được ví như:

```text
USB-C cho AI tools
```

---

# 2. MCP giải quyết vấn đề gì?

MCP giải quyết vấn đề tích hợp tool rời rạc trong AI application.

Trước MCP:

```text
Mỗi app phải tự viết connector riêng cho:
- database
- search
- file system
- browser
- API
- calendar
- code runner
- vector DB
```

Sau MCP:

```text
Mỗi capability được expose qua MCP server.
AI host/client gọi server theo cùng protocol.
```

MCP giúp:

```text
- chuẩn hóa tool interface
- tách agent logic khỏi tool implementation
- tái sử dụng server giữa nhiều AI app
- giảm custom integration
- dễ quản lý tool schema
- dễ thay backend mà không đổi agent nhiều
```

Nói ngắn:

```text
MCP không làm model thông minh hơn.
MCP giúp model/agent truy cập capability bên ngoài một cách chuẩn hóa hơn.
```

---

# 3. Kiến trúc MCP: Host, Client, Server

MCP có 3 khái niệm chính:

```text
Host
Client
Server
```

## 3.1. Host

Host là ứng dụng AI chính mà user tương tác.

Ví dụ:

```text
- Chat app
- IDE AI assistant
- Desktop AI app
- Agent platform
- LangGraph application
```

Host quản lý UI, user session, policy, permission và quyết định server nào được kết nối.

## 3.2. Client

MCP Client là thành phần bên trong host dùng để nói chuyện với MCP Server.

Một host có thể có nhiều MCP client:

```text
Host
├── MCP Client → File Server
├── MCP Client → Database Server
└── MCP Client → Search Server
```

## 3.3. Server

MCP Server expose capabilities:

```text
- tools
- resources
- prompts
```

Ví dụ:

```text
Database MCP Server
File MCP Server
RAG MCP Server
Git MCP Server
Calendar MCP Server
```

Sơ đồ:

```text
User
↓
Host Application
↓
MCP Client
↓
MCP Server
↓
External System
```

---

# 4. MCP Server là gì?

**MCP Server** là process/service cung cấp capability cho AI apps qua MCP.

Server có thể expose:

```text
Tools
Resources
Prompts
```

Ví dụ một RAG MCP Server có thể expose:

```text
Tool:
- rag_search(query, top_k)

Resource:
- document://law/123
- collection://legal

Prompt:
- legal_answer_prompt
```

MCP Server không nhất thiết chứa LLM.

Thường MCP Server chỉ làm:

```text
- nhận request từ client
- validate input
- gọi backend/tool thật
- trả output có cấu trúc
```

Ví dụ:

```text
LangGraph Node
↓
MCP Client
↓
rag_search tool trên MCP Server
↓
Qdrant/OpenSearch
↓
return chunks
```

---

# 5. Tools, Resources, Prompts

## 5.1. Tools

Tool là function mà model/agent có thể gọi để thực hiện hành động.

Ví dụ:

```text
search_docs(query)
query_database(sql)
read_file(path)
ocr_image(file_id)
send_email(to, subject, body)
```

Tool thường có:

```text
- name
- description
- input schema
- output
```

Tool dùng cho hành động hoặc computation.

Ví dụ tool schema:

```json
{
  "name": "rag_search",
  "description": "Search relevant documents for a query.",
  "inputSchema": {
    "type": "object",
    "properties": {
      "query": {"type": "string"},
      "top_k": {"type": "integer"}
    },
    "required": ["query"]
  }
}
```

## 5.2. Resources

Resource là dữ liệu/context có thể đọc.

Ví dụ:

```text
file://report.md
document://policy/abc
database://schema/public
collection://legal-corpus
```

Resource thường dùng cho:

```text
- đọc tài liệu
- xem schema
- lấy metadata
- expose context không phải action
```

Khác biệt:

```text
Tool = làm một hành động
Resource = cung cấp dữ liệu/context
```

## 5.3. Prompts

Prompt là template do server cung cấp để client/model dùng.

Ví dụ:

```text
summarize_document_prompt
legal_answer_prompt
sql_analysis_prompt
```

Prompt giúp chuẩn hóa cách gọi model cho một domain/task.

---

# 6. Transports: stdio, HTTP, SSE/Streamable HTTP

> **Phiên bản spec**: tài liệu này viết theo revision **2026-07-28**. Đây là bản sửa lớn
> nhất từ khi MCP ra đời — nếu bạn đọc tài liệu/blog viết theo `2025-06-18` hoặc
> `2025-11-25` thì phần transport và lifecycle đã khác hẳn (xem §6.4 và §7).

MCP cần transport để client và server giao tiếp.

Các transport thường gặp:

```text
stdio
Streamable HTTP
HTTP+SSE (transport cũ 2024-11-05, đã Deprecated)
```

## 6.1. stdio

Server chạy như subprocess, giao tiếp qua stdin/stdout.

Phù hợp cho:

```text
- local tools
- desktop app
- IDE assistant
- development
```

Ví dụ:

```text
Host starts MCP server process
↓
communicate via stdin/stdout
```

Ưu điểm:

```text
- đơn giản
- không cần mở port
- hợp local
```

Nhược điểm:

```text
- không phù hợp remote production lớn
- cần cẩn thận command execution
```

## 6.2. Streamable HTTP

Server expose **một endpoint HTTP duy nhất** (MCP endpoint) chỉ nhận POST.

```text
Client gửi mỗi JSON-RPC message = 1 HTTP POST
Server trả về hoặc:
  - application/json  → một JSON object
  - text/event-stream → SSE stream gắn với ĐÚNG request đó
                        (notifications/progress... rồi tới response cuối)
```

Phù hợp cho:

```text
- remote server
- production
- multi-client
- container deployment
```

Ưu điểm:

```text
- dễ deploy
- dễ monitor
- có thể thêm auth/reverse proxy
- stateless → scale ngang thoải mái, không cần sticky session
```

Header bắt buộc trên mỗi POST:

```text
MCP-Protocol-Version: 2026-07-28
Mcp-Method: tools/call
Mcp-Name: get_weather          (với tools/call, resources/read, prompts/get)
```

Mục đích: load balancer/gateway route và rate-limit được mà **không cần parse body**.
Server phải validate header khớp body, lệch thì trả `400` + JSON-RPC error `-32020`
(`HeaderMismatch`).

Muốn nhận notification dài hạn (list changed, resource updated) thì client mở một
stream riêng bằng request `subscriptions/listen` và opt-in đúng loại mình cần.

## 6.3. Những thứ đã bị GỠ khỏi Streamable HTTP (2026-07-28)

Đây là phần dễ sai nhất nếu đọc tài liệu cũ:

| Cơ chế cũ (2025-03-26 → 2025-11-25) | Trạng thái hiện tại |
|---|---|
| Session qua header `Mcp-Session-Id` (+ HTTP DELETE để đóng) | **Đã gỡ.** Server bỏ qua header này, không mint session |
| Standalone SSE stream mở bằng HTTP GET | **Đã gỡ.** GET/DELETE → `405 Method Not Allowed` |
| Server gửi JSON-RPC *request* ngược lên client trên SSE | **Đã gỡ.** Thay bằng MRTR (§7.3) |
| Resume stream bằng `Last-Event-ID` | **Đã gỡ.** Stream đứt là mất request, client phải gửi lại với request ID mới |
| `resources/subscribe` / `resources/unsubscribe` | Thay bằng `subscriptions/listen` |
| `ping`, `logging/setLevel`, `notifications/roots/list_changed` | **Đã gỡ** |

## 6.4. HTTP+SSE (transport 2024-11-05)

Deprecated từ `2025-03-26`, và từ `2026-07-28` được xếp chính thức vào trạng thái
**Deprecated** theo feature lifecycle policy (§7.5). Triển khai mới **không nên** dùng.

---

# 7. Lifecycle: MCP đã trở thành stateless

## 7.1. Không còn `initialize` handshake

Đây là thay đổi lớn nhất của revision `2026-07-28`.

Mô hình **cũ** (2024-11-05 → 2025-11-25):

```text
initialize                 ← handshake, thỏa thuận version + capabilities
notifications/initialized
↓
list_tools                 ← kết quả phụ thuộc session
↓
call_tool
↓
close session
```

Mô hình **hiện tại**:

```text
(không handshake)
↓
mỗi request TỰ MANG theo version + capabilities trong params._meta
↓
server xử lý độc lập từng request
```

Mỗi request giờ tự chứa ngữ cảnh của nó:

```json
{
  "jsonrpc": "2.0",
  "id": 1,
  "method": "tools/call",
  "params": {
    "name": "get_weather",
    "arguments": {"location": "Hanoi"},
    "_meta": {
      "io.modelcontextprotocol/protocolVersion": "2026-07-28",
      "io.modelcontextprotocol/clientInfo": {"name": "MyAgent", "version": "1.0.0"},
      "io.modelcontextprotocol/clientCapabilities": {}
    }
  }
}
```

```text
protocolVersion    → BẮT BUỘC, phải khớp header MCP-Protocol-Version
clientInfo         → SHOULD, client tự giới thiệu ở mỗi request
clientCapabilities → capabilities gửi kèm từng request, không thỏa thuận 1 lần nữa
logLevel           → io.modelcontextprotocol/logLevel, set log level THEO REQUEST
```

Server cũng SHOULD tự giới thiệu trong `_meta` của mỗi result
(`io.modelcontextprotocol/serverInfo`).

Version không hợp → server trả `UnsupportedProtocolVersionError` kèm danh sách version
nó hỗ trợ.

## 7.2. `server/discover`

Thay cho `initialize`, server **MUST** implement RPC `server/discover` để quảng bá:

```text
- các protocol version hỗ trợ
- capabilities
- identity
```

Client **MAY** gọi nó trước để chọn version, hoặc dùng như probe kiểm tra tương thích
ngược trên stdio.

## 7.3. MRTR — khi server cần hỏi ngược client

Trước đây server gửi request ngược lên client (`sampling/createMessage`,
`elicitation/create`, `roots/list`). Cơ chế đó **đã bị bỏ** vì không hợp với stateless.

Thay bằng **Multi Round-Trip Requests (MRTR)**:

```text
Client → POST tools/call (id: 1)
Server → InputRequiredResult (resultType: "input_required")
           inputRequests: [elicitation/create]
Client → thu thập thông tin từ user
Client → POST tools/call (id: 2)   ← gửi LẠI request gốc + inputResponses
Server → Final result
```

Kèm theo đó, **mọi result giờ có field `resultType` bắt buộc**:

```text
"complete"       → result bình thường
"input_required" → result tạm, cần client cung cấp thêm thông tin
```

Result từ server đời cũ (không có field này) thì client **MUST** coi như `"complete"`.

## 7.4. Extensions — phần chức năng tách khỏi core

Core protocol nay được giữ tối giản, phần còn lại chuyển thành **extension** opt-in,
negotiate qua field `extensions` trong `ClientCapabilities` / `ServerCapabilities`,
định danh kiểu reverse-DNS và **version độc lập với spec**:

| Extension | Dùng để |
|---|---|
| `io.modelcontextprotocol/tasks` | Chạy tác vụ dài bất đồng bộ: poll bằng `tasks/get`, gửi input giữa chừng bằng `tasks/update`, handle bền vững |
| MCP Apps | Server ship UI HTML tương tác (chart, form, video), host render trong iframe sandbox |
| Skills over MCP | Hướng dẫn có cấu trúc cho agent workflow, discover/consume qua MCP |

## 7.5. Feature lifecycle và những feature đang Deprecated

Spec nay có **deprecation policy** chính thức: mỗi feature có trạng thái
Active → Deprecated → Removed, và tối thiểu **12 tháng** giữa lúc deprecate và lúc
sớm nhất có thể xóa.

Đang ở trạng thái Deprecated (vẫn chạy được, nhưng **không nên** dùng cho triển khai mới):

| Feature | Nên thay bằng |
|---|---|
| **Roots** | Truyền thư mục/file qua tool parameter, resource URI, hoặc config của server |
| **Sampling** | Gọi thẳng API của LLM provider |
| **Logging** | Log ra `stderr` (stdio) hoặc dùng OpenTelemetry |
| HTTP+SSE transport | Streamable HTTP |
| OAuth 2.0 Dynamic Client Registration (RFC7591) | Client ID Metadata Documents |

## 7.6. Caching kết quả list

`tools/list`, `prompts/list`, `resources/list`, `resources/read`,
`resources/templates/list` nay trả thêm:

```text
ttlMs      → gợi ý thời gian client được cache (ms), giảm polling
cacheScope → "public" | "private", intermediary có được cache chung hay không
```

Ngoài ra server **SHOULD** trả tool theo **thứ tự ổn định** — vừa để client cache,
vừa để tăng tỉ lệ hit prompt cache của LLM.

Trong agent harness, MCP thường nằm ở tool execution layer.

---

# 8. Tool schema và protocol messages

MCP tool cần schema rõ để model/client biết cách gọi.

Tool cần:

```text
- tên duy nhất
- description rõ
- input schema JSON Schema
- output có cấu trúc hoặc text rõ
```

Nguyên tắc:

```text
Tool name nên ngắn, động từ rõ.
Description nên nói khi nào dùng tool.
Input schema không nên quá phức tạp.
Output nên machine-readable nếu agent cần xử lý tiếp.
```

Ví dụ tốt:

```text
rag_search
query_database
read_document
extract_entities
```

Ví dụ không tốt:

```text
do_stuff
process
run
helper
```

---

# 9. Python SDK v2

## 9.1. SDK v2 là bản stable hiện tại

Package `mcp` trên PyPI nay là **v2.x** — bản viết lại lớn để hỗ trợ spec `2026-07-28`
(và mọi revision cũ hơn). API đã đổi so với v1:

| v1 (cũ) | v2 (hiện tại) |
|---|---|
| `from mcp.server.fastmcp import FastMCP` | `from mcp.server import MCPServer` |
| `mcp = FastMCP("demo")` | `mcp = MCPServer("demo")` |
| client API riêng, verbose | `from mcp import Client` |

```text
⚠️ `pip install mcp` giờ cài 2.x.
   Nếu dự án còn code v1 và chưa muốn migrate, PHẢI pin: mcp>=1.28,<2
   Nhánh v1.x vẫn nhận bug fix + security patch nhưng không thêm tính năng.
```

## 9.2. Định nghĩa server bằng decorator

```python
from mcp.server import MCPServer

mcp = MCPServer("demo-server")

@mcp.tool()
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b

@mcp.resource("greeting://{name}")
def greeting(name: str) -> str:
    """Greet someone by name."""
    return f"Hello, {name}!"
```

Trong ví dụ:

```text
MCPServer tạo server
@mcp.tool()     expose function thành MCP tool
@mcp.resource() expose resource có URI template
```

Điểm đáng chú ý: **không phải viết JSON Schema**. Type hint `a: int, b: int` *chính là*
schema; docstring chính là description. Không có code parse request, validate, hay xử lý
protocol.

Chạy thử bằng MCP Inspector:

```bash
uv run mcp dev server.py
```

## 9.3. FastMCP 2.x là project khác

Đừng nhầm: `FastMCP` bản 2.x (gofastmcp.com) là một project riêng do cộng đồng phát
triển, không phải module trong SDK chính thức. SDK chính thức nay dùng `MCPServer`.

---

# 10. Code mẫu MCP Server tối giản

## 10.1. Server cộng hai số

```python
from mcp.server import MCPServer

mcp = MCPServer("math-server")

@mcp.tool()
def add(a: int, b: int) -> int:
    """Add two integers and return the result."""
    return a + b

@mcp.tool()
def multiply(a: int, b: int) -> int:
    """Multiply two integers and return the result."""
    return a * b
```

Chạy thử:

```bash
uv run mcp dev server.py
```

Server này phù hợp để test stdio transport.

## 10.2. RAG-style server giả lập

```python
from mcp.server import MCPServer

mcp = MCPServer("rag-server")

DOCS = [
    {"id": "doc1", "content": "LangGraph manages stateful workflows."},
    {"id": "doc2", "content": "LangChain helps build LLM applications."},
    {"id": "doc3", "content": "vLLM serves local LLMs efficiently."},
]

@mcp.tool()
def rag_search(query: str, top_k: int = 3) -> list[dict]:
    "Search documents relevant to a query."
    query_lower = query.lower()

    results = []
    for doc in DOCS:
        score = 1 if query_lower in doc["content"].lower() else 0
        results.append({
            "id": doc["id"],
            "content": doc["content"],
            "score": score,
        })

    results = sorted(results, key=lambda x: x["score"], reverse=True)
    return results[:top_k]
```

---

# 11. MCP Client test server

Khi build MCP server, cần test:

```text
- list tools
- call tool
- validate schema
- error handling
```

SDK v2 dùng chung một class `Client` cho mọi cách kết nối:

```python
import asyncio
from mcp import Client
from server import mcp

async def main() -> None:
    async with Client(mcp) as client:
        result = await client.call_tool("add", {"a": 1, "b": 2})
        print(result.structured_content)   # {'result': 3}

asyncio.run(main())
```

`Client` nhận được nhiều kiểu target:

```text
Client(mcp)                            → nối thẳng vào object server, KHÔNG qua transport
                                         (cực hợp để viết unit test)
Client("http://localhost:8000/mcp")    → server remote qua Streamable HTTP
Client(<stdio subprocess>)             → server chạy dạng subprocess
```

Điểm hay: đổi target mà **không phải sửa code gọi tool**. Test in-memory rồi deploy
remote dùng đúng một đoạn logic.

Nguyên tắc test:

```text
1. Tool có xuất hiện trong list_tools không?
2. Tool description có đúng không?
3. Input hợp lệ chạy được không?
4. Input sai trả lỗi rõ không?
5. Output có đúng schema mong muốn không?
```

---

# 12. Tích hợp MCP với Agent Harness

Trong agent harness, MCP nằm ở tool execution layer.

Sơ đồ:

```text
Agent Harness
├── Model
├── Prompt
├── State
├── Memory
├── Tool Registry
│   └── MCP Client
│       └── MCP Server
└── Validator
```

Flow:

```text
Model quyết định cần gọi tool
↓
Harness kiểm tra tool permission/schema
↓
MCP Client gọi MCP Server
↓
MCP Server chạy backend
↓
Result trả về harness
↓
Harness đưa result lại cho model hoặc state
```

Quan trọng:

```text
Model không nên gọi server trực tiếp.
Harness phải đứng giữa để kiểm soát.
```
### MCP tool vs tool nội bộ

Khác biệt gốc không phải “dùng chung vs riêng” mà là ranh giới process và chuẩn giao tiếp. “Dùng chung được” chỉ là hệ quả của hai thứ đó.

| Khía cạnh | Tool nội bộ | MCP tool |
| --- | --- | --- |
| Sống ở đâu | Cùng process với agent (một hàm @tool) | Process/server riêng, gọi qua protocol (JSON-RPC qua stdio/HTTP) |
| Ai dùng được | Chỉ agent/app đó | Mọi client nói được MCP: agent của bạn, Claude Desktop, IDE, agent team khác |
| Chuẩn hóa | Theo framework (LangChain tool, function-calling) | Chuẩn mở MCP — đổi client không phải viết lại |
| Deploy | Ship kèm agent | Deploy / scale / cấp quyền độc lập |
| Ngôn ngữ | Cùng ngôn ngữ với agent | Server viết bằng ngôn ngữ nào cũng được |

Model thấy hai loại y hệt nhau.

Dù nội bộ hay MCP, model chỉ thấy một tool có name + description + input schema. Model không biết tool nằm trong process hay ở server xa — khác biệt thuần túy là chuyện kiến trúc/engineering.

### MCP tool hay bị bọc thành tool nội bộ

Wrap `mcp_client.call_tool(...)` vào một `@tool` (xem §13). Từ góc nhìn harness, MCP tool trở thành tool nội bộ gọi ra ngoài — hai khái niệm không loại trừ nhau.

### Chọn tool nội bộ khi

- Logic riêng của agent này
- Đơn giản
- Không cần chia sẻ
- Muốn latency thấp (gọi hàm trực tiếp, không qua network/IPC)

### Chọn MCP khi

- Capability cần tái sử dụng nhiều app/team
- Tích hợp bên thứ ba (GitHub, filesystem, DB server có sẵn)
- Cần tách quyền/deploy riêng
- Server khác ngôn ngữ

Câu chốt: tool nội bộ tối ưu cho tốc độ + sự đơn giản; MCP tối ưu cho tái sử dụng + ranh giới tin cậy rõ ràng. Một harness hoàn toàn có thể trộn cả hai.
---

# 13. Tích hợp MCP với LangChain/LangGraph/vLLM

## 13.1. LangChain

LangChain agent có thể dùng MCP tools bằng cách wrap MCP client call thành LangChain tool.

Ý tưởng:

```python
from langchain.tools import tool

@tool
async def rag_search_tool(query: str, top_k: int = 5) -> list[dict]:
    "Search documents through MCP RAG server."
    return await mcp_client.call_tool(
        "rag_search",
        {"query": query, "top_k": top_k}
    )
```

Sau đó:

```python
agent = create_agent(
    model=llm,
    tools=[rag_search_tool],
    system_prompt="Use rag_search_tool when external documents are needed."
)
```

## 13.2. LangGraph

Trong LangGraph, MCP call thường nằm trong node.

```python
async def rag_node(state):
    result = await mcp_client.call_tool(
        "rag_search",
        {
            "query": state["user_query"],
            "top_k": 5,
        }
    )

    return {
        "rag_evidence": result
    }
```

LangGraph kiểm soát:

```text
- node order
- retry
- fallback
- checkpoint
- state update
```

MCP chỉ thực thi tool.

## 13.3. vLLM

vLLM không trực tiếp liên quan MCP.

vLLM phục vụ model:

```text
Agent Harness → vLLM → local LLM
```

MCP phục vụ tools:

```text
Agent Harness → MCP Server → external tools/data
```

Kết hợp:

```text
LangGraph/LangChain Harness
├── calls vLLM for model reasoning
└── calls MCP server for tool execution
```

---

# 14. Thiết kế MCP Server cho RAG/DB/File/OCR

## 14.1. RAG MCP Server

Tools:

```text
rag_search(query, top_k, filters)
get_document(doc_id)
list_collections()
```

Resources:

```text
collection://legal
document://doc_id
```

Output `rag_search` nên có:

```json
{
  "id": "chunk_id",
  "content": "...",
  "score": 0.87,
  "source": "...",
  "metadata": {}
}
```

## 14.2. Database MCP Server

Tools:

```text
get_schema()
run_readonly_query(sql)
explain_query(sql)
```

Quan trọng:

```text
- chỉ cho read-only mặc định
- chặn destructive SQL
- validate query
- timeout
- row limit
- audit log
```

## 14.3. File MCP Server

Tools:

```text
list_files(path)
read_file(path)
write_file(path, content)
```

Cần:

```text
- sandbox root
- path traversal protection
- permission
- max file size
```

## 14.4. OCR MCP Server

Tools:

```text
ocr_image(file_id)
ocr_pdf(file_id)
get_ocr_status(job_id)
```

Cần:

```text
- async job nếu file lớn
- progress reporting
- output text + layout metadata
- timeout/fallback
```

---

# 15. Security và Trust Boundary

MCP mở rộng khả năng agent, nên cũng mở rộng attack surface.

Rủi ro:

```text
- prompt injection qua tool/resource
- tool poisoning
- malicious MCP server
- data exfiltration
- command injection
- path traversal
- unsafe stdio command
- over-permissioned tools
- implicit trust giữa nhiều server
```

Nguyên tắc bảo mật:

```text
1. Không tin tool output tuyệt đối.
2. Không expose tool nguy hiểm nếu không cần.
3. Dùng allowlist tool.
4. Tách quyền theo user/tenant.
5. Validate input tool.
6. Sanitize file path/query.
7. Dùng timeout và resource limits.
8. Audit mọi tool call.
9. Dùng human approval cho side effects.
10. Không chạy MCP server lạ với quyền cao.
```

Với stdio server, cần rất cẩn thận command config:

```text
Không để user input trực tiếp thành shell command.
Không chạy server không rõ nguồn gốc.
```

## 15.1. Yêu cầu bảo mật của transport Streamable HTTP

Spec quy định rõ (MUST/SHOULD):

```text
1. Server MUST validate header `Origin` → chặn DNS rebinding.
   Origin sai → trả 403 Forbidden.
2. Chạy local thì SHOULD bind 127.0.0.1, KHÔNG bind 0.0.0.0.
3. SHOULD có authentication cho mọi connection.
4. Server MUST reject khi header không khớp body (-32020 HeaderMismatch)
   → chống trường hợp load balancer route theo header còn server thực thi theo body.
```

Điểm 4 đáng chú ý về mặt tư duy: khi header được mirror ra để intermediary route,
header và body trở thành **hai nguồn sự thật**. Không validate là mở ra lỗ hổng.

## 15.2. Authorization đã siết thêm

```text
- Authorization server SHOULD trả tham số `iss` (RFC 9207);
  client MUST validate `iss` trước khi đổi authorization code.
- Client credentials gắn với authorization server đã cấp:
  MUST lưu theo issuer, MUST NOT dùng lại với AS khác, phải re-register khi AS đổi.
- Dynamic Client Registration (RFC7591) đã Deprecated,
  ưu tiên Client ID Metadata Documents.
- Client MUST khai `application_type` khi DCR để tránh xung đột redirect URI.
```

---

# 16. Error handling, retry, timeout

MCP Server nên trả lỗi rõ.

Các lỗi thường gặp:

```text
- invalid input
- tool not found
- permission denied
- timeout
- backend unavailable
- resource not found
- schema validation failed
```

Tool nên có timeout:

```python
import asyncio

async def call_backend_with_timeout():
    return await asyncio.wait_for(
        backend_call(),
        timeout=10
    )
```

Harness nên xử lý:

```text
- retry lỗi tạm thời
- fallback khi server down
- ghi error vào state
- không retry side effect mù quáng
```

---

# 17. Observability và logging

MCP Server nên log:

```text
- request id
- tool name
- user/session nếu có
- input metadata
- latency
- success/failure
- error type
- output size
```

Không nên log dữ liệu nhạy cảm raw nếu không cần.

Metrics hữu ích:

```text
- tool calls per minute
- latency per tool
- error rate
- timeout rate
- payload size
- backend dependency health
```

Với production:

```text
- /health endpoint nếu HTTP
- structured logs
- tracing
- audit log cho side effects
```

---

# 18. Production checklist

## 18.1. Tool design

```text
[ ] Tool name rõ
[ ] Description rõ
[ ] Input schema đơn giản
[ ] Output có cấu trúc
[ ] Error rõ ràng
```

## 18.2. Security

```text
[ ] Tool allowlist
[ ] Permission theo user/role
[ ] Sandbox file system
[ ] Read-only mặc định cho DB
[ ] Không shell command nguy hiểm
[ ] Human approval cho side effects
```

## 18.3. Runtime

```text
[ ] Timeout
[ ] Retry hợp lý
[ ] Rate limit
[ ] Health check
[ ] Metrics
[ ] Logging
```

## 18.4. Deployment

```text
[ ] stdio cho local/dev
[ ] Streamable HTTP cho remote/production
[ ] validate Origin header
[ ] bind 127.0.0.1 khi chạy local
[ ] reverse proxy/auth nếu public
[ ] container isolation
[ ] secrets management
[ ] không phụ thuộc session affinity (protocol đã stateless → scale ngang tự do)
[ ] trả ttlMs/cacheScope hợp lý cho các endpoint list
```

## 18.5. Agent integration

```text
[ ] Harness kiểm soát tool call
[ ] Tool output không được tin tuyệt đối
[ ] Validator kiểm tra kết quả
[ ] Fallback khi MCP server lỗi
[ ] Trace tool calls
```

---

# 19. Troubleshooting

## 19.1. Client không thấy tool

Kiểm tra:

```text
- server đã chạy chưa?
- tool có decorator chưa?
- server config đúng chưa?
- transport đúng chưa?
- list_tools có trả tool không?
```

## 19.2. Tool input sai schema

Cách xử lý:

```text
- kiểm tra type hints
- kiểm tra docstring
- dùng Pydantic nếu cần
- giảm độ phức tạp input schema
```

## 19.3. Server treo

Nguyên nhân:

```text
- backend call không timeout
- tool chạy quá lâu
- deadlock async
- subprocess bị kẹt
```

Cách xử lý:

```text
- thêm timeout
- async đúng cách
- log start/end tool
- tách job dài thành async job
```

## 19.4. Permission lỗi

Cần kiểm tra:

```text
- user role
- server env/secrets
- path/file permissions
- DB credential
```

## 19.5. Output quá dài

Cách xử lý:

```text
- giới hạn top_k
- pagination
- summarize
- return metadata + resource URI thay vì full content
```

---

# 20. Tóm tắt tư duy thiết kế

## 20.1. MCP là gì?

```text
MCP = chuẩn giao tiếp giữa AI application và external tools/data.
```

## 20.2. MCP Server là gì?

```text
MCP Server = service expose tools/resources/prompts cho AI host/client.
```

## 20.3. MCP nằm ở đâu?

```text
LangChain/LangGraph/Agent Harness
↓
MCP Client
↓
MCP Server
↓
External system
```

## 20.4. MCP không phải gì?

```text
MCP không phải LLM.
MCP không phải toàn bộ agent.
MCP không thay thế LangGraph.
MCP không tự đảm bảo an toàn nếu không thiết kế permission/guardrails.
```

## 20.5. Nguyên tắc thực tế

```text
- MCP Server nên làm một nhóm capability rõ ràng.
- Tool schema phải đơn giản và rõ.
- Output nên có cấu trúc.
- Tool có side effect phải có approval/audit/idempotency.
- Agent harness phải kiểm soát tool call.
- Không tin tool output tuyệt đối.
- Dùng stdio cho local/dev, HTTP cho remote/production.
- Luôn có timeout, logging, metrics.
```

## 20.6. Câu chốt

```text
MCP Server là lớp chuẩn hóa capability bên ngoài model.
Nó giúp agent gọi tool/data source một cách thống nhất, nhưng chất lượng và độ an toàn vẫn phụ thuộc vào harness, permission, validation và deployment.
```

---

# 21. Nguồn tham khảo

- MCP Introduction: https://modelcontextprotocol.io/docs/getting-started/intro
- **Specification 2026-07-28**: https://modelcontextprotocol.io/specification/2026-07-28
- **Key Changes (changelog)**: https://modelcontextprotocol.io/specification/2026-07-28/changelog
- Streamable HTTP transport: https://modelcontextprotocol.io/specification/2026-07-28/basic/transports/streamable-http
- Multi Round-Trip Requests: https://modelcontextprotocol.io/specification/2026-07-28/basic/patterns/mrtr
- Extensions overview: https://modelcontextprotocol.io/extensions/overview
- Feature lifecycle & deprecation policy: https://modelcontextprotocol.io/community/feature-lifecycle
- Deprecated features registry: https://modelcontextprotocol.io/specification/2026-07-28/deprecated
- **Python SDK v2 docs**: https://py.sdk.modelcontextprotocol.io/
- Python SDK — What's new in v2: https://py.sdk.modelcontextprotocol.io/whats-new/
- Python SDK — Migration guide: https://py.sdk.modelcontextprotocol.io/migration/
- MCP Python SDK repo: https://github.com/modelcontextprotocol/python-sdk
- MCP Python package: https://pypi.org/project/mcp/
- FastMCP 2.x (project cộng đồng, khác SDK chính thức): https://gofastmcp.com/

---

*Cập nhật tài liệu: 2026-08-03 — đối chiếu spec MCP `2026-07-28` và Python SDK v2.0.0*

*Thay đổi so với bản 2026-06-08 (viết theo spec `2025-06-18`): §6 viết lại transport
(bỏ session/GET stream/resumability), §7 viết lại toàn bộ lifecycle (bỏ `initialize`,
thêm `server/discover`, MRTR, extensions, deprecation policy), §9–§11 đổi sang SDK v2
(`MCPServer` / `Client` thay cho `FastMCP`), §15 thêm yêu cầu bảo mật transport và
authorization.*
