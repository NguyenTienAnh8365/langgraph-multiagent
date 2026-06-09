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
7. [Lifecycle của một MCP session](#7-lifecycle-của-một-mcp-session)
8. [Tool schema và protocol messages](#8-tool-schema-và-protocol-messages)
9. [Python SDK và FastMCP](#9-python-sdk-và-fastmcp)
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

MCP cần transport để client và server giao tiếp.

Các transport thường gặp:

```text
stdio
HTTP / Streamable HTTP
SSE trong một số triển khai/version cũ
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

Server chạy HTTP service.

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
```

## 6.3. SSE

Một số tài liệu/SDK/version cũ có SSE transport.

Khi triển khai mới, nên kiểm tra version MCP SDK đang dùng và transport được khuyến nghị hiện tại.

---

# 7. Lifecycle của một MCP session

Một session thường gồm:

```text
1. Client kết nối server
2. Initialize handshake
3. Client/server trao đổi capabilities
4. Client list tools/resources/prompts
5. Host/model quyết định gọi tool/resource/prompt
6. Server thực thi request
7. Server trả result hoặc error
8. Session đóng hoặc tiếp tục
```

Pseudo-flow:

```text
initialize
↓
list_tools
↓
call_tool
↓
tool_result
↓
more calls...
↓
close
```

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

# 9. Python SDK và FastMCP

MCP có Python SDK giúp tạo server/client.

`FastMCP` là abstraction tiện để định nghĩa server nhanh bằng decorator.

Ý tưởng:

```python
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("demo-server")

@mcp.tool()
def add(a: int, b: int) -> int:
    "Add two numbers."
    return a + b

if __name__ == "__main__":
    mcp.run()
```

Trong ví dụ:

```text
FastMCP tạo server
@mcp.tool() expose function thành MCP tool
mcp.run() chạy server
```

---

# 10. Code mẫu MCP Server tối giản

## 10.1. Server cộng hai số

```python
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("math-server")

@mcp.tool()
def add(a: int, b: int) -> int:
    "Add two integers and return the result."
    return a + b

@mcp.tool()
def multiply(a: int, b: int) -> int:
    "Multiply two integers and return the result."
    return a * b

if __name__ == "__main__":
    mcp.run()
```

Chạy:

```bash
python server.py
```

Server này phù hợp để test stdio transport.

## 10.2. RAG-style server giả lập

```python
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("rag-server")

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

if __name__ == "__main__":
    mcp.run()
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

Pseudo-client flow:

```python
# Pseudo-code
client = MCPClient(...)
await client.connect()
tools = await client.list_tools()
result = await client.call_tool("add", {"a": 1, "b": 2})
```

Trong thực tế, API cụ thể phụ thuộc SDK version.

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
[ ] HTTP cho remote/production
[ ] reverse proxy/auth nếu public
[ ] container isolation
[ ] secrets management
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
- MCP Specification: https://modelcontextprotocol.io/specification
- MCP Tools: https://modelcontextprotocol.io/specification/2025-06-18/server/tools
- MCP Python SDK: https://github.com/modelcontextprotocol/python-sdk
- MCP Python package: https://pypi.org/project/mcp/
- MCP GitHub organization: https://github.com/modelcontextprotocol
- FastMCP documentation: https://gofastmcp.com/
- AI SDK MCP Tools: https://ai-sdk.dev/docs/ai-sdk-core/mcp-tools
- Security discussion: https://arxiv.org/abs/2601.17549

---

*Cập nhật tài liệu: 2026-06-08*
