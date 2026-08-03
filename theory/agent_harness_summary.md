# Tổng hợp Agent Harness từ cơ bản đến thiết kế hệ Agent

> Tài liệu này tập trung vào khái niệm **Agent Harness**: lớp hạ tầng bao quanh model để biến một LLM thành agent có thể làm việc thật sự. Nội dung được viết theo hướng thực dụng, liên hệ với LangChain, LangGraph, vLLM và MCP.

---

## Mục lục

1. [Agent Harness là gì?](#1-agent-harness-là-gì)
2. [Vì sao gần đây Agent Harness quan trọng?](#2-vì-sao-gần-đây-agent-harness-quan-trọng)
3. [Agent = Model + Harness](#3-agent--model--harness)
4. [Model, Agent, Harness khác nhau thế nào?](#4-model-agent-harness-khác-nhau-thế-nào)
5. [Các thành phần chính của Agent Harness](#5-các-thành-phần-chính-của-agent-harness)
6. [Agent loop](#6-agent-loop)
7. [Context layer](#7-context-layer)
8. [Tool layer](#8-tool-layer)
9. [Memory và state layer](#9-memory-và-state-layer)
10. [Planning, routing và orchestration](#10-planning-routing-và-orchestration)
11. [Verification, guardrails và validation](#11-verification-guardrails-và-validation)
12. [Fault tolerance, retry và fallback](#12-fault-tolerance-retry-và-fallback)
13. [Observability: logs, traces, metrics](#13-observability-logs-traces-metrics)
14. [Harness trong LangChain](#14-harness-trong-langchain)
15. [Harness trong LangGraph](#15-harness-trong-langgraph)
16. [vLLM và MCP nằm ở đâu trong Harness?](#16-vllm-và-mcp-nằm-ở-đâu-trong-harness)
17. [Các kiểu Agent Harness](#17-các-kiểu-agent-harness)
18. [Thiết kế Harness cho hệ local agent](#18-thiết-kế-harness-cho-hệ-local-agent)
19. [Những lỗi thường gặp khi thiết kế Harness](#19-những-lỗi-thường-gặp-khi-thiết-kế-harness)
20. [Checklist thiết kế Agent Harness](#20-checklist-thiết-kế-agent-harness)
21. [Code mẫu tối giản](#21-code-mẫu-tối-giản)
22. [Tóm tắt tư duy thiết kế](#22-tóm-tắt-tư-duy-thiết-kế)
23. [Nguồn tham khảo](#23-nguồn-tham-khảo)

---

# 1. Agent Harness là gì?

**Agent Harness** là lớp phần mềm bao quanh LLM để biến model từ một hệ thống sinh token thành một agent có thể làm việc.

Nếu model chỉ làm:

```text
input tokens → output tokens
```

thì agent harness làm:

```text
nhận task
→ tạo context
→ gọi model
→ cho model chọn hành động
→ gọi tool
→ đọc kết quả tool
→ cập nhật state/memory
→ kiểm tra lỗi
→ retry/fallback nếu cần
→ dừng khi hoàn thành
→ trả kết quả cuối
```

Cách hiểu ngắn:

```text
Agent Harness = hạ tầng vận hành quanh model.
```

Nó không phải là model. Nó cũng không nhất thiết là một framework cụ thể. Nó là toàn bộ runtime/scaffolding giúp model hoạt động như một agent.

---

# 2. Vì sao gần đây Agent Harness quan trọng?

Trước đây nhiều người đánh giá agent chủ yếu theo model:

```text
Model A mạnh hơn model B
```

Nhưng với agent thật, năng lực không chỉ phụ thuộc vào model. Nó còn phụ thuộc vào:

```text
- context được đưa vào model
- tool được expose
- cách gọi tool
- memory
- state
- retry/fallback
- verifier
- permission
- sandbox
- logging/tracing
- stopping condition
```

Vì vậy, năng lực agent nên được hiểu là:

```text
Agent capability = model capability + harness quality
```

Một model mạnh nhưng harness kém có thể:

```text
- gọi sai tool
- bịa kết quả tool
- quên context
- lặp vô hạn
- không phục hồi khi lỗi
- không kiểm soát quyền
- không biết dừng
```

Một model vừa phải nhưng harness tốt có thể:

```text
- dùng tool đúng lúc
- lưu state rõ ràng
- validate output
- retry/fallback
- tránh tool nguy hiểm
- trace/debug tốt
```

---

# 3. Agent = Model + Harness

Công thức quan trọng:

```text
Agent = Model + Harness
```

Trong đó:

```text
Model:
- sinh token
- reasoning
- chọn action
- viết câu trả lời

Harness:
- prompt
- tools
- tool execution
- state
- memory
- context management
- retry/fallback
- validation
- logging
- permission
- sandbox
- streaming
```

Ví dụ:

```text
LLM hỏi:
"Tôi cần biết thời tiết Hà Nội."

Nếu chỉ có model:
→ model có thể đoán.

Nếu có harness:
→ model gọi weather tool
→ tool trả dữ liệu
→ model dùng dữ liệu để trả lời.
```

Câu chốt:

```text
Model chứa năng lực ngôn ngữ.
Harness biến năng lực đó thành hành động có kiểm soát.
```

---

# 4. Model, Agent, Harness khác nhau thế nào?

| Khái niệm | Vai trò |
|---|---|
| Model | Sinh token, reasoning, chọn hành động |
| Prompt | Hướng dẫn model |
| Tool | Năng lực bên ngoài model |
| Memory | Nhớ thông tin qua thời gian |
| State | Trạng thái hiện tại của workflow |
| Orchestrator | Điều phối bước tiếp theo |
| Middleware | Can thiệp trước/sau model/tool |
| Guardrail | Kiểm soát an toàn/chất lượng |
| Harness | Gói tất cả phần trên thành runtime agent |
| Agent | Model + Harness |

Ví dụ ẩn dụ:

```text
Model = động cơ
Harness = xe hoàn chỉnh: khung, bánh, phanh, hộp số, cảm biến, bảng điều khiển
Agent = xe có thể chạy được
```

---

# 5. Các thành phần chính của Agent Harness

Một harness thực tế thường gồm:

```text
1. Input layer
2. Context layer
3. Prompt layer
4. Model interface
5. Planning/routing layer
6. Tool layer
7. Execution loop
8. State/memory layer
9. Verification/validation layer
10. Error recovery layer
11. Permission/safety layer
12. Observability layer
13. Output layer
```

Sơ đồ:

```text
User Input
↓
Input Validation
↓
Context Builder
↓
Prompt / Messages
↓
Model
↓
Action Decision
├── Tool Call
│   ↓
│ Tool Execution
│   ↓
│ Observation
│   ↓
│ State Update
└── Final Answer
↓
Validation
↓
Output
↓
Trace / Memory / Logs
```

---

# 6. Agent loop

Agent loop là vòng lặp cơ bản của agent.

```text
while not done:
    build context
    call model
    if model requests tool:
        execute tool
        append observation
    else:
        return final answer
```

Pseudo-code:

```python
state = {
    "messages": [],
    "tool_results": [],
    "final_answer": None,
}

while True:
    context = build_context(state)
    model_output = call_model(context)

    if model_output.has_tool_call:
        tool_result = execute_tool(model_output.tool_call)
        state["tool_results"].append(tool_result)
        state["messages"].append(tool_result)
        continue

    state["final_answer"] = model_output.content
    break
```

Harness phải quản lý:

```text
- context trong mỗi vòng
- tool nào được gọi
- tool input có hợp lệ không
- tool output đưa lại cho model thế nào
- dừng khi nào
- giới hạn số vòng
- lỗi thì làm gì
```

---

# 7. Context layer

Context layer quyết định model nhìn thấy gì.

Đây là một trong những phần quan trọng nhất của harness.

Context có thể gồm:

```text
- system prompt
- user message
- conversation history
- memory liên quan
- tool descriptions
- retrieved documents
- current state
- constraints
- output schema
```

Nếu context quá ít:

```text
model thiếu thông tin
```

Nếu context quá nhiều:

```text
model bị nhiễu, tốn token, chậm, dễ lạc hướng
```

Harness tốt cần context engineering:

```text
- trim history
- summarize old messages
- retrieve relevant memory
- inject only needed tools
- keep evidence compact
- separate instructions from data
- avoid dumping everything into prompt
```

Ví dụ context builder:

```python
def build_context(state):
    return [
        {"role": "system", "content": state["system_prompt"]},
        *state["recent_messages"],
        {"role": "user", "content": state["user_query"]},
        {"role": "system", "content": f"Relevant context:\n{state['retrieved_context']}"},
    ]
```

---

# 8. Tool layer

Tool layer là phần cho agent tương tác với thế giới ngoài model.

Tool có thể là:

```text
- search
- database query
- file read/write
- calculator
- OCR
- browser
- code execution
- API call
- report generation
```

Harness phải quản lý tool ở nhiều mức:

```text
1. Tool schema
2. Tool permission
3. Tool selection
4. Tool execution
5. Tool timeout
6. Tool error handling
7. Tool output formatting
8. Tool audit log
```

Tool tốt cần:

```text
- tên rõ
- input schema rõ
- output có cấu trúc
- docstring rõ
- lỗi rõ ràng
- timeout
```

Ví dụ:

```python
from langchain.tools import tool

@tool
def search_docs(query: str, top_k: int = 5) -> list[dict]:
    "Search documents and return top-k relevant chunks."
    return [
        {"id": "chunk_1", "content": "...", "score": 0.87}
    ]
```

Không nên expose tool nguy hiểm trực tiếp:

```text
- delete_file
- run_shell
- send_email
- update_database
```

Nếu cần, phải có:

```text
- permission check
- human approval
- sandbox
- idempotency
- audit log
```

---

# 9. Memory và state layer

## 9.1. State

State là trạng thái hiện tại của agent/workflow.

Ví dụ:

```python
state = {
    "user_query": "...",
    "messages": [],
    "tool_results": [],
    "retrieved_docs": [],
    "draft_answer": "",
    "validation": {},
    "final_answer": "",
    "errors": [],
}
```

State dùng cho:

```text
- giao tiếp giữa các bước
- lưu kết quả tool
- kiểm soát loop
- retry/fallback
- checkpoint/resume
```

## 9.2. Short-term memory

Short-term memory là memory trong một conversation/thread.

Ví dụ:

```text
- lịch sử hội thoại gần đây
- câu hỏi trước
- tool result trước
- current task state
```

## 9.3. Long-term memory

Long-term memory là memory dùng qua nhiều phiên.

Ví dụ:

```text
- user preference
- project context
- prior accepted decisions
- style trả lời
```

Harness phải quyết định:

```text
- nhớ gì
- quên gì
- khi nào retrieve memory
- khi nào save memory
- memory nào đưa vào prompt
```

Không nên lưu mọi thứ vào long-term memory.

---

# 10. Planning, routing và orchestration

Harness có thể có planning/routing layer.

Routing trả lời:

```text
Task này đi theo workflow nào?
Tool nào cần dùng?
Agent/subgraph nào xử lý?
```

Planning trả lời:

```text
Task này cần những bước nào?
```

Ví dụ route:

```python
def route_task(query: str) -> str:
    if "database" in query:
        return "sql_workflow"
    if "file" in query:
        return "file_workflow"
    return "general_workflow"
```

Agent harness đơn giản có thể không cần planner. Nhưng harness phức tạp thường có:

```text
- supervisor
- planner
- router
- worker agents
- validator
```

Trong LangGraph, orchestration được biểu diễn bằng:

```text
StateGraph
nodes
edges
conditional edges
subgraphs
```

---

# 11. Verification, guardrails và validation

Agent không nên được tin tuyệt đối.

Harness cần kiểm tra:

```text
- output có đúng schema không?
- tool input có hợp lệ không?
- câu trả lời có bám evidence không?
- có citation không?
- có gọi tool trái phép không?
- có vượt quyền không?
- có lỗi policy không?
```

Các dạng validation:

```text
1. Schema validation
2. Citation validation
3. Tool permission validation
4. Output safety validation
5. Consistency check
6. Human review
```

Ví dụ validation result:

```python
{
    "valid": False,
    "issues": [
        {
            "type": "missing_evidence",
            "claim": "..."
        }
    ],
    "next_action": "retrieve_more"
}
```

Guardrail tốt không chỉ chặn output cuối. Nó nên kiểm soát cả:

```text
- input
- tool selection
- tool execution
- intermediate state
- final output
```

---

# 12. Fault tolerance, retry và fallback

Agent thật cần chịu lỗi.

Các lỗi thường gặp:

```text
- model timeout
- tool timeout
- tool input sai
- JSON parse lỗi
- retrieval rỗng
- database lỗi
- model gọi sai tool
- loop quá lâu
```

Harness nên có:

```text
1. Retry
2. Fallback
3. Timeout
4. Error state
5. Checkpoint/resume
6. Human escalation
```

Ví dụ retry:

```python
for attempt in range(3):
    try:
        result = call_tool(input)
        break
    except TimeoutError:
        if attempt == 2:
            raise
```

Ví dụ fallback:

```text
Graph query lỗi → dùng RAG-only
LLM validator lỗi → dùng rule-based validator
Main model lỗi → dùng backup model
```

Ví dụ error state:

```python
state["errors"].append({
    "node": "retriever",
    "error": "timeout",
    "recoverable": True
})
```

---

# 13. Observability: logs, traces, metrics

Harness không thể production nếu không quan sát được.

Cần log/trace:

```text
- user input
- model calls
- tool calls
- tool inputs
- tool outputs
- errors
- retries
- fallback
- token usage
- latency
- final output
```

Metrics quan trọng:

```text
- latency per step
- tool error rate
- model error rate
- average tool calls per task
- token usage
- retry count
- fallback rate
- validation failure rate
```

Trace giúp trả lời:

```text
Tại sao agent trả lời sai?
Tool nào được gọi?
Context nào được đưa vào model?
Model đã nhận output tool chưa?
Validator có chạy không?
```

---

# 14. Harness trong LangChain

Trong LangChain, `create_agent(...)` có thể xem là một prebuilt agent harness.

Nó quản lý:

```text
- model binding
- messages state
- system prompt
- tool schemas
- tool calling loop
- tool execution
- middleware
- structured output nếu cấu hình
- streaming nếu dùng
- memory nếu dùng checkpointer
```

Ví dụ:

```python
from langchain.agents import create_agent
from langchain.tools import tool

@tool
def search(query: str) -> str:
    "Search for information."
    return "Search result..."

agent = create_agent(
    model="openai:gpt-5.4",
    tools=[search],
    system_prompt="You are a helpful assistant."
)

result = agent.invoke({
    "messages": [
        {"role": "user", "content": "Search about agent harness."}
    ]
})
```

LangChain phù hợp khi:

```text
- muốn harness nhanh
- agent loop tương đối chuẩn
- tool calling không quá phức tạp
- cần middleware/structured output/memory
```

## 14.1. Middleware là điểm mở rộng harness

`create_agent` không phải hộp đen: **middleware** chính là chỗ bạn chen logic harness
của mình vào agent loop, qua 6 hook:

```text
before_agent      → 1 lần, trước khi agent chạy
before_model      → trước MỖI lần gọi model
wrap_model_call   → BỌC quanh mỗi lần gọi model
wrap_tool_call    → BỌC quanh mỗi lần gọi tool
after_model       → sau MỖI response của model
after_agent       → 1 lần, sau khi agent xong
```

Ánh xạ ngược lại các layer của harness (§5):

| Việc của harness | Hook tương ứng |
|---|---|
| Context engineering, trim/summarize | `before_model` |
| Guardrail input | `before_agent`, `before_model` |
| Chọn/lọc tool theo quyền | `wrap_model_call` |
| Retry, fallback model, đổi model theo độ khó | `wrap_model_call` |
| Permission check, sandbox tool | `wrap_tool_call` |
| Validation output, guardrail output | `after_model`, `after_agent` |
| Stopping condition, giới hạn số vòng | `before_model` (`can_jump_to=["end"]`) |

Node-style hook (`before_*`/`after_*`) chỉ quan sát và update state; wrap-style hook
kiểm soát được **có gọi hay không**, nên retry/fallback/cache/permission bắt buộc dùng
wrap-style.

Nhiều thứ trong checklist §20 đã có sẵn dạng middleware dựng sẵn — xem
[langchain_core_summary.md §14.5](langchain_core_summary.md).

---

# 15. Harness trong LangGraph

LangGraph cho phép tự thiết kế harness chi tiết hơn.

Thay vì một agent loop ẩn, bạn định nghĩa rõ:

```text
State
Node
Edge
Conditional Edge
Checkpoint
Interrupt
Subgraph
Streaming
Time travel
```

Ví dụ harness bằng LangGraph:

```text
START
↓
load_context
↓
route_task
↓
retrieve
↓
write_answer
↓
validate
├── valid → final
└── invalid → retrieve_more
```

LangGraph phù hợp khi cần:

```text
- workflow có branch/loop rõ
- multi-agent
- checkpoint/resume
- human-in-the-loop
- time travel
- subgraph
- debug từng bước
```

Cách hiểu:

```text
LangChain create_agent = harness dựng sẵn
LangGraph = framework để tự thiết kế custom harness
```

---

# 16. vLLM và MCP nằm ở đâu trong Harness?

## 16.1. vLLM

vLLM không phải agent harness.

vLLM là **model serving layer**:

```text
Prompt/messages
↓
vLLM server
↓
local model
↓
tokens
```

Harness nằm phía trên vLLM:

```text
LangChain/LangGraph harness
↓
ChatOpenAI(base_url=vLLM)
↓
vLLM
↓
LLM local
```

## 16.2. MCP

MCP cũng không phải toàn bộ harness.

MCP là **tool protocol layer**:

```text
Agent harness
↓
MCP client
↓
MCP server
↓
tools/resources
```

MCP giúp chuẩn hóa tool access.

Một hệ quả đáng lưu ý từ spec MCP `2026-07-28`: protocol đã **stateless**, và các
feature Roots/Sampling/Logging đã bị deprecate. Nghĩa là những việc trước đây định
đẩy sang MCP server thì nay quay về trách nhiệm của harness:

```text
Sampling (server nhờ client gọi LLM) → harness tự gọi LLM provider
Roots (khai báo thư mục làm việc)     → truyền qua tool parameter / config server
Logging qua protocol                  → stderr hoặc OpenTelemetry ở tầng harness
State giữa các call                   → server-minted handle truyền như tool argument
```

Nói cách khác, MCP đang co lại thành lớp *vận chuyển tool* thuần túy, còn state,
memory và orchestration dồn hết về harness — đúng ranh giới mà tài liệu này mô tả.

Trong kiến trúc tổng thể:

```text
Harness = orchestration + context + tools + memory + validation + recovery
vLLM = model serving
MCP = tool protocol
```

---

# 17. Các kiểu Agent Harness

## 17.1. Simple chat harness

```text
messages
prompt
model
final answer
```

Dùng cho chatbot đơn giản.

## 17.2. Tool-calling harness

```text
messages
model
tools
tool loop
final answer
```

Dùng cho agent gọi API/tool.

## 17.3. RAG harness

```text
query
retriever
context builder
model
answer
citation validation
```

Dùng cho hỏi đáp tài liệu.

## 17.4. Workflow harness

```text
state
nodes
edges
checkpoint
validator
final
```

Dùng cho quy trình nhiều bước.

## 17.5. Multi-agent harness

```text
supervisor
worker agents
shared state
merge
validator
final
```

Dùng khi có nhiều vai trò/năng lực.

## 17.6. Deep agent harness

Có thêm:

```text
- filesystem/workspace
- persistent memory
- todo planning
- subagents
- long-running state
- verification loop
```

Dùng cho agent làm task dài, tạo artifact, sửa code, xử lý workspace.

---

# 18. Thiết kế Harness cho hệ local agent

Một harness local điển hình:

```text
User
↓
Input validator
↓
Memory/context loader
↓
Router/Supervisor
↓
Execution layer
├── model calls qua vLLM
├── tools qua MCP/local functions
├── retrieval/database/file tools
↓
State update
↓
Verification
↓
Final answer
↓
Trace + memory update
```

Cấu trúc module:

```text
app/
├── llm.py
├── prompts.py
├── tools.py
├── memory.py
├── validators.py
├── harness.py
├── graph.py
└── main.py
```

State mẫu:

```python
class HarnessState(TypedDict):
    user_query: str
    messages: list
    task_type: str
    context: dict
    tool_results: list
    draft_answer: str
    validation: dict
    final_answer: str
    errors: list
    trace: list
```

---

# 19. Những lỗi thường gặp khi thiết kế Harness

## 19.1. Quá tin model

Sai:

```text
Model tự quyết hết.
Không validation.
Không tool check.
```

Đúng:

```text
Model đề xuất.
Harness kiểm tra.
Tool thực thi có kiểm soát.
```

## 19.2. Nhét quá nhiều context

Sai:

```text
Đưa toàn bộ history, toàn bộ docs, toàn bộ tool schema vào prompt.
```

Đúng:

```text
Chỉ đưa context liên quan.
Tóm tắt hoặc retrieve memory.
Giảm tool schema không cần thiết.
```

## 19.3. Tool không có schema rõ

Sai:

```python
def do_stuff(x):
    ...
```

Đúng:

```python
def search_docs(query: str, top_k: int = 5) -> list[dict]:
    ...
```

## 19.4. Không có stopping condition

Agent loop có thể lặp vô hạn.

Cần:

```text
- max tool calls
- max iterations
- max retries
- timeout
```

## 19.5. Không có observability

Nếu không log/trace, sẽ không biết agent sai ở đâu.

## 19.6. Side effect không idempotent

Tool ghi dữ liệu/gửi email/chạy lệnh nếu retry có thể gây hậu quả.

Cần:

```text
- request_id
- confirmation
- audit log
- idempotent operation
```

---

# 20. Checklist thiết kế Agent Harness

## 20.1. Input

```text
[ ] Input có được validate không?
[ ] Có phân loại task không?
[ ] Có giới hạn kích thước input không?
```

## 20.2. Context

```text
[ ] Context có đủ nhưng không thừa không?
[ ] Có trim/summarize history không?
[ ] Có retrieve memory liên quan không?
```

## 20.3. Prompt

```text
[ ] System prompt rõ vai trò chưa?
[ ] Có output format rõ chưa?
[ ] Có quy định khi nào gọi tool chưa?
```

## 20.4. Tools

```text
[ ] Tool có schema rõ không?
[ ] Tool có permission không?
[ ] Tool có timeout không?
[ ] Tool có error handling không?
[ ] Tool nguy hiểm có approval không?
```

## 20.5. State/Memory

```text
[ ] State lưu đủ intermediate results không?
[ ] Memory có phân biệt short-term/long-term không?
[ ] Có tránh lưu memory rác không?
```

## 20.6. Execution

```text
[ ] Có max iterations không?
[ ] Có retry không?
[ ] Có fallback không?
[ ] Có checkpoint/resume không?
```

## 20.7. Verification

```text
[ ] Output có validate schema không?
[ ] Có kiểm tra grounding/citation nếu cần không?
[ ] Có human review cho bước rủi ro không?
```

## 20.8. Observability

```text
[ ] Có trace model calls không?
[ ] Có trace tool calls không?
[ ] Có metrics latency/token/error không?
[ ] Có debug được state không?
```

---

# 21. Code mẫu tối giản

## 21.1. Harness tối giản bằng Python

```python
class SimpleHarness:
    def __init__(self, model, tools):
        self.model = model
        self.tools = {tool.name: tool for tool in tools}
        self.messages = []

    def run(self, user_input: str):
        self.messages.append({"role": "user", "content": user_input})

        for _ in range(5):
            output = self.model.invoke(self.messages)

            if getattr(output, "tool_calls", None):
                for call in output.tool_calls:
                    tool = self.tools[call["name"]]
                    result = tool.invoke(call["args"])
                    self.messages.append({
                        "role": "tool",
                        "name": call["name"],
                        "content": str(result)
                    })
                continue

            self.messages.append({
                "role": "assistant",
                "content": output.content
            })
            return output.content

        raise RuntimeError("Max iterations reached")
```

## 21.2. Harness bằng LangChain

```python
from langchain.agents import create_agent
from langchain.tools import tool

@tool
def search(query: str) -> str:
    "Search for information."
    return "Search results..."

agent = create_agent(
    model="openai:gpt-5.4",
    tools=[search],
    system_prompt="You are a helpful assistant. Use search when needed."
)

result = agent.invoke({
    "messages": [
        {"role": "user", "content": "What is an agent harness?"}
    ]
})
```

## 21.3. Harness bằng LangGraph

```python
from typing import TypedDict
from langgraph.graph import StateGraph, START, END

class State(TypedDict):
    user_query: str
    context: str
    draft_answer: str
    final_answer: str

def load_context(state: State):
    return {"context": "Relevant context..."}

def write_answer(state: State):
    return {
        "draft_answer": f"Answer based on: {state['context']}"
    }

def final_node(state: State):
    return {"final_answer": state["draft_answer"]}

builder = StateGraph(State)
builder.add_node("load_context", load_context)
builder.add_node("write_answer", write_answer)
builder.add_node("final", final_node)

builder.add_edge(START, "load_context")
builder.add_edge("load_context", "write_answer")
builder.add_edge("write_answer", "final")
builder.add_edge("final", END)

graph = builder.compile()
```

---

# 22. Tóm tắt tư duy thiết kế

## 22.1. Công thức

```text
Agent = Model + Harness
```

## 22.2. Harness gồm gì?

```text
Prompt
Messages
Context
Tools
Tool execution
State
Memory
Planning
Routing
Verification
Retry
Fallback
Permissions
Sandbox
Streaming
Observability
```

## 22.3. Chọn gì để xây Harness?

```text
LangChain:
- harness dựng sẵn nhanh
- create_agent
- tools
- middleware
- structured output

LangGraph:
- custom harness
- stateful workflow
- checkpoint
- interrupt
- time travel
- subgraph

vLLM:
- model serving local

MCP:
- chuẩn hóa tool protocol
```

## 22.4. Câu chốt

```text
Agent Harness là phần quyết định model được sử dụng như thế nào trong thực tế.
Model mạnh chưa đủ; harness tốt mới biến model thành agent đáng tin cậy, có thể dùng tool, nhớ trạng thái, phục hồi lỗi, kiểm chứng kết quả và vận hành được trong hệ thống thật.
```

---

# 23. Nguồn tham khảo

- LangChain Blog - The Anatomy of an Agent Harness: https://www.langchain.com/blog/the-anatomy-of-an-agent-harness
- LangChain Blog - How to Build a Custom Agent Harness: https://www.langchain.com/blog/how-to-build-a-custom-agent-harness
- LangChain Docs - Agents: https://docs.langchain.com/oss/python/langchain/agents
- LangChain Docs - Context Engineering: https://docs.langchain.com/oss/python/langchain/context-engineering
- LangChain Docs - Middleware: https://docs.langchain.com/oss/python/langchain/middleware/overview
- LangChain Reference - create_agent: https://reference.langchain.com/python/langchain/agents/factory/create_agent
- Firecrawl Blog - What Is an Agent Harness: https://www.firecrawl.dev/blog/what-is-an-agent-harness
- arXiv - Harness-Bench: Measuring Harness Effects across Models in Realistic Agent Workflows: https://arxiv.org/abs/2605.27922
- arXiv - From Model Scaling to System Scaling: Scaling the Harness in Agentic AI: https://arxiv.org/abs/2605.26112
- LangChain Docs - Custom middleware (6 hook): https://docs.langchain.com/oss/python/langchain/middleware/custom
- LangChain Docs - Prebuilt middleware: https://docs.langchain.com/oss/python/langchain/middleware/built-in
- LangGraph Docs - Fault tolerance: https://docs.langchain.com/oss/python/langgraph/fault-tolerance

---

*Cập nhật tài liệu: 2026-08-03*

*Thay đổi so với bản 2026-06-08: thêm §14.1 ánh xạ các layer của harness sang 6 hook
middleware của LangChain; §16.2 bổ sung hệ quả của việc MCP chuyển sang stateless và
deprecate Roots/Sampling/Logging.*
