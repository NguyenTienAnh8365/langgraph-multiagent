# Tổng hợp LangChain từ cơ bản đến ứng dụng Agent/RAG

> Tài liệu này chỉ tập trung vào **LangChain**: khái niệm, tư duy thiết kế, core components, models, messages, prompts, tools, agents, LCEL/Runnable, structured output, retrieval/RAG, memory, middleware, streaming và nguyên tắc triển khai thực tế.

---

## Mục lục

1. [LangChain là gì?](#1-langchain-là-gì)
2. [Tư duy thiết kế với LangChain](#2-tư-duy-thiết-kế-với-langchain)
3. [LangChain, LangGraph và LangSmith khác nhau thế nào?](#3-langchain-langgraph-và-langsmith-khác-nhau-thế-nào)
4. [Core components](#4-core-components)
5. [Models](#5-models)
6. [Messages](#6-messages)
7. [Prompts](#7-prompts)
8. [Structured Output và Output Parser](#8-structured-output-và-output-parser)
9. [Tools](#9-tools)
10. [Agents](#10-agents)
11. [Chains, LCEL và Runnable](#11-chains-lcel-và-runnable)
12. [Retrieval và RAG](#12-retrieval-và-rag)
13. [Memory](#13-memory)
14. [Middleware và Context Engineering](#14-middleware-và-context-engineering)
15. [Streaming và Event Streaming](#15-streaming-và-event-streaming)
16. [Error Handling, Retry, Fallback](#16-error-handling-retry-fallback)
17. [Khi nào dùng LangChain, khi nào không?](#17-khi-nào-dùng-langchain-khi-nào-không)
18. [Code mẫu tổng hợp](#18-code-mẫu-tổng-hợp)
19. [Tóm tắt tư duy thiết kế](#19-tóm-tắt-tư-duy-thiết-kế)
20. [Nguồn tham khảo chính](#20-nguồn-tham-khảo-chính)

---

# 1. LangChain là gì?

**LangChain** là framework để xây dựng ứng dụng dùng LLM bằng cách chuẩn hóa và kết nối các thành phần quanh model:

```text
Model
Prompt
Message
Tool
Agent
Retriever
Memory
Structured Output
Streaming
Middleware
```

LangChain không chỉ là thư viện gọi model. Nó là framework giúp ghép nối LLM với:

```text
- dữ liệu ngoài
- tool/API/database
- prompt template
- output schema
- memory
- streaming
- middleware
- agent loop
```

Cách hiểu ngắn:

```text
LangChain = framework để build LLM app/agent bằng các building block chuẩn hóa.
```

Ví dụ tối giản:

```python
from langchain.agents import create_agent

def get_weather(city: str) -> str:
    """Get weather for a given city."""
    return f"It's always sunny in {city}!"

agent = create_agent(
    model="openai:gpt-5.4",
    tools=[get_weather],
    system_prompt="You are a helpful assistant",
)

result = agent.invoke({
    "messages": [
        {"role": "user", "content": "What's the weather in San Francisco?"}
    ]
})

print(result["messages"][-1].content)
```

Trong ví dụ này:

```text
model → reasoning engine
tool → năng lực bên ngoài model
system_prompt → hướng dẫn hành vi
agent → vòng lặp model + tool + messages
```

---

# 2. Tư duy thiết kế với LangChain

Không nên nghĩ:

```text
Tôi chỉ gọi LLM để sinh text.
```

Nên nghĩ:

```text
Tôi đang xây một pipeline/agent có nhiều thành phần.
```

Khi thiết kế ứng dụng bằng LangChain, nên trả lời:

```text
1. Input là text hay messages?
2. Model nào phù hợp?
3. Prompt cần cấu trúc ra sao?
4. Có cần tool không?
5. Có cần retrieval/RAG không?
6. Output cần plain text hay JSON/schema?
7. Có cần memory không?
8. Có cần streaming không?
9. Có cần middleware/guardrails không?
10. Workflow đơn giản dùng chain hay phức tạp cần agent/LangGraph?
```

Tư duy cốt lõi:

```text
LangChain giúp compose model với prompt, tool, retrieval, memory và output schema.
```

---

# 3. LangChain, LangGraph và LangSmith khác nhau thế nào?

## 3.1. LangChain

Dùng để xây app/agent nhanh với các abstraction cấp cao:

```text
- create_agent
- model integrations
- tools
- prompts
- messages
- structured output
- retrieval/RAG
- memory
- streaming
- middleware
```

Phù hợp khi:

```text
- cần build agent nhanh
- cần model + tool + prompt
- workflow chưa quá phức tạp
- muốn abstraction tiện dùng
```

## 3.2. LangGraph

LangGraph dùng khi cần workflow phức tạp hơn:

```text
- state graph
- branching
- loops
- checkpoint
- resume
- interrupts
- time travel
- subgraph
```

LangChain agents được xây trên LangGraph, nên được hưởng các capability như durable execution, persistence, human-in-the-loop.

## 3.3. LangSmith

LangSmith dùng cho:

```text
- tracing
- observability
- debugging
- evaluation
- monitoring
```

Tóm tắt:

```text
LangChain = build LLM app/agent
LangGraph = orchestrate stateful workflow
LangSmith = observe/debug/evaluate
```

---

# 4. Core components

Các thành phần chính của LangChain:

```text
1. Models
2. Messages
3. Prompts
4. Output Parsers / Structured Output
5. Tools
6. Agents
7. Chains / Runnable / LCEL
8. Retrieval / RAG
9. Memory
10. Middleware
11. Streaming
```

Một flow cơ bản:

```text
User input
↓
Prompt / Messages
↓
Model
↓
Tool call hoặc Structured Output
↓
Final response
```

Một flow RAG:

```text
User query
↓
Retriever
↓
Relevant documents
↓
Prompt with context
↓
Model
↓
Answer
```

Một flow agent:

```text
User message
↓
Model decides
├── answer directly
└── call tool
      ↓
   Tool result
      ↓
   Model continues
↓
Final answer
```

---

# 5. Models

## 5.1. Model là gì trong LangChain?

Model là lớp trừu tượng để gọi LLM/chat model từ nhiều provider.

LangChain chuẩn hóa interface để có thể đổi provider/model dễ hơn.

Ví dụ:

```python
from langchain.chat_models import init_chat_model

model = init_chat_model(
    model="gpt-5.4",
    model_provider="openai",
)

response = model.invoke("Xin chào")
print(response.text())
```

Hoặc dùng provider package trực tiếp:

```python
from langchain_openai import ChatOpenAI

model = ChatOpenAI(
    model="gpt-5.4",
    temperature=0.1,
    timeout=30,
    max_retries=3,
)
```

## 5.2. Chat model

Chat model nhận vào list messages:

```python
messages = [
    {"role": "system", "content": "You are helpful."},
    {"role": "user", "content": "Explain LangChain."}
]

response = model.invoke(messages)
```

Chat model phù hợp với:

```text
- conversation
- agent
- tool calling
- structured output
- streaming
```

## 5.3. Local model qua OpenAI-compatible endpoint

Ví dụ:

```python
from langchain_openai import ChatOpenAI

local_model = ChatOpenAI(
    model="local-model",
    base_url="http://localhost:8000/v1",
    api_key="EMPTY",
    temperature=0.1,
    max_tokens=1024,
)
```

## 5.4. Tham số phổ biến

```text
model
temperature
max_tokens
timeout
max_retries
base_url
api_key
streaming
```

## 5.5. Model nên làm gì?

Model nên dùng cho:

```text
- reasoning
- generation
- summarization
- classification
- query rewriting
- structured extraction
- tool selection
```

Không nên bắt model làm các việc deterministic nếu có thể dùng code/tool:

```text
- cộng trừ đơn giản
- format JSON đã có
- merge list
- execute query
- validate schema thuần túy
```

---

# 6. Messages

## 6.1. Messages là gì?

`Messages` là đơn vị giao tiếp với chat model.

Các loại phổ biến:

```text
SystemMessage
HumanMessage
AIMessage
ToolMessage
```

Ví dụ:

```python
from langchain_core.messages import SystemMessage, HumanMessage

messages = [
    SystemMessage(content="You are a helpful assistant."),
    HumanMessage(content="LangChain là gì?")
]

response = model.invoke(messages)
```

## 6.2. Vai trò

### System message

Định hướng hành vi model:

```text
You are a concise technical tutor.
```

### Human message

Tin nhắn của user.

### AI message

Tin nhắn do model sinh.

### Tool message

Kết quả tool trả về cho model sau tool call.

## 6.3. Agent input thường dùng messages

```python
result = agent.invoke({
    "messages": [
        {"role": "user", "content": "Explain tools in LangChain."}
    ]
})
```

Trong multi-turn conversation, messages lưu lịch sử hội thoại.

---

# 7. Prompts

## 7.1. Prompt là gì?

Prompt là template tạo input cho model.

LangChain có `ChatPromptTemplate` để tạo prompt dạng chat.

Ví dụ:

```python
from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful assistant."),
    ("user", "Explain {topic} in Vietnamese.")
])

messages = prompt.invoke({"topic": "LangChain"})
response = model.invoke(messages)
```

## 7.2. Vì sao cần prompt template?

Prompt template giúp:

```text
- tái sử dụng prompt
- truyền biến động
- chuẩn hóa input
- dễ test
- dễ versioning
```

## 7.3. Prompt trong agent

Khi dùng `create_agent`:

```python
agent = create_agent(
    model=model,
    tools=tools,
    system_prompt="You are a helpful assistant. Be concise.",
)
```

System prompt nên nói rõ:

```text
- vai trò
- giới hạn
- khi nào gọi tool
- output format
- những điều không được làm
```

---

# 8. Structured Output và Output Parser

## 8.1. Structured Output là gì?

Structured output cho phép model/agent trả dữ liệu theo schema cụ thể:

```text
plain text → JSON/Pydantic/dataclass
```

LangChain agent có thể trả structured response vào key `structured_response`.

Ví dụ:

```python
from pydantic import BaseModel, Field
from langchain.agents import create_agent

class RouteDecision(BaseModel):
    intent: str = Field(description="Detected user intent")
    confidence: float = Field(description="Confidence score 0-1")
    reason: str = Field(description="Short reason")

agent = create_agent(
    model="openai:gpt-5.4",
    tools=[],
    response_format=RouteDecision,
)

result = agent.invoke({
    "messages": [
        {"role": "user", "content": "Tóm tắt tài liệu này giúp tôi."}
    ]
})

decision = result["structured_response"]
print(decision.intent)
```

## 8.2. Khi nào nên dùng structured output?

Nên dùng khi output cần được máy xử lý tiếp:

```text
- routing decision
- intent classification
- entity extraction
- validation result
- citation extraction
- tool input
- JSON API response
```

Không nên để model trả text tự do rồi parse thủ công nếu output quan trọng.

## 8.3. Output Parser

Output parser là thành phần chuyển output model sang dạng mong muốn.

Ví dụ chain:

```python
from langchain_core.output_parsers import StrOutputParser

chain = prompt | model | StrOutputParser()
result = chain.invoke({"topic": "LangChain"})
```

---

# 9. Tools

## 9.1. Tool là gì?

Tool là function có input/output rõ ràng để agent gọi.

Tools mở rộng năng lực model:

```text
- fetch real-time data
- query database
- call API
- execute code
- read files
- search documents
- perform external action
```

Ví dụ:

```python
from langchain.tools import tool

@tool
def get_order_status(order_id: str) -> dict:
    """Get status of an order by order ID."""
    return {
        "order_id": order_id,
        "status": "shipped",
        "eta": "2026-06-05"
    }
```

## 9.2. Tool tốt cần gì?

```text
- tên rõ
- docstring rõ
- type hints rõ
- input schema đơn giản
- output có cấu trúc
```

Ví dụ không tốt:

```python
def do_stuff(x):
    return "ok"
```

Ví dụ tốt:

```python
@tool
def search_customer_orders(customer_id: str, limit: int = 10) -> list[dict]:
    """Search recent orders for a customer by customer ID."""
    ...
```

## 9.3. Tool có side effect

Tool nguy hiểm:

```text
- send email
- delete data
- write database
- make payment
- execute shell
```

Cần:

```text
- permission check
- human approval
- audit log
- idempotency
- input validation
```

## 9.4. Không nên expose quá nhiều tool

Nếu agent có quá nhiều tool, model dễ chọn sai.

Nên:

```text
- nhóm tool theo nhiệm vụ
- dùng dynamic tool selection
- dùng middleware kiểm soát tool
- chỉ expose tool cần thiết
```

---

# 10. Agents

## 10.1. Agent là gì?

Agent là hệ thống cho phép model quyết định hành động tiếp theo, thường là gọi tool hoặc trả lời.

Vòng lặp agent:

```text
User message
↓
Model reads context
↓
Model decides:
    - answer
    - call tool
↓
Tool result
↓
Model continues
↓
Final answer
```

Có thể hiểu:

```text
Agent = model + tools + prompt + loop + state
```

## 10.2. create_agent

Ví dụ:

```python
from langchain.agents import create_agent
from langchain.tools import tool

@tool
def get_weather(city: str) -> str:
    """Get weather for a city."""
    return f"It's always sunny in {city}!"

agent = create_agent(
    model="openai:gpt-5.4",
    tools=[get_weather],
    system_prompt="You are a helpful assistant."
)

result = agent.invoke({
    "messages": [
        {"role": "user", "content": "What is the weather in Hanoi?"}
    ]
})
```

## 10.3. Khi nào dùng agent?

Dùng agent khi:

```text
- model cần quyết định có gọi tool hay không
- có nhiều tool
- task có nhiều bước
- user request mở
- cần linh hoạt
```

Không cần agent khi:

```text
- chỉ cần một LLM call
- workflow cố định
- không có tool
- retrieval luôn xảy ra một lần
```

## 10.4. Agent khác chain

```text
Chain = luồng cố định do developer định nghĩa.
Agent = model quyết định bước tiếp theo trong loop.
```

---

# 11. Chains, LCEL và Runnable

## 11.1. Chain là gì?

Chain là pipeline nối các bước lại với nhau.

Ví dụ:

```text
Prompt → Model → Parser
```

## 11.2. LCEL

LCEL cho phép compose runnable bằng toán tử `|`.

```python
from langchain_core.output_parsers import StrOutputParser

chain = prompt | model | StrOutputParser()

result = chain.invoke({
    "topic": "LangChain"
})
```

Nghĩa là:

```text
prompt tạo input
→ model sinh response
→ parser chuyển response thành string
```

## 11.3. Runnable

Runnable là abstraction chung cho các thành phần có thể `invoke`, `stream`, `batch`, `ainvoke`.

Các thành phần như prompt, model, parser, chain đều có thể là runnable.

## 11.4. Khi nào dùng chain?

Dùng chain khi:

```text
- workflow cố định
- dễ dự đoán
- cần latency thấp
- không cần model quyết định tool
```

Dùng agent khi:

```text
- workflow mở
- cần tool use linh hoạt
- cần nhiều bước tùy tình huống
```

---

# 12. Retrieval và RAG

## 12.1. Retrieval là gì?

Retrieval giúp LLM lấy context liên quan tại runtime.

## 12.2. RAG là gì?

RAG = Retrieval-Augmented Generation.

Flow:

```text
User query
↓
Retriever lấy documents liên quan
↓
LLM nhận question + context
↓
LLM trả answer grounded theo context
```

## 12.3. Indexing

Indexing thường gồm:

```text
Load documents
↓
Split documents
↓
Embed chunks
↓
Store in vector database
```

## 12.4. Query-time RAG

```text
User question
↓
Retrieve top-k chunks
↓
Format context
↓
Prompt model
↓
Answer
```

## 12.5. RAG chain

Dùng khi retrieval luôn xảy ra.

```python
def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

docs = retriever.invoke(question)
context = format_docs(docs)

response = model.invoke([
    {"role": "system", "content": "Answer using the provided context."},
    {"role": "user", "content": f"Context:\n{context}\n\nQuestion:\n{question}"}
])
```

## 12.6. RAG agent

Dùng retrieval như tool.

```python
from langchain.tools import tool

@tool
def retrieve(query: str) -> str:
    """Retrieve relevant documents for a query."""
    docs = retriever.invoke(query)
    return "\n\n".join(doc.page_content for doc in docs)

agent = create_agent(
    model=model,
    tools=[retrieve],
    system_prompt="Use retrieve when external context is needed."
)
```

## 12.7. RAG chain vs RAG agent

| Tiêu chí | RAG Chain | RAG Agent |
|---|---|---|
| Retrieval | Luôn xảy ra | Model quyết định |
| Latency | Thường thấp hơn | Có thể cao hơn |
| Kiểm soát | Cao | Linh hoạt |
| Phù hợp | Query đơn giản/cố định | Query phức tạp/nhiều tool |

---

# 13. Memory

## 13.1. Memory là gì?

Memory giúp agent nhớ thông tin qua các lượt tương tác.

Có 2 loại chính:

```text
Short-term memory
Long-term memory
```

## 13.2. Short-term memory

Short-term memory nhớ trong một thread/conversation.

Nó thường chứa:

```text
- messages history
- previous tool results
- current context
- state của agent
```

Ví dụ dùng checkpointer:

```python
from langgraph.checkpoint.memory import InMemorySaver
from langchain.agents import create_agent

agent = create_agent(
    model=model,
    tools=[],
    checkpointer=InMemorySaver(),
)

config = {
    "configurable": {
        "thread_id": "chat-001"
    }
}

result = agent.invoke(
    {"messages": [{"role": "user", "content": "Tôi đang học LangChain."}]},
    config=config,
)
```

Lần sau dùng cùng `thread_id`, agent có thể nhớ context trong thread.

## 13.3. Long-term memory

Long-term memory lưu xuyên nhiều thread/session.

Có thể lưu:

```text
- user preferences
- project context
- accepted decisions
- facts cần nhớ lâu dài
```

## 13.4. Các kiểu memory

```text
Semantic memory → facts/concepts
Episodic memory → past experiences/examples
Procedural memory → instructions/behavior
```

## 13.5. Không nên lưu mọi thứ

Không nên lưu toàn bộ conversation dài vào long-term memory.

Nên dùng:

```text
- trim
- summarize
- retrieve relevant memory
- selective save
```

---

# 14. Middleware và Context Engineering

## 14.1. Middleware là gì?

Middleware là cơ chế can thiệp vào agent lifecycle.

Nó giúp xử lý các concern cắt ngang:

```text
- dynamic prompts
- context management
- conversation summarization
- selective tool access
- guardrails
- state management
- logging
- model routing
```

## 14.2. Context Engineering

Context engineering là việc đưa đúng thông tin vào model đúng lúc.

Middleware giúp:

```text
- thêm user profile vào prompt
- tóm tắt history dài
- lọc tool theo quyền
- chặn output nhạy cảm
- đổi model theo độ khó
- giới hạn tool call
```

## 14.3. Sáu hook của agent loop

Middleware móc vào agent loop qua 6 hook, chia làm 2 nhóm.

**Node-style hook** — chạy *tại* một điểm, trả về dict để update state:

| Hook | Chạy khi |
|---|---|
| `before_agent` | Trước khi agent bắt đầu (1 lần mỗi invocation) |
| `before_model` | Trước mỗi lần gọi model |
| `after_model` | Sau mỗi response của model |
| `after_agent` | Sau khi agent xong (1 lần mỗi invocation) |

**Wrap-style hook** — *bọc quanh* một thao tác, tự quyết gọi tiếp hay không:

| Hook | Bọc quanh |
|---|---|
| `wrap_model_call` | Mỗi lần gọi model |
| `wrap_tool_call` | Mỗi lần gọi tool |

Khác biệt quan trọng: node-style chỉ *quan sát và sửa state*; wrap-style *kiểm soát cả
việc có gọi hay không*, nên retry, fallback, cache, đổi model đều phải dùng wrap-style.

## 14.4. Viết middleware

Cách nhanh — decorator:

```python
from langchain.agents.middleware import before_model, after_model, AgentState
from langgraph.runtime import Runtime

@before_model(can_jump_to=["end"])
def check_limit(state: AgentState, runtime: Runtime) -> dict | None:
    if len(state["messages"]) > 50:
        return {"jump_to": "end"}
    return None
```

Cách đầy đủ — subclass, gom nhiều hook vào một class:

```python
from langchain.agents.middleware import AgentMiddleware, AgentState, hook_config

class MessageLimitMiddleware(AgentMiddleware):
    def __init__(self, max_messages: int = 50):
        self.max_messages = max_messages

    @hook_config(can_jump_to=["end"])
    def before_model(self, state: AgentState, runtime: Runtime) -> dict | None:
        if len(state["messages"]) > self.max_messages:
            return {"jump_to": "end"}
        return None
```

Wrap-style nhận `handler` để tự quyết gọi tiếp:

```python
from langchain.agents.middleware import wrap_model_call, ModelRequest, ModelResponse

@wrap_model_call
def retry_on_error(request: ModelRequest, handler) -> ModelResponse:
    for attempt in range(3):
        try:
            return handler(request)
        except Exception:
            if attempt == 2:
                raise
```

Nhiều middleware lồng nhau theo thứ tự khai báo: cái đứng trước bọc ngoài cái đứng sau.

## 14.5. Middleware dựng sẵn

Không phải cái gì cũng tự viết — LangChain có sẵn một bộ provider-agnostic:

| Middleware | Dùng để |
|---|---|
| `SummarizationMiddleware` | Tự tóm tắt history khi gần chạm giới hạn token |
| `HumanInTheLoopMiddleware` | Dừng chờ người duyệt tool call |
| `ModelCallLimitMiddleware` | Chặn số lần gọi model (kiểm soát chi phí) |
| `ToolCallLimitMiddleware` | Chặn số lần gọi tool, có thể theo từng tool |
| `ModelFallbackMiddleware` | Tự chuyển model dự phòng khi model chính lỗi |
| `ModelRetryMiddleware` / `ToolRetryMiddleware` | Retry model/tool với exponential backoff |
| `ToolErrorMiddleware` | Bắt exception của tool, chuyển thành message lỗi cho model đọc |
| `PIIMiddleware` | Phát hiện và che thông tin cá nhân (input và/hoặc output) |
| `LLMToolSelectorMiddleware` | Dùng LLM lọc bớt tool trước khi gọi model chính |
| `TodoListMiddleware` | Cho agent khả năng lập và theo dõi kế hoạch |
| `ContextEditingMiddleware` | Trim/clear tool use để quản lý context |
| `FilesystemMiddleware`, `FileSearchMiddleware`, `ShellToolMiddleware` | Cấp filesystem/search/shell cho agent |
| `SubagentMiddleware` | Cho agent spawn subagent |

Cách dùng:

```python
from langchain.agents.middleware import SummarizationMiddleware, HumanInTheLoopMiddleware

agent = create_agent(
    model=model,
    tools=tools,
    middleware=[
        SummarizationMiddleware(...),
        HumanInTheLoopMiddleware(interrupt_on={"send_email": True}),
    ],
)
```

`HumanInTheLoopMiddleware` khớp theo `.name` của tool — với `@tool` trong Python thì
tên lấy từ tên function.

## 14.6. Khi nào cần middleware?

Dùng middleware khi logic không thuộc riêng prompt/tool.

Ví dụ:

```text
- user không phải admin thì không được thấy delete tool
- nếu conversation quá dài thì summarize
- nếu request nhạy cảm thì thêm guardrail
- nếu task đơn giản thì dùng model nhỏ
```

Middleware dùng được cả bên trong workflow LangGraph, không chỉ trong `create_agent`.

---

# 15. Streaming và Event Streaming

## 15.1. Streaming là gì?

Streaming giúp ứng dụng nhận output khi agent đang chạy.

Có thể stream:

```text
- agent progress
- LLM tokens
- custom updates
- multiple modes
```

Ví dụ:

```python
for chunk in agent.stream(
    {"messages": [{"role": "user", "content": "Explain LangChain."}]},
    stream_mode="values",
):
    print(chunk)
```

## 15.2. Stream modes

```text
updates → tiến trình agent sau mỗi step
messages → token LLM + metadata
custom → event tự phát từ code
values → full state sau từng bước
```

Ví dụ messages:

```python
for token, metadata in agent.stream(
    {"messages": [{"role": "user", "content": "Explain tools."}]},
    stream_mode="messages",
):
    print(token, end="")
```

## 15.3. Event Streaming

Với hầu hết use case ứng dụng/frontend, cách được khuyến nghị là **Event Streaming**
qua `stream_events(..., version="v3")`. Nó trả về một run object có **typed projection**,
mỗi projection tiêu thụ độc lập — không phải tự parse tuple của stream mode.

```python
stream = agent.stream_events(
    {
        "messages": [
            {"role": "user", "content": "Explain LangChain streaming."}
        ]
    },
    version="v3",
)

for message in stream.messages:
    for delta in message.text:
        print(delta, end="", flush=True)

final_state = stream.output
```

Các projection có sẵn:

| Projection | Cho ra |
|---|---|
| `for event in stream` | Event thô, đầy đủ envelope, mọi channel |
| `stream.messages` | Luồng message của model, mỗi lần gọi LLM một luồng |
| `message.text` | Text delta và text cuối của một message |
| `message.reasoning` | Reasoning delta với model có expose phần suy nghĩ |
| `message.tool_calls` | Chunk argument và tool call đã hoàn chỉnh |
| `message.output` | Message object cuối cùng sau khi model xong |
| `stream.values` | Snapshot state của agent |
| `stream.output` | State cuối cùng |
| `stream.subgraphs` | Các graph con (subagent, subgraph thường) |
| `stream.tool_calls` | Vòng đời thực thi tool: input, output delta, output cuối, lỗi |
| `stream.extensions` | Projection từ transformer tự viết |

```text
str(message.text)            → lấy text cuối
message.tool_calls.get()     → lấy tool call đã chốt
```

## 15.4. Khi nào dùng streaming?

```text
- UI chat
- agent chạy lâu
- tool call mất thời gian
- cần show progress
- cần debug agent steps
```

---

# 16. Error Handling, Retry, Fallback

## 16.1. Retry model

```python
model = ChatOpenAI(
    model="gpt-5.4",
    max_retries=3,
    timeout=30,
)
```

Dùng khi lỗi tạm thời:

```text
- timeout
- connection reset
- rate limit
- server busy
```

## 16.2. Fallback

Fallback khi main path lỗi.

Ví dụ:

```text
main model lỗi → dùng backup model
structured output lỗi → retry với prompt sửa
tool lỗi → dùng cached result
retriever lỗi → fallback keyword search
```

## 16.3. Tool error

Tool nên:

```text
- validate input
- raise error rõ ràng
- không swallow lỗi quan trọng
- có timeout
- có retry với lỗi tạm thời
- tránh side effect không kiểm soát
```

## 16.4. Structured output error

Nếu model trả sai schema:

```text
- dùng Pydantic schema rõ
- field description rõ
- retry
- provider-native structured output nếu có
```

---

# 17. Khi nào dùng LangChain, khi nào không?

## 17.1. Nên dùng LangChain khi

```text
- cần model abstraction
- cần tool calling
- cần agent
- cần structured output
- cần RAG/retrieval
- cần memory
- cần streaming
- cần middleware/context engineering
- muốn prototype nhanh
```

## 17.2. Không nhất thiết dùng LangChain khi

```text
- chỉ gọi một model API duy nhất
- không cần tool
- không cần memory
- không cần retrieval
- pipeline rất nhỏ
- muốn tự kiểm soát HTTP low-level
```

## 17.3. Khi nào chuyển sang LangGraph?

Chuyển sang LangGraph khi cần:

```text
- branch/loop phức tạp
- multi-agent workflow rõ ràng
- checkpoint/resume
- human-in-the-loop
- time travel
- subgraph
- durable execution
```

---

# 18. Code mẫu tổng hợp

## 18.1. Agent với tool

```python
from langchain.agents import create_agent
from langchain.tools import tool

@tool
def search(query: str) -> str:
    """Search for information related to the query."""
    return f"Search results for: {query}"

agent = create_agent(
    model="openai:gpt-5.4",
    tools=[search],
    system_prompt="You are a helpful assistant. Use tools when needed.",
)

result = agent.invoke({
    "messages": [
        {"role": "user", "content": "Find information about LangChain agents."}
    ]
})

print(result["messages"][-1].content)
```

## 18.2. Chain: Prompt → Model → Parser

```python
from langchain.chat_models import init_chat_model
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

model = init_chat_model(
    model="gpt-5.4",
    model_provider="openai",
)

prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a concise technical tutor."),
    ("user", "Explain {topic} in Vietnamese.")
])

chain = prompt | model | StrOutputParser()

result = chain.invoke({
    "topic": "LangChain"
})

print(result)
```

## 18.3. Structured output

```python
from pydantic import BaseModel, Field
from langchain.agents import create_agent

class RouteDecision(BaseModel):
    intent: str = Field(description="The detected user intent")
    confidence: float = Field(description="Confidence score from 0 to 1")
    reason: str = Field(description="Short reason for the decision")

agent = create_agent(
    model="openai:gpt-5.4",
    tools=[],
    response_format=RouteDecision,
)

result = agent.invoke({
    "messages": [
        {"role": "user", "content": "Tóm tắt tài liệu này giúp tôi."}
    ]
})

decision = result["structured_response"]
print(decision.intent)
print(decision.confidence)
print(decision.reason)
```

## 18.4. RAG tool agent

```python
from langchain.agents import create_agent
from langchain.tools import tool

@tool
def retrieve(query: str) -> str:
    """Retrieve relevant documents for a query."""
    docs = retriever.invoke(query)
    return "\n\n".join(doc.page_content for doc in docs)

agent = create_agent(
    model=model,
    tools=[retrieve],
    system_prompt=(
        "You answer questions using retrieved context. "
        "Call retrieve when the question requires external knowledge."
    )
)

result = agent.invoke({
    "messages": [
        {"role": "user", "content": "What does the document say about memory?"}
    ]
})
```

## 18.5. Agent với short-term memory theo thread

```python
from langchain.agents import create_agent
from langgraph.checkpoint.memory import InMemorySaver

agent = create_agent(
    model=model,
    tools=[],
    checkpointer=InMemorySaver(),
)

config = {
    "configurable": {
        "thread_id": "chat-001"
    }
}

result1 = agent.invoke(
    {"messages": [{"role": "user", "content": "Tôi đang học LangChain."}]},
    config=config,
)

result2 = agent.invoke(
    {"messages": [{"role": "user", "content": "Tôi vừa nói đang học gì?"}]},
    config=config,
)
```

## 18.6. Streaming

```python
for chunk in agent.stream(
    {
        "messages": [
            {"role": "user", "content": "Explain LangChain agents."}
        ]
    },
    stream_mode="values",
):
    latest_message = chunk["messages"][-1]
    print(latest_message)
```

---

# 19. Tóm tắt tư duy thiết kế

## 19.1. Công thức

```text
LangChain = Models + Messages + Prompts + Tools + Agents + RAG + Memory + Streaming + Middleware
```

## 19.2. Chọn Chain hay Agent?

```text
Chain:
- workflow cố định
- dễ debug
- ít tool
- latency thấp

Agent:
- workflow linh hoạt
- model cần quyết định tool/action
- nhiều bước
- request mở
```

## 19.3. Chọn LangChain hay LangGraph?

```text
LangChain:
- build agent/app nhanh
- model + tool + prompt + memory + RAG

LangGraph:
- workflow stateful phức tạp
- checkpoint/resume
- branch/loop
- human-in-the-loop
- subgraph
```

## 19.4. Nguyên tắc thực tế

```text
1. Dùng prompt template thay vì string hard-code.
2. Dùng structured output khi output cần máy xử lý.
3. Tool phải có schema/docstring rõ ràng.
4. Không expose quá nhiều tool cùng lúc.
5. Dùng chain cho luồng cố định.
6. Dùng agent cho tool use linh hoạt.
7. Dùng RAG chain nếu always retrieve.
8. Dùng RAG agent nếu model cần quyết định retrieve.
9. Dùng memory có chọn lọc.
10. Dùng middleware cho context engineering/guardrails/tool control.
11. Dùng streaming để cải thiện UX/debug.
12. Chuyển sang LangGraph khi workflow phức tạp.
```

## 19.5. Câu chốt

```text
LangChain là lớp xây dựng ứng dụng LLM/agent nhanh và linh hoạt.
Nó chuẩn hóa cách dùng model, messages, prompts, tools, agents, retrieval, memory, structured output và streaming.
```

---

# 20. Nguồn tham khảo chính

- LangChain Overview: https://docs.langchain.com/oss/python/langchain/overview
- LangChain Philosophy: https://docs.langchain.com/oss/python/langchain/philosophy
- Agents: https://docs.langchain.com/oss/python/langchain/agents
- Models: https://docs.langchain.com/oss/python/langchain/models
- Tools: https://docs.langchain.com/oss/python/langchain/tools
- Structured Output: https://docs.langchain.com/oss/python/langchain/structured-output
- Retrieval: https://docs.langchain.com/oss/python/langchain/retrieval
- RAG: https://docs.langchain.com/oss/python/langchain/rag
- Short-term Memory: https://docs.langchain.com/oss/python/langchain/short-term-memory
- Middleware / Context Engineering: https://docs.langchain.com/oss/python/langchain/context-engineering
- Middleware overview: https://docs.langchain.com/oss/python/langchain/middleware/overview
- Custom middleware (6 hook): https://docs.langchain.com/oss/python/langchain/middleware/custom
- Prebuilt middleware: https://docs.langchain.com/oss/python/langchain/middleware/built-in
- Streaming: https://docs.langchain.com/oss/python/langchain/streaming
- Event Streaming: https://docs.langchain.com/oss/python/langchain/event-streaming

---

*Cập nhật tài liệu: 2026-08-03 — đối chiếu docs LangChain 1.3*

*Thay đổi so với bản 2026-06-03: §14 mở rộng từ mô tả khái niệm thành 6 hook cụ thể
(`before_agent`, `before_model`, `after_model`, `after_agent`, `wrap_model_call`,
`wrap_tool_call`), cách viết middleware bằng decorator/subclass, và bảng middleware
dựng sẵn; §15.3 bổ sung bảng typed projection của Event Streaming.*
