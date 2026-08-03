# Tổng hợp LangGraph từ cơ bản đến Subgraph

> Tài liệu này chỉ tập trung vào **LangGraph**: cách tư duy, thành phần lõi, workflow, checkpoint/persistence, fault tolerance, streaming, interrupts, time travel, memory và subgraph.

---

## Mục lục

1. [LangGraph là gì?](#1-langgraph-là-gì)
2. [Thinking in LangGraph](#2-thinking-in-langgraph)
3. [State](#3-state)
4. [Node](#4-node)
5. [Edge và Conditional Edge](#5-edge-và-conditional-edge)
6. [Reducer](#6-reducer)
7. [Workflow và Agent trong LangGraph](#7-workflow-và-agent-trong-langgraph)
8. [Checkpoint và Persistence](#8-checkpoint-và-persistence)
9. [Fault Tolerance](#9-fault-tolerance)
10. [Streaming / Event Streaming](#10-streaming--event-streaming)
11. [Interrupts / Human-in-the-loop](#11-interrupts--human-in-the-loop)
12. [Time Travel](#12-time-travel)
13. [Memory](#13-memory)
14. [Subgraph](#14-subgraph)
15. [Code mẫu tổng hợp](#15-code-mẫu-tổng-hợp)
16. [Tóm tắt tư duy thiết kế](#16-tóm-tắt-tư-duy-thiết-kế)
17. [Nguồn tham khảo chính](#17-nguồn-tham-khảo-chính)

---

# 1. LangGraph là gì?

**LangGraph** là framework dùng để xây dựng các workflow/agent có trạng thái.

Nó phù hợp khi bài toán có:

```text
- nhiều bước xử lý
- nhiều nhánh điều hướng
- nhiều agent hoặc tool
- cần retry
- cần checkpoint
- cần resume khi lỗi
- cần human-in-the-loop
- cần stream quá trình chạy
- cần memory
- cần chia workflow lớn thành subgraph
```

Nếu viết workflow thông thường, ta hay viết dạng tuyến tính:

```python
result1 = step1(input)
result2 = step2(result1)
result3 = step3(result2)
```

LangGraph cho phép viết dạng graph:

```text
START
 ↓
classify
 ↓
route
 ├── path_a
 ├── path_b
 └── path_c
 ↓
validate
 ↓
END
```

Điểm quan trọng nhất:

```text
LangGraph không chỉ chạy một chuỗi bước.
LangGraph quản lý state, điều hướng, checkpoint, resume, streaming và human intervention.
```

---

# 2. Thinking in LangGraph

**Thinking in LangGraph** nghĩa là tư duy bài toán theo graph có trạng thái.

Không nên bắt đầu bằng câu hỏi:

```text
Tôi cần bao nhiêu agent?
```

Nên bắt đầu bằng:

```text
1. Workflow gồm những bước nào?
2. State cần lưu những gì?
3. Node nào đọc phần nào của state?
4. Node nào cập nhật phần nào của state?
5. Node nào chạy tuần tự?
6. Node nào chạy song song?
7. Node nào cần retry?
8. Node nào cần checkpoint?
9. Node nào cần human kiểm tra?
10. Phần nào nên tách thành subgraph?
```

Có thể hiểu runtime của LangGraph như sau:

```python
state = initial_state
current_node = START

while current_node != END:
    next_node = choose_next_node(current_node, state)
    update = run_node(next_node, state)
    state = merge(state, update)
    save_checkpoint_if_enabled(state)
    current_node = next_node
```

Tư duy cốt lõi:

```text
State là trung tâm.
Node là hành động.
Edge là luật điều hướng.
Reducer là luật gộp update.
Checkpoint là điểm lưu.
Subgraph là module hóa workflow.
```

---

# 3. State

## 3.1. State là gì?

`State` là dữ liệu chung của graph.

Mỗi node đọc state hiện tại và trả về phần update.

Ví dụ:

```python
from typing import TypedDict, List, Dict, Any

class AgentState(TypedDict):
    user_query: str
    intent: str
    retrieved_docs: List[Dict[str, Any]]
    draft_answer: str
    validation_result: Dict[str, Any]
    final_answer: str
```

State ban đầu:

```python
{
    "user_query": "Giải thích LangGraph",
    "intent": "",
    "retrieved_docs": [],
    "draft_answer": "",
    "validation_result": {},
    "final_answer": ""
}
```

Một node có thể trả:

```python
return {
    "intent": "explanation"
}
```

LangGraph sẽ merge update vào state:

```python
{
    "user_query": "Giải thích LangGraph",
    "intent": "explanation",
    "retrieved_docs": [],
    "draft_answer": "",
    "validation_result": {},
    "final_answer": ""
}
```

## 3.2. Nguyên tắc thiết kế State

Nên lưu vào state:

```text
- input chính
- kết quả trung gian
- output của node/agent
- lỗi recoverable
- trạng thái retry/fallback
- kết quả validation
- final answer
```

Không nên nhét tất cả vào một field chung như `messages` nếu workflow cần dữ liệu có cấu trúc.

Ví dụ tốt:

```python
{
    "retrieved_docs": [...],
    "draft_answer": "...",
    "validation_result": {...}
}
```

Ví dụ dễ rối:

```python
{
    "messages": [
        "retriever tìm được tài liệu...",
        "writer viết...",
        "validator nói..."
    ]
}
```

## 3.3. Runtime context — thứ KHÔNG nên nhét vào state

Có một loại dữ liệu không phải state: những thứ cố định trong suốt một lần chạy và
node chỉ *đọc*, không bao giờ *ghi*.

```text
- user_id / tenant_id
- tên model, LLM provider
- database connection, API client
- feature flag, môi trường
```

Nhét chúng vào state là sai về bản chất: state là thứ chảy và biến đổi qua các node,
còn những cái trên thì không. LangGraph tách riêng bằng **context_schema**:

```python
from dataclasses import dataclass
from langgraph.graph import StateGraph

@dataclass
class ContextSchema:
    llm_provider: str = "openai"

graph = StateGraph(State, context_schema=ContextSchema)
```

Truyền context lúc chạy bằng tham số `context`:

```python
graph.invoke(inputs, context={"llm_provider": "vllm"})
```

Đọc trong node qua object `Runtime`:

```python
from langgraph.runtime import Runtime

def node_a(state: State, runtime: Runtime[ContextSchema]):
    llm = get_llm(runtime.context.llm_provider)
    ...
```

```text
⚠️ `config_schema` là API cũ và đã deprecated — dùng `context_schema`.
   Đừng nhét config tĩnh vào config["configurable"] nữa;
   `configurable` giờ chủ yếu để mang thread_id và các key hạ tầng.
```

Phân biệt cho rõ:

```text
State   = dữ liệu chảy qua workflow, node đọc VÀ ghi
Context = dependency/config của một lần chạy, node chỉ đọc
Store   = dữ liệu bền vững xuyên nhiều lần chạy (§13.3)
```

---

# 4. Node

## 4.1. Node là gì?

Node là một bước xử lý trong graph.

Node có thể là:

```text
- function Python
- LLM call
- tool call
- agent
- router
- validator
- subgraph
```

Node thường có dạng:

```python
def node_name(state: AgentState) -> dict:
    # đọc state
    # xử lý
    # trả partial update
    return {
        "some_key": some_value
    }
```

Node có thể nhận thêm 2 tham số tùy chọn, LangGraph tiêm vào theo **type annotation**:

```python
from langchain_core.runnables import RunnableConfig
from langgraph.runtime import Runtime

def node_name(state: AgentState, config: RunnableConfig, runtime: Runtime[Ctx]):
    ...
```

```text
state   → state hiện tại
config  → thread_id, tags, metadata tracing
runtime → context (§3.3), store, stream_writer, execution_info,
          server_info, heartbeat, control (graceful shutdown)
```

Chỉ khai báo tham số nào thực sự cần — `def node(state)` vẫn hợp lệ.

Ví dụ:

```python
def classify_node(state: AgentState):
    query = state["user_query"].lower()

    if "luật" in query:
        intent = "legal_question"
    else:
        intent = "general_question"

    return {
        "intent": intent
    }
```

## 4.2. Node nên nhỏ hay lớn?

Không nên tạo một node khổng lồ làm tất cả:

```text
retrieve + write + validate + final
```

Nên tách:

```text
retrieve_node
→ draft_node
→ validator_node
→ final_node
```

Lý do:

```text
- dễ debug
- dễ checkpoint
- dễ retry riêng từng bước
- dễ stream tiến trình
- dễ human review
- dễ thay thế node
```

Tuy nhiên cũng không nên tách quá vụn. Nếu một bước chỉ là một dòng code đơn giản, không cần biến nó thành graph phức tạp.

## 4.3. Node caching

Node tốn kém (gọi API đắt, tính toán nặng) có thể được cache theo **input của node**.

Cần 2 thứ: cache lúc compile, và cache policy lúc add node.

```python
from langgraph.cache.memory import InMemoryCache
from langgraph.types import CachePolicy

builder.add_node("expensive_node", expensive_node, cache_policy=CachePolicy(ttl=3))

graph = builder.compile(cache=InMemoryCache())
```

Chạy lần 2 với cùng input sẽ trả về ngay và có cờ đánh dấu:

```python
print(graph.invoke({"x": 5}, stream_mode="updates"))
# [{'expensive_node': {'result': 10}}]

print(graph.invoke({"x": 5}, stream_mode="updates"))
# [{'expensive_node': {'result': 10}, '__metadata__': {'cached': True}}]
```

`CachePolicy` có 2 tham số:

```text
ttl       → thời gian sống của cache (giây). Không set = không hết hạn.
key_func  → hàm sinh cache key từ input. Mặc định: hash(pickle(input)).
```

Lưu ý: cache dựa trên input, nên **chỉ cache node idempotent** (§9.4). Cache một node
gửi email thì lần thứ hai email sẽ không được gửi — có thể đúng ý, có thể là bug.

---

# 5. Edge và Conditional Edge

## 5.1. Edge thường

Edge thường nối node này sang node khác.

```text
START → classify → retrieve → answer → END
```

Code:

```python
builder.add_edge(START, "classify")
builder.add_edge("classify", "retrieve")
builder.add_edge("retrieve", "answer")
builder.add_edge("answer", END)
```

## 5.2. Conditional Edge

Conditional edge dùng khi muốn rẽ nhánh dựa trên state.

Ví dụ:

```text
classify
 ├── legal_question → legal_node
 ├── coding_question → coding_node
 └── general_question → general_node
```

Code:

```python
def route_by_intent(state: AgentState):
    if state["intent"] == "legal_question":
        return "legal_node"
    if state["intent"] == "coding_question":
        return "coding_node"
    return "general_node"

builder.add_conditional_edges(
    "classify",
    route_by_intent,
    {
        "legal_node": "legal_node",
        "coding_node": "coding_node",
        "general_node": "general_node",
    }
)
```

## 5.3. Loop

Conditional edge cũng cho phép tạo vòng lặp.

Ví dụ validator kiểm tra câu trả lời:

```text
validator
 ├── valid → final
 └── invalid → revise_answer
```

Code:

```python
def route_after_validation(state: AgentState):
    if state["validation_result"]["valid"]:
        return "final"
    return "revise_answer"
```

Khi dùng loop, nên có giới hạn:

```python
if state["retry_count"] >= 2:
    return "final"
```

Nếu không, graph có thể lặp vô hạn.

---

# 6. Reducer

## 6.1. Reducer là gì?

Reducer là cách LangGraph gộp update vào state khi nhiều node cùng cập nhật một field.

Ví dụ field `agent_trace` cần append log từ nhiều node:

```python
from typing import Annotated, TypedDict, List, Dict, Any
import operator

class AgentState(TypedDict):
    agent_trace: Annotated[List[Dict[str, Any]], operator.add]
```

Nếu node A trả:

```python
{"agent_trace": [{"node": "A", "status": "done"}]}
```

Node B trả:

```python
{"agent_trace": [{"node": "B", "status": "done"}]}
```

Kết quả sẽ là:

```python
{
    "agent_trace": [
        {"node": "A", "status": "done"},
        {"node": "B", "status": "done"}
    ]
}
```

## 6.2. Khi nào cần reducer?

Cần reducer khi:

```text
- nhiều node cùng ghi một field
- graph có nhánh song song
- muốn append messages/logs/evidence
```

Ví dụ:

```python
messages: Annotated[list, operator.add]
agent_trace: Annotated[list, operator.add]
errors: Annotated[list, operator.add]
evidence: Annotated[list, operator.add]
```

Không phải field nào cũng cần reducer. Field như `final_answer` thường để ghi đè.

## 6.3. Bypass reducer bằng `Overwrite`

Đôi khi một field *có* reducer nhưng một node cụ thể lại cần **ghi đè** thay vì gộp.
Ví dụ điển hình: field `messages` cộng dồn, nhưng node summarize muốn thay cả lịch sử
bằng một bản tóm tắt.

```python
from typing import Annotated
import operator
from langgraph.types import Overwrite

class State(TypedDict):
    messages: Annotated[list, operator.add]

def node_a(state: State):
    # update bình thường → đi qua reducer (operator.add)
    return {"messages": ["a"]}

def summarize_node(state: State):
    # Overwrite → bỏ qua reducer, thay thẳng toàn bộ giá trị
    return {"messages": Overwrite([summary_message])}
```

```text
Lưu ý: nếu nhiều node cùng trả Overwrite cho CÙNG một field trong cùng một
super-step, LangGraph sẽ raise InvalidUpdateError.
```

Trước khi có `Overwrite`, người ta phải lách bằng reducer tự viết có "lệnh đặc biệt"
— nay không cần nữa.

---

# 7. Workflow và Agent trong LangGraph

## 7.1. Workflow là gì?

Workflow là luồng xử lý tổng thể:

```text
START
↓
classify
↓
retrieve
↓
draft
↓
validate
↓
final
↓
END
```

Workflow quyết định:

```text
- bước nào chạy trước
- bước nào chạy sau
- bước nào chạy song song
- bước nào lặp lại
- khi nào dừng
```

## 7.2. Agent là gì?

Agent là một node hoặc subgraph có vai trò xử lý cụ thể.

Ví dụ:

```text
Supervisor Agent → chọn route
Retriever Agent → tìm thông tin
Writer Agent → viết câu trả lời
Validator Agent → kiểm chứng câu trả lời
```

Nhưng không phải node nào cũng là agent.

Ví dụ:

```text
merge_evidence_node → chỉ là Python node
format_final_node → chỉ là deterministic node
```

Nguyên tắc:

```text
Workflow điều khiển agent.
Agent xử lý một nhiệm vụ trong workflow.
State là nơi agent để lại kết quả.
```

## 7.3. Agent giao tiếp với nhau như thế nào?

Cách tốt nhất là giao tiếp qua state.

```text
Agent A update state.
Agent B đọc state đã update.
Agent B update state.
Agent C đọc state mới.
```

Ví dụ:

```text
Retriever Agent → ghi retrieved_docs
Writer Agent → đọc retrieved_docs, ghi draft_answer
Validator Agent → đọc draft_answer, ghi validation_result
```

Không nên để agent chat tự do với nhau nếu cần production ổn định.

---

# 8. Checkpoint và Persistence

## 8.1. Checkpoint là gì?

Checkpoint là bản lưu snapshot của state tại một thời điểm.

```text
State = dữ liệu hiện tại
Checkpoint = bản save của state
```

Ví dụ sau `retrieve_node`, checkpoint có thể chứa:

```python
{
    "user_query": "...",
    "intent": "legal_question",
    "retrieved_docs": [...],
    "draft_answer": "",
    "final_answer": ""
}
```

## 8.2. Persistence là gì?

Persistence là khả năng lưu checkpoint để graph có thể:

```text
- resume khi lỗi
- lưu short-term memory theo thread
- debug history
- time travel
- human-in-the-loop
```

Bật persistence bằng checkpointer:

```python
from langgraph.checkpoint.memory import InMemorySaver

checkpointer = InMemorySaver()
graph = builder.compile(checkpointer=checkpointer)
```

Khi chạy cần truyền `thread_id`:

```python
config = {
    "configurable": {
        "thread_id": "demo-thread-001"
    }
}

result = await graph.ainvoke(initial_state, config=config)
```

## 8.3. Thread là gì?

`thread_id` là ID của một phiên chạy/conversation.

```text
thread_id = "chat-001"
thread_id = "case-abc"
thread_id = "workflow-run-001"
```

Mỗi thread có checkpoint history riêng.

## 8.4. Lấy state hiện tại

```python
snapshot = await graph.aget_state(config)
print(snapshot.values)
```

## 8.5. Durability mode — đánh đổi giữa tốc độ và độ bền

Có checkpointer rồi vẫn còn một lựa chọn nữa: **ghi checkpoint lúc nào**. Truyền
`durability` vào bất kỳ method chạy graph nào:

```python
graph.stream(
    {"input": "test"},
    durability="sync",
)
```

Ba mức, từ nhanh nhất tới bền nhất:

| Mode | Cơ chế | Đánh đổi |
|---|---|---|
| `"exit"` | Chỉ ghi khi graph kết thúc (thành công, lỗi, hoặc interrupt HITL) | Nhanh nhất. **Không** khôi phục được nếu process chết giữa chừng |
| `"async"` (mặc định) | Ghi bất đồng bộ trong khi step kế tiếp đang chạy | Cân bằng. Vẫn có rủi ro nhỏ mất checkpoint nếu crash đúng lúc |
| `"sync"` | Ghi xong mới cho step kế tiếp chạy | Bền nhất, chậm hơn |

Chọn thế nào:

```text
"exit"  → workflow dài, không cần resume giữa chừng, ưu tiên throughput
"async" → mặc định, hợp hầu hết trường hợp
"sync"  → workflow có side effect / tiền bạc / bắt buộc audit từng bước
```

```text
⚠️ `checkpoint_during` là tham số cũ và đã deprecated → dùng `durability`.
   Tương ứng: checkpoint_during=True → "async", False → "exit".
   `durability` không có tác dụng nếu graph không có checkpointer.
```

## 8.6. Xem history checkpoint

```python
history = []

async for snapshot in graph.aget_state_history(config):
    history.append(snapshot)

for i, snapshot in enumerate(history):
    print("Checkpoint", i)
    print("Next:", snapshot.next)
    print("State keys:", snapshot.values.keys())
```

---

# 9. Fault Tolerance

Fault tolerance nghĩa là graph chịu lỗi và phục hồi lỗi.

Trong LangGraph, fault tolerance thường gồm:

```text
1. Checkpoint
2. Retry
3. Timeout
4. Error handler
5. Fallback
6. Idempotency
```

Ba cơ chế cấp node (timeout / retry / error handler) chạy theo **thứ tự cố định**:

```text
node ném exception (kể cả NodeTimeoutError do timeout)
        ↓
retry_policy còn lượt và khớp điều kiện?  → chạy lại
        ↓ hết lượt hoặc không có retry_policy
error_handler?                            → chạy handler, có thể route đi nơi khác
        ↓ không có handler
lỗi nổi lên, graph dừng
```

## 9.1. Checkpoint

Nếu node lỗi, checkpoint giúp không mất tiến trình.

Ví dụ:

```text
classify OK
retrieve OK
draft lỗi
```

Có checkpoint thì có thể resume từ trạng thái đã retrieve xong.

## 9.2. Retry

Retry dùng cho lỗi tạm thời:

```text
- model timeout
- API connection reset
- tool server bận
- database tạm lỗi
```

Ví dụ:

```python
from langgraph.types import RetryPolicy

builder.add_node(
    "draft",
    draft_node,
    retry_policy=RetryPolicy(
        max_attempts=3,
        initial_interval=1.0,
        backoff_factor=2.0,
        max_interval=10.0,
    )
)
```

Muốn tự quyết lỗi nào đáng retry:

```python
from langgraph.types import RetryPolicy, default_retry_on

def custom_retry_on(exc: Exception) -> bool:
    if isinstance(exc, MyFatalError):
        return False
    return default_retry_on(exc)

builder.add_node(
    "draft",
    draft_node,
    retry_policy=RetryPolicy(max_attempts=3, retry_on=custom_retry_on),
)
```

`retry_policy` cũng nhận một **sequence** policy — policy đầu tiên khớp sẽ được áp dụng.

## 9.3. Timeout theo node (LangGraph ≥ 1.2)

Retry không cứu được node bị *treo*: không lỗi, không xong, chờ mãi. Đó là việc của
`timeout=` trên `add_node`:

```python
from datetime import timedelta
from langgraph.types import TimeoutPolicy

# Cap wall-clock đơn giản
builder.add_node("call_model", call_model, timeout=60)
builder.add_node("call_model", call_model, timeout=timedelta(minutes=2))

# Tách riêng giới hạn chạy và giới hạn "đứng im"
builder.add_node(
    "call_model",
    call_model,
    timeout=TimeoutPolicy(run_timeout=120, idle_timeout=30),
)
```

Phân biệt hai loại:

```text
run_timeout  → trần cứng cho MỘT lần chạy, không bao giờ được reset.
idle_timeout → chỉ bắn khi node ngừng có tiến triển trong khoảng thời gian đó;
               đồng hồ RESET mỗi khi node phát tín hiệu tiến triển.
```

Đặt cả hai thì cái nào bắn trước sẽ hủy lần chạy đó.

```text
⚠️ Timeout chỉ áp dụng cho node ASYNC.
   Node sync có timeout sẽ bị từ chối ngay lúc compile.
   Muốn bọc blocking I/O: dùng asyncio.to_thread bên trong async node.
```

Khi timeout bắn, LangGraph raise `NodeTimeoutError` với đủ ngữ cảnh
(`elapsed`, `kind` là `"idle"` hay `"run"`, `idle_timeout`, `run_timeout`).
Lỗi này **retryable mặc định**, nên ghép timeout với retry chạy được ngay:

```python
from langgraph.types import RetryPolicy, TimeoutPolicy

builder.add_node(
    "call_model",
    call_model,
    timeout=TimeoutPolicy(idle_timeout=30),
    retry_policy=RetryPolicy(max_attempts=3),
)
```

Mỗi lần retry, đồng hồ timeout reset và write của lần chạy hỏng bị xóa trước khi thử lại.

Với map-reduce dùng `Send`, có thể override timeout cho từng lần push:

```python
from langgraph.types import Send, TimeoutPolicy

Send("process_item", {"item": item}, timeout=TimeoutPolicy(idle_timeout=15))
```

## 9.4. Error handler theo node (LangGraph ≥ 1.2)

Error handler chạy **sau khi node lỗi và retry đã cạn**. Nó nhận state, có thể update
state và **route sang node khác** bằng `Command` — đúng mô hình Saga/compensation.

```python
from langgraph.errors import NodeError
from langgraph.types import Command, RetryPolicy

def charge_payment(state: State) -> State:
    raise RuntimeError("payment gateway timeout")

def payment_error_handler(state: State, error: NodeError) -> Command:
    return Command(
        update={"status": f"compensated: {error.error}"},
        goto="finalize",
    )

builder.add_node(
    "charge_payment",
    charge_payment,
    retry_policy=RetryPolicy(max_attempts=3, retry_on=ConnectionError),
    error_handler=payment_error_handler,
)
```

`NodeError` là frozen dataclass có 2 field:

```text
node  → tên node đã lỗi
error → exception mà node ném ra
```

Tham số `error: NodeError` là **opt-in**, tiêm theo type annotation giống `runtime`.
Handler không cần ngữ cảnh lỗi thì viết `(state)` hoặc `(state, runtime)` cũng được.

Giá trị thiết kế: *khi nào retry* và *khi nào đền bù* được cấu hình độc lập nhau,
không phải nhét chung vào một khối try/except trong node.

## 9.5. Fallback

Fallback dùng khi retry vẫn thất bại.

Ví dụ:

```text
- LLM validator lỗi → dùng rule-based validator
- search tool lỗi → dùng cached results
- graph query lỗi → trả lời dựa trên evidence còn lại
```

Node có thể bắt lỗi và ghi vào state:

```python
def some_node(state):
    try:
        result = risky_operation()
        return {"result": result}
    except Exception as e:
        return {
            "errors": [{"node": "some_node", "error": str(e)}],
            "fallback_mode": "enabled"
        }
```

## 9.6. Idempotency

Node idempotent nghĩa là chạy lại nhiều lần không gây hậu quả sai.

An toàn khi chạy lại:

```text
- search
- read database
- rerank
- generate draft
```

Nguy hiểm nếu chạy lại:

```text
- send email
- delete file
- insert database
- charge payment
```

Với node có side effect, cần:

```text
- run_id
- request_id
- kiểm tra đã thực hiện chưa
- ghi đè thay vì tạo mới
- human approval trước khi thực hiện
```

---

# 10. Streaming / Event Streaming

## 10.1. Streaming là gì?

Streaming giúp quan sát graph đang chạy theo thời gian thực.

Thay vì:

```python
result = await graph.ainvoke(initial_state)
```

Bạn dùng:

```python
async for chunk in graph.astream(initial_state, stream_mode="updates"):
    print(chunk)
```

## 10.2. Các stream mode quan trọng

### `updates`

Stream phần update sau mỗi node.

```python
async for event in graph.astream(
    initial_state,
    config=config,
    stream_mode="updates",
):
    print(event)
```

Ví dụ output:

```python
{
    "retrieve": {
        "retrieved_docs": [...]
    }
}
```

### `values`

Stream toàn bộ state sau mỗi bước.

```python
async for state in graph.astream(
    initial_state,
    config=config,
    stream_mode="values",
):
    print(state)
```

### `messages`

Stream token/message từ LLM.

```python
async for message, metadata in graph.astream(
    initial_state,
    config=config,
    stream_mode="messages",
):
    print(message.content, end="")
```

### `custom`

Cho phép node tự phát event.

```python
from langgraph.config import get_stream_writer

def retrieve_node(state):
    writer = get_stream_writer()
    writer({"stage": "search", "status": "running"})
    return {"retrieved_docs": []}
```

Chạy:

```python
async for event in graph.astream(
    initial_state,
    config=config,
    stream_mode="custom",
):
    print(event)
```

### `checkpoints`

Stream sự kiện checkpoint.

### `tasks`

Stream sự kiện bắt đầu/kết thúc của từng task (node) — hữu ích để dựng UI theo dõi
node nào đang chạy, node nào lỗi, mà không cần bật `debug` cho nặng.

### `debug`

Stream nhiều thông tin debug hơn.

## 10.3. Dùng streaming khi nào?

```text
updates     → debug node update
values      → học state thay đổi thế nào
messages    → UI chat token streaming
custom      → progress của tool/OCR/search
tasks       → theo dõi vòng đời node (UI trạng thái pipeline)
checkpoints → quan sát điểm lưu
debug       → debug sâu
```

Có thể truyền list nhiều mode cùng lúc:

```python
async for mode, chunk in graph.astream(
    initial_state,
    config=config,
    stream_mode=["updates", "messages"],
):
    ...
```

---

# 11. Interrupts / Human-in-the-loop

## 11.1. Interrupt là gì?

Interrupt là cơ chế dừng graph có chủ đích để chờ input từ bên ngoài.

```text
Graph chạy đến một node
→ interrupt
→ graph pause
→ người dùng/human phản hồi
→ graph resume
```

Interrupt thường dùng cho human-in-the-loop.

Ví dụ:

```text
Writer tạo draft
↓
Human review interrupt
↓
Validator
↓
Final
```

## 11.2. Code interrupt

```python
from langgraph.types import interrupt

def human_review_node(state):
    human_response = interrupt({
        "type": "review_required",
        "draft_answer": state["draft_answer"],
        "question": "Bạn có duyệt câu trả lời này không?"
    })

    return {
        "human_review": human_response,
        "draft_answer": human_response.get(
            "edited_answer",
            state["draft_answer"]
        )
    }
```

## 11.3. Resume sau interrupt

```python
from langgraph.types import Command

resume_value = {
    "approved": True,
    "comment": "OK"
}

result = await graph.ainvoke(
    Command(resume=resume_value),
    config=config,
)
```

Interrupt cần checkpointer và `thread_id`.

## 11.4. Khi nào nên interrupt?

Nên interrupt trước các bước:

```text
- gửi email
- ghi database
- chạy SQL nguy hiểm
- xóa file
- xuất báo cáo chính thức
- trả lời pháp lý quan trọng
- thực hiện tool có side effect
```

Không nên interrupt mọi bước vì workflow sẽ chậm và khó dùng.

---

# 12. Time Travel

## 12.1. Time travel là gì?

Time travel là khả năng quay lại checkpoint cũ.

Có 2 thao tác chính:

```text
Replay → chạy lại từ checkpoint cũ
Fork → sửa state ở checkpoint cũ rồi chạy nhánh mới
```

## 12.2. Replay

Replay dùng state ở checkpoint cũ và chạy lại phần sau checkpoint.

```python
history = []

async for snapshot in graph.aget_state_history(config):
    history.append(snapshot)

target = history[3]

replayed = await graph.ainvoke(
    None,
    config=target.config
)
```

Ý nghĩa:

```text
Node trước checkpoint không chạy lại.
Node sau checkpoint chạy lại.
```

## 12.3. Fork

Fork là sửa state ở checkpoint cũ rồi chạy tiếp.

```python
target = history[3]

fork_config = await graph.aupdate_state(
    target.config,
    {
        "retrieved_docs": corrected_docs,
        "draft_answer": "",
        "validation_result": {},
        "final_answer": "",
    },
)

forked_result = await graph.ainvoke(
    None,
    config=fork_config,
)
```

## 12.4. Dùng time travel để làm gì?

```text
- debug vì sao answer sai
- sửa evidence rồi chạy lại writer
- thử route khác
- so sánh nhiều output từ cùng một checkpoint
- không cần chạy lại bước tốn thời gian
```

## 12.5. Lưu ý side effect

Nếu replay/fork chạy lại node có side effect, có thể gây hậu quả.

Ví dụ:

```text
- gửi email 2 lần
- ghi database trùng
- tạo nhiều file
```

Vì vậy node side effect phải idempotent hoặc cần interrupt trước khi chạy.

---

# 13. Memory

## 13.1. Memory là gì?

Memory là khả năng agent/workflow nhớ ngữ cảnh.

Trong LangGraph có 2 loại chính:

```text
Short-term memory
Long-term memory
```

## 13.2. Short-term memory

Short-term memory là memory trong một thread/conversation.

Nó thường nằm trong state và được persist bằng checkpoint.

Ví dụ:

```python
class AgentState(TypedDict):
    messages: Annotated[list, operator.add]
    user_query: str
    final_answer: str
```

Cùng `thread_id` thì graph có thể giữ context của conversation.

```python
config = {
    "configurable": {
        "thread_id": "chat-001"
    }
}
```

## 13.3. Long-term memory

Long-term memory là memory xuyên nhiều thread/session.

Ví dụ lưu:

```text
- user preference
- style trả lời
- project context
- cấu hình hệ thống
- quyết định đã được user chấp nhận
```

Dạng lưu thường là store/database.

Ví dụ:

```python
from langgraph.store.memory import InMemoryStore

store = InMemoryStore()
namespace = ("user_memory", "user_001")

store.put(
    namespace,
    "answer_style",
    {
        "format": "concise",
        "language": "vi"
    }
)
```

Đọc lại:

```python
memory = store.get(namespace, "answer_style")
print(memory.value)
```

## 13.4. Persistence khác Memory

```text
Persistence = cơ chế lưu checkpoint/state.
Memory = cách sử dụng state/store để nhớ thông tin.
```

Nói cách khác:

```text
Persistence là hạ tầng.
Memory là chức năng xây trên hạ tầng đó.
```

## 13.5. Không nên lưu mọi thứ vào long-term memory

Không nên lưu:

```text
- toàn bộ trace dài
- toàn bộ tài liệu
- thông tin ngắn hạn
- dữ liệu nhạy cảm không cần thiết
- thông tin dễ lỗi thời
```

Nên lưu:

```text
- preference rõ ràng
- cấu hình lâu dài
- thông tin có ích xuyên nhiều phiên
```

---

# 14. Subgraph

## 14.1. Subgraph là gì?

Subgraph là graph con nằm trong graph cha.

```text
Main Graph
├── Subgraph A
├── Subgraph B
└── Subgraph C
```

Ví dụ:

```text
Main Graph:
START
↓
Supervisor
↓
Research Subgraph
↓
Writer
↓
Validator
↓
END
```

Bên trong Research Subgraph:

```text
rewrite_query
↓
search
↓
rerank
↓
pack_results
```

## 14.2. Vì sao cần subgraph?

Subgraph giúp:

```text
- chia workflow lớn thành module nhỏ
- giữ main graph gọn
- cho mỗi module có state riêng
- dễ test riêng
- dễ debug riêng
- dễ tái sử dụng
```

Nếu graph quá lớn:

```text
START → classify → rewrite → search1 → search2 → merge → rerank → pack → write → validate → review → final
```

nên tách:

```text
START → classify → Retrieval Subgraph → Writer → Validator → END
```

## 14.3. Khi nào nên dùng subgraph?

Nên dùng khi một phần workflow:

```text
- có nhiều bước
- có state nội bộ riêng
- cần tái sử dụng
- cần debug riêng
- đủ lớn để module hóa
```

Không nên dùng subgraph cho logic quá nhỏ như:

```text
- parse_json
- merge 2 list
- format một string
```

## 14.4. Hai cách dùng subgraph

### Cách 1: Add subgraph as a node

Dùng khi parent graph và subgraph có shared state keys.

Parent state:

```python
class ParentState(TypedDict):
    user_query: str
    retrieved_docs: list
```

Subgraph state cũng dùng:

```python
class RetrievalState(TypedDict):
    user_query: str
    retrieved_docs: list
```

Add trực tiếp:

```python
builder.add_node("retrieval", retrieval_subgraph)
```

### Cách 2: Call subgraph inside a wrapper node

Dùng khi parent và subgraph có state schema khác nhau.

Parent state:

```python
class ParentState(TypedDict):
    user_query: str
    retrieved_docs: list
```

Subgraph state:

```python
class RetrievalSubgraphState(TypedDict):
    query: str
    rewritten_query: str
    raw_results: list
    reranked_results: list
```

Wrapper node:

```python
async def retrieval_subgraph_node(state: ParentState):
    sub_input = {
        "query": state["user_query"],
        "rewritten_query": "",
        "raw_results": [],
        "reranked_results": [],
    }

    sub_output = await retrieval_subgraph.ainvoke(sub_input)

    return {
        "retrieved_docs": sub_output["reranked_results"]
    }
```

Cách 2 thường sạch hơn cho hệ lớn, vì parent state không bị phình bởi state nội bộ của subgraph.

## 14.5. Subgraph khác agent như thế nào?

Agent là vai trò xử lý.

Subgraph là workflow con.

Một agent có thể là:

```text
- một node đơn giản
- một subgraph phức tạp
```

Ví dụ:

```text
Simple Retriever Agent = 1 node
Advanced Retriever Agent = subgraph gồm rewrite → search → rerank → pack
```

## 14.6. Subgraph với checkpoint

Nếu graph cha compile với checkpointer, subgraph có thể được quản lý trong cùng tiến trình checkpoint.

```python
checkpointer = InMemorySaver()
parent_graph = parent_builder.compile(checkpointer=checkpointer)
```

## 14.7. Subgraph với streaming

Có thể stream parent graph để thấy subgraph như một node.

Nếu muốn xem chi tiết bên trong subgraph, có thể:

```text
- dùng debug stream
- dùng custom stream trong các node con
- stream trực tiếp subgraph khi test riêng
```

---

# 15. Code mẫu tổng hợp

Dưới đây là code tối giản minh họa các thành phần chính.

```python
import operator
from typing import TypedDict, Annotated, List, Dict, Any

from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import RetryPolicy


class AgentState(TypedDict):
    user_query: str
    intent: str

    retrieved_docs: List[Dict[str, Any]]
    draft_answer: str
    validation_result: Dict[str, Any]
    final_answer: str

    retry_count: int
    errors: Annotated[List[Dict[str, Any]], operator.add]
    agent_trace: Annotated[List[Dict[str, Any]], operator.add]


def classify_node(state: AgentState):
    query = state["user_query"].lower()

    if "luật" in query or "điều" in query:
        intent = "legal_question"
    else:
        intent = "general_question"

    return {
        "intent": intent,
        "agent_trace": [
            {"node": "classify", "intent": intent}
        ]
    }


def retrieve_node(state: AgentState):
    docs = [
        {
            "source": "demo",
            "content": "Đây là tài liệu demo liên quan đến câu hỏi."
        }
    ]

    return {
        "retrieved_docs": docs,
        "agent_trace": [
            {"node": "retrieve", "num_docs": len(docs)}
        ]
    }


def draft_node(state: AgentState):
    if not state["retrieved_docs"]:
        return {
            "draft_answer": "Không tìm thấy tài liệu phù hợp."
        }

    answer = f"Dựa trên tài liệu: {state['retrieved_docs'][0]['content']}"

    return {
        "draft_answer": answer,
        "agent_trace": [
            {"node": "draft", "status": "done"}
        ]
    }


def validate_node(state: AgentState):
    valid = bool(state["draft_answer"]) and "tài liệu" in state["draft_answer"]

    return {
        "validation_result": {
            "valid": valid,
            "reason": "Có căn cứ" if valid else "Thiếu căn cứ"
        },
        "agent_trace": [
            {"node": "validate", "valid": valid}
        ]
    }


def revise_node(state: AgentState):
    return {
        "draft_answer": state["draft_answer"] + "\nBản sửa: bổ sung căn cứ rõ hơn.",
        "retry_count": state["retry_count"] + 1,
        "agent_trace": [
            {"node": "revise", "retry_count": state["retry_count"] + 1}
        ]
    }


def final_node(state: AgentState):
    if state["validation_result"].get("valid"):
        final_answer = state["draft_answer"]
    else:
        final_answer = "Không đủ căn cứ để trả lời chắc chắn."

    return {
        "final_answer": final_answer,
        "agent_trace": [
            {"node": "final", "status": "done"}
        ]
    }


def route_after_validate(state: AgentState):
    if state["validation_result"].get("valid"):
        return "final"

    if state["retry_count"] >= 2:
        return "final"

    return "revise"


def build_graph(checkpointer=None):
    builder = StateGraph(AgentState)

    builder.add_node("classify", classify_node)

    builder.add_node(
        "retrieve",
        retrieve_node,
        retry_policy=RetryPolicy(max_attempts=3)
    )

    builder.add_node("draft", draft_node)
    builder.add_node("validate", validate_node)
    builder.add_node("revise", revise_node)
    builder.add_node("final", final_node)

    builder.add_edge(START, "classify")
    builder.add_edge("classify", "retrieve")
    builder.add_edge("retrieve", "draft")
    builder.add_edge("draft", "validate")

    builder.add_conditional_edges(
        "validate",
        route_after_validate,
        {
            "final": "final",
            "revise": "revise",
        }
    )

    builder.add_edge("revise", "validate")
    builder.add_edge("final", END)

    return builder.compile(checkpointer=checkpointer)


checkpointer = InMemorySaver()
graph = build_graph(checkpointer=checkpointer)

initial_state = {
    "user_query": "Giải thích LangGraph là gì?",
    "intent": "",
    "retrieved_docs": [],
    "draft_answer": "",
    "validation_result": {},
    "final_answer": "",
    "retry_count": 0,
    "errors": [],
    "agent_trace": [],
}

config = {
    "configurable": {
        "thread_id": "demo-langgraph-001"
    }
}

# Trong notebook:
# result = await graph.ainvoke(initial_state, config=config)

# Stream updates:
# async for event in graph.astream(initial_state, config=config, stream_mode="updates"):
#     print(event)
```

---

# 16. Tóm tắt tư duy thiết kế

## 16.1. Công thức tổng quát

```text
LangGraph = State + Nodes + Edges + Reducers + Checkpoints + Streaming + Control
```

## 16.2. Vai trò từng phần

| Thành phần | Vai trò |
|---|---|
| State | Lưu dữ liệu workflow |
| Context (`context_schema`) | Dependency/config của một lần chạy, node chỉ đọc |
| Node | Xử lý một bước |
| Edge | Điều hướng bước tiếp theo |
| Conditional Edge | Rẽ nhánh / loop |
| Reducer | Gộp update từ nhiều node |
| `Overwrite` | Bỏ qua reducer, ghi đè thẳng |
| Checkpoint | Lưu snapshot state |
| Persistence | Lưu checkpoint theo thread |
| Durability mode | Chọn ghi checkpoint lúc nào (`exit`/`async`/`sync`) |
| Retry policy | Chạy lại node khi lỗi tạm thời |
| Timeout policy | Cắt node chạy quá lâu / đứng im |
| Error handler | Đền bù + route sau khi retry cạn |
| Cache policy | Cache kết quả node theo input |
| Streaming | Quan sát graph đang chạy |
| Interrupt | Dừng graph để human can thiệp |
| Time travel | Replay/fork từ checkpoint cũ |
| Memory | Nhớ ngữ cảnh ngắn hạn/dài hạn |
| Subgraph | Module hóa graph lớn |

## 16.3. Nguyên tắc thực tế

```text
1. Thiết kế state trước.
2. Tách node theo ranh giới logic và checkpoint.
3. Không biến mọi thứ thành agent.
4. Bước deterministic thì dùng function/tool.
5. Bước reasoning/generation thì dùng LLM node/agent.
6. Với loop phải có giới hạn retry.
7. Với side effect phải idempotent.
8. Với workflow lớn thì dùng subgraph.
9. Với human decision thì dùng interrupt.
10. Với debug/production thì bật persistence + streaming.
```

## 16.4. Câu chốt

```text
LangGraph không phải chỉ là framework gọi agent.
LangGraph là runtime điều phối workflow có trạng thái, có khả năng lưu, quan sát, dừng, sửa, chạy lại và module hóa.
```

---

# 17. Nguồn tham khảo chính

- Graph API overview: https://docs.langchain.com/oss/python/langgraph/graph-api
- Persistence: https://docs.langchain.com/oss/python/langgraph/persistence
- Checkpointers (durability modes): https://docs.langchain.com/oss/python/langgraph/checkpointers
- Fault tolerance (timeout / retry / error handler): https://docs.langchain.com/oss/python/langgraph/fault-tolerance
- Stores: https://docs.langchain.com/oss/python/langgraph/stores
- API reference: https://reference.langchain.com/python/langgraph/

---

*Cập nhật tài liệu: 2026-08-03 — đối chiếu docs LangGraph 1.2*

*Thay đổi so với bản 2026-06-03: thêm §3.3 runtime context (`context_schema` thay
`config_schema` đã deprecated), §4.2 chữ ký node có `runtime`, §4.3 node caching,
§6.3 `Overwrite`, §8.5 durability mode (`durability` thay `checkpoint_during`),
§9.3 timeout theo node và §9.4 error handler (đều cần langgraph ≥ 1.2),
§10.2 stream mode `tasks`.*
