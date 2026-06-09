# Tổng hợp vLLM để chạy LLM local

> Tài liệu này tập trung vào **vLLM** như một runtime để chạy và phục vụ LLM local: cài đặt, offline inference, OpenAI-compatible server, cấu hình GPU/VRAM/KV cache, batching, parallelism, quantization, structured outputs, LoRA, streaming, tích hợp LangChain/LangGraph và troubleshooting.

---

## Mục lục

1. [vLLM là gì?](#1-vllm-là-gì)
2. [vLLM giải quyết vấn đề gì?](#2-vllm-giải-quyết-vấn-đề-gì)
3. [Kiến trúc tư duy khi chạy LLM local](#3-kiến-trúc-tư-duy-khi-chạy-llm-local)
4. [Cài đặt vLLM](#4-cài-đặt-vllm)
5. [Offline inference](#5-offline-inference)
6. [OpenAI-compatible server](#6-openai-compatible-server)
7. [Các API endpoint quan trọng](#7-các-api-endpoint-quan-trọng)
8. [Gọi vLLM bằng OpenAI client](#8-gọi-vllm-bằng-openai-client)
9. [Gọi vLLM bằng LangChain](#9-gọi-vllm-bằng-langchain)
10. [Các tham số serving quan trọng](#10-các-tham-số-serving-quan-trọng)
11. [GPU memory, KV cache và context length](#11-gpu-memory-kv-cache-và-context-length)
12. [Batching, throughput và latency](#12-batching-throughput-và-latency)
13. [Parallelism và multi-GPU](#13-parallelism-và-multi-gpu)
14. [Quantization](#14-quantization)
15. [Structured Outputs / Guided Decoding](#15-structured-outputs--guided-decoding)
16. [LoRA serving](#16-lora-serving)
17. [Multimodal model](#17-multimodal-model)
18. [Streaming](#18-streaming)
19. [Tích hợp với LangChain/LangGraph](#19-tích-hợp-với-langchainlanggraph)
20. [Production checklist](#20-production-checklist)
21. [Troubleshooting](#21-troubleshooting)
22. [Lệnh mẫu thực tế](#22-lệnh-mẫu-thực-tế)
23. [Tóm tắt tư duy thiết kế](#23-tóm-tắt-tư-duy-thiết-kế)
24. [Nguồn tham khảo chính](#24-nguồn-tham-khảo-chính)

---

# 1. vLLM là gì?

**vLLM** là thư viện inference/serving cho LLM, được thiết kế để chạy model hiệu quả với throughput cao và quản lý bộ nhớ tốt.

Có thể hiểu ngắn:

```text
vLLM = runtime/server để chạy LLM local hoặc self-hosted
```

vLLM thường dùng để:

```text
- chạy LLM local trên GPU
- phục vụ model qua HTTP server
- cung cấp OpenAI-compatible API
- tăng throughput nhờ batching/scheduling
- quản lý KV cache hiệu quả
- dùng cho chatbot, RAG, agent, LangChain/LangGraph
```

Một mô hình triển khai phổ biến:

```text
Client / App / LangChain / LangGraph
↓
OpenAI-compatible API
↓
vLLM server
↓
GPU
↓
LLM weights + KV cache
```

---

# 2. vLLM giải quyết vấn đề gì?

Khi chạy LLM local bằng Transformers thuần, thường gặp các vấn đề:

```text
- serving nhiều request kém hiệu quả
- batching thủ công khó
- quản lý KV cache khó
- GPU memory dễ lãng phí
- API không chuẩn OpenAI
- khó tích hợp với app/agent
```

vLLM giải quyết bằng cách cung cấp:

```text
- OpenAI-compatible server
- request scheduling
- continuous batching
- efficient KV cache management
- tensor parallel / pipeline parallel
- streaming responses
- structured outputs
- LoRA serving
- nhiều backend phần cứng
```

Câu ngắn:

```text
vLLM biến model local thành một model server có thể dùng như OpenAI API.
```

---

# 3. Kiến trúc tư duy khi chạy LLM local

Khi triển khai LLM local, nên chia thành 3 tầng:

```text
Application layer
- LangChain
- LangGraph
- FastAPI
- Chat UI
- Agent system

Serving layer
- vLLM OpenAI-compatible server

Model/GPU layer
- model weights
- tokenizer/chat template
- KV cache
- CUDA kernels
- GPU memory
```

Ví dụ:

```text
User
↓
LangGraph workflow
↓
ChatOpenAI(base_url="http://localhost:8000/v1")
↓
vLLM server
↓
Qwen/Llama/Mistral model on GPU
```

Điểm quan trọng:

```text
Không nên để mỗi agent tự load model.
Nên load model một lần bằng vLLM server.
Nhiều agent/app gửi request vào cùng server.
```

---

# 4. Cài đặt vLLM

## 4.1. Yêu cầu cơ bản

vLLM thường yêu cầu:

```text
- Linux được khuyến nghị cho GPU server
- Python 3.10+
- CUDA/NVIDIA driver phù hợp nếu dùng NVIDIA GPU
- GPU đủ VRAM cho model + KV cache
```

vLLM hỗ trợ nhiều nền tảng phần cứng, bao gồm NVIDIA CUDA, AMD ROCm, Intel XPU, CPU và một số backend khác.

## 4.2. Cài bằng pip

```bash
pip install vllm
```

Hoặc dùng `uv`:

```bash
uv pip install vllm
```

## 4.3. Kiểm tra version

```bash
vllm --version
```

Nếu command `vllm` chưa nhận, kiểm tra virtualenv/path.

---

# 5. Offline inference

Offline inference là dùng vLLM trong Python script, không mở HTTP server.

```python
from vllm import LLM, SamplingParams

llm = LLM(model="Qwen/Qwen2.5-7B-Instruct")

sampling_params = SamplingParams(
    temperature=0.1,
    max_tokens=256,
)

outputs = llm.generate(
    ["Giải thích vLLM là gì."],
    sampling_params,
)

for output in outputs:
    print(output.outputs[0].text)
```

Dùng offline inference khi:

```text
- batch inference
- benchmark nội bộ
- xử lý dataset
- không cần HTTP API
```

Dùng server khi:

```text
- chatbot
- agent
- LangChain/LangGraph
- nhiều client
- production service
```

---

# 6. OpenAI-compatible server

Đây là cách dùng phổ biến nhất.

vLLM có thể chạy server tương thích với OpenAI API.

```bash
vllm serve Qwen/Qwen2.5-7B-Instruct \
  --host 0.0.0.0 \
  --port 8000 \
  --served-model-name local-qwen
```

Sau đó API base URL:

```text
http://localhost:8000/v1
```

Kiểm tra model list:

```bash
curl http://localhost:8000/v1/models
```

Nếu không set `--served-model-name`, model ID có thể là tên/path model gốc, ví dụ:

```text
Qwen/Qwen2.5-7B-Instruct
```

---

# 7. Các API endpoint quan trọng

Khi vLLM server chạy, thường có các route:

```text
/v1/models
/v1/chat/completions
/v1/completions
/health
/metrics
/tokenize
/detokenize
/docs
```

## 7.1. Check server health

```bash
curl http://localhost:8000/health
```

## 7.2. List models

```bash
curl http://localhost:8000/v1/models
```

## 7.3. Chat completions

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "local-qwen",
    "messages": [
      {"role": "user", "content": "Xin chào"}
    ],
    "temperature": 0.1,
    "max_tokens": 256
  }'
```

## 7.4. Metrics

```bash
curl http://localhost:8000/metrics
```

Dùng cho monitoring/Prometheus.

---

# 8. Gọi vLLM bằng OpenAI client

Vì vLLM tương thích OpenAI API, có thể dùng OpenAI Python client.

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="EMPTY",
)

response = client.chat.completions.create(
    model="local-qwen",
    messages=[
        {"role": "user", "content": "Giải thích vLLM ngắn gọn."}
    ],
    temperature=0.1,
    max_tokens=256,
)

print(response.choices[0].message.content)
```

Nếu bị lỗi:

```text
The model `local-qwen` does not exist
```

hãy kiểm tra:

```bash
curl http://localhost:8000/v1/models
```

và dùng đúng `id`.

---

# 9. Gọi vLLM bằng LangChain

Dùng `ChatOpenAI` với `base_url` trỏ tới vLLM.

```python
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    model="local-qwen",
    base_url="http://localhost:8000/v1",
    api_key="EMPTY",
    temperature=0.1,
    max_tokens=512,
)

response = llm.invoke([
    {"role": "system", "content": "Bạn là trợ lý kỹ thuật."},
    {"role": "user", "content": "vLLM là gì?"}
])

print(response.content)
```

Dùng async:

```python
response = await llm.ainvoke([
    {"role": "user", "content": "Giải thích KV cache trong vLLM."}
])
```

Streaming:

```python
async for chunk in llm.astream([
    {"role": "user", "content": "Viết từng ý về vLLM."}
]):
    print(chunk.content or "", end="", flush=True)
```

---

# 10. Các tham số serving quan trọng

## 10.1. `--host`

IP bind server.

```bash
--host 0.0.0.0
```

Dùng `0.0.0.0` nếu muốn máy khác truy cập.

## 10.2. `--port`

Port server.

```bash
--port 8000
```

Nếu server chạy port khác, client phải đổi `base_url`.

Ví dụ server chạy 8005:

```python
base_url="http://localhost:8005/v1"
```

## 10.3. `--served-model-name`

Tên model expose qua API.

```bash
--served-model-name local-qwen
```

Nếu không set, lấy model id từ `/v1/models`.

## 10.4. `--dtype`

Kiểu dữ liệu model.

```bash
--dtype auto
--dtype float16
--dtype bfloat16
```

`bfloat16` thường hợp với GPU mới hỗ trợ BF16.

## 10.5. `--max-model-len`

Giới hạn context length.

```bash
--max-model-len 8192
```

Context dài hơn sẽ tốn KV cache nhiều hơn.

## 10.6. `--gpu-memory-utilization`

Tỷ lệ GPU memory vLLM được phép dùng.

```bash
--gpu-memory-utilization 0.9
```

Nếu OOM, thử giảm xuống:

```bash
--gpu-memory-utilization 0.85
```

Nếu muốn nhiều KV cache hơn và còn dư VRAM, có thể tăng nhẹ.

## 10.7. `--tensor-parallel-size`

Số GPU dùng tensor parallel.

```bash
--tensor-parallel-size 2
```

Dùng khi model quá lớn cho một GPU hoặc muốn chia weights.

## 10.8. `--pipeline-parallel-size`

Chia layer model theo pipeline parallel.

```bash
--pipeline-parallel-size 2
```

Dùng khi model rất lớn hoặc cần phân phối layer.

## 10.9. `--max-num-seqs`

Số sequence/request đồng thời tối đa trong batch.

```bash
--max-num-seqs 64
```

Tăng có thể tăng throughput nhưng tốn KV cache hơn.

## 10.10. `--max-num-batched-tokens`

Số token tối đa trong một iteration batch.

```bash
--max-num-batched-tokens 8192
```

Ảnh hưởng throughput/latency.

---

# 11. GPU memory, KV cache và context length

## 11.1. GPU memory dùng cho gì?

Khi chạy LLM bằng vLLM, VRAM dùng cho:

```text
1. Model weights
2. KV cache
3. Runtime overhead
4. Temporary buffers
5. CUDA kernels / graph memory
```

Model weights chỉ load một lần.

KV cache tăng theo:

```text
number_of_concurrent_requests × context_length × model_size_properties
```

## 11.2. KV cache là gì?

KV cache lưu key/value attention của token trước đó để sinh token tiếp theo nhanh hơn.

Nếu không có KV cache, mỗi token mới phải tính lại toàn bộ context.

KV cache giúp inference nhanh hơn nhưng tốn VRAM.

## 11.3. Vì sao context dài tốn VRAM?

Ví dụ:

```text
1 request × 8k context
5 request × 8k context = KV cache cho khoảng 40k token
```

Nhiều request song song với context dài có thể làm hết KV cache.

## 11.4. Cách giảm OOM

Nếu OOM:

```text
- giảm max_model_len
- giảm max_num_seqs
- giảm max_num_batched_tokens
- giảm gpu_memory_utilization nếu bị tranh VRAM
- dùng quantized model
- dùng model nhỏ hơn
- tăng tensor_parallel_size nếu có nhiều GPU
```

Ví dụ:

```bash
vllm serve Qwen/Qwen2.5-7B-Instruct \
  --max-model-len 8192 \
  --max-num-seqs 16 \
  --gpu-memory-utilization 0.85
```

## 11.5. Cách tăng khả năng phục vụ nhiều request

Nếu còn dư VRAM:

```text
- tăng gpu_memory_utilization
- tăng max_num_seqs
- tăng max_num_batched_tokens
- dùng tensor parallel để giải phóng VRAM mỗi GPU cho KV cache
```

---

# 12. Batching, throughput và latency

## 12.1. Throughput vs latency

```text
Throughput = tổng số token/request xử lý mỗi giây
Latency = thời gian một request nhận kết quả
```

Tăng batching thường tăng throughput nhưng có thể tăng latency.

## 12.2. Continuous batching

vLLM có scheduler cho phép nhiều request được batch động trong quá trình serving.

Điều này tốt cho:

```text
- chatbot nhiều user
- agent nhiều request
- batch nhiều prompt
```

## 12.3. Khi nào cần tune batching?

Tune batching khi:

```text
- nhiều user concurrent
- nhiều agent cùng gọi model
- throughput thấp
- GPU utilization thấp
- request bị queue lâu
```

Các tham số liên quan:

```text
--max-num-seqs
--max-num-batched-tokens
--max-model-len
--gpu-memory-utilization
```

---

# 13. Parallelism và multi-GPU

vLLM hỗ trợ nhiều kiểu parallelism.

## 13.1. Single GPU

Nếu model fit trong một GPU:

```bash
vllm serve Qwen/Qwen2.5-7B-Instruct \
  --tensor-parallel-size 1
```

Đơn giản nhất.

## 13.2. Tensor Parallel

Dùng khi model weights quá lớn cho một GPU hoặc muốn chia model qua nhiều GPU.

```bash
vllm serve Qwen/Qwen2.5-32B-Instruct \
  --tensor-parallel-size 2
```

Nếu có 4 GPU:

```bash
--tensor-parallel-size 4
```

Ưu điểm:

```text
- chia weights trên nhiều GPU
- mỗi GPU có thể còn nhiều chỗ hơn cho KV cache
```

Nhược điểm:

```text
- có overhead giao tiếp giữa GPU
- cần GPU interconnect tốt hơn
```

## 13.3. Pipeline Parallel

Pipeline parallel chia model theo layer.

```bash
--pipeline-parallel-size 2
```

Phù hợp khi model rất lớn hoặc muốn phân phối layer.

Nhược điểm có thể tăng latency.

## 13.4. Khi nào dùng multi-GPU?

```text
- model không fit một GPU
- cần context/concurrency lớn hơn
- cần throughput lớn hơn
```

Nếu model fit tốt trên một GPU và workload nhỏ, single GPU đơn giản hơn.

---

# 14. Quantization

Quantization giúp giảm VRAM bằng cách dùng precision thấp hơn.

Các kiểu thường gặp:

```text
AWQ
GPTQ
FP8
bitsandbytes
```

Ví dụ:

```bash
vllm serve TheBloke/Mistral-7B-Instruct-v0.2-AWQ \
  --quantization awq
```

Lưu ý:

```text
- không phải model nào cũng hỗ trợ mọi kiểu quantization
- cần đúng format model
- quantization có thể ảnh hưởng chất lượng
- một số kiểu tối ưu hơn trên GPU nhất định
```

Khi chọn quantization:

```text
- thiếu VRAM → quantization hữu ích
- cần chất lượng tối đa → BF16/FP16 tốt hơn
- cần throughput cao → benchmark thực tế
```

---

# 15. Structured Outputs / Guided Decoding

vLLM hỗ trợ structured outputs/guided decoding trong OpenAI-compatible server.

Structured output giúp ép model sinh theo format:

```text
- JSON schema
- regex
- grammar
- choices
```

Dùng khi cần output máy đọc được:

```text
- routing JSON
- extraction JSON
- validation JSON
- tool arguments
```

Ví dụ ý tưởng request JSON schema:

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="EMPTY",
)

response = client.chat.completions.create(
    model="local-qwen",
    messages=[
        {"role": "user", "content": "Extract name and email from: John, john@example.com"}
    ],
    extra_body={
        "guided_json": {
            "type": "object",
            "properties": {
                "name": {"type": "string"},
                "email": {"type": "string"}
            },
            "required": ["name", "email"]
        }
    }
)

print(response.choices[0].message.content)
```

Lưu ý:

```text
- cú pháp extra_body có thể thay đổi theo version vLLM
- kiểm tra docs/version đang dùng
- structured output tốt cho agent/router/validator
```

---

# 16. LoRA serving

vLLM hỗ trợ phục vụ LoRA adapter trong một số cấu hình.

Ý tưởng:

```text
Base model load một lần
+ LoRA adapter dùng cho task/domain cụ thể
```

Ví dụ:

```bash
vllm serve meta-llama/Llama-2-7b-hf \
  --enable-lora \
  --lora-modules my_lora=/path/to/lora
```

Dùng LoRA khi:

```text
- muốn domain adaptation nhẹ
- không muốn load full fine-tuned model riêng
- có nhiều adapter cho nhiều domain
```

Lưu ý:

```text
- cần kiểm tra model/adapter tương thích
- LoRA cũng tốn thêm memory
- cần test latency/quality
```

---

# 17. Multimodal model

vLLM có hỗ trợ multimodal tùy model/version.

Ví dụ VLM có thể nhận:

```text
- text
- image
- video/audio tùy model support
```

Khi chạy multimodal:

```text
- memory thường cao hơn
- preprocessor/chat template quan trọng
- max context và media tokens cần kiểm soát
- throughput thấp hơn text-only
```

Server log có thể có thông tin:

```text
Multi-modal warmup completed
Detected chat template content format
```

Điều này nghĩa là model/server đã chuẩn bị phần multimodal.

---

# 18. Streaming

vLLM hỗ trợ streaming qua OpenAI-compatible API.

OpenAI client:

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="EMPTY",
)

stream = client.chat.completions.create(
    model="local-qwen",
    messages=[
        {"role": "user", "content": "Viết từng ý về vLLM."}
    ],
    stream=True,
)

for chunk in stream:
    delta = chunk.choices[0].delta.content
    if delta:
        print(delta, end="", flush=True)
```

LangChain:

```python
async for chunk in llm.astream([
    {"role": "user", "content": "Giải thích vLLM."}
]):
    print(chunk.content or "", end="", flush=True)
```

Streaming hữu ích cho:

```text
- chat UI
- agent debug
- long answer
- user experience
```

---

# 19. Tích hợp với LangChain/LangGraph

## 19.1. LangChain

```python
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    model="local-qwen",
    base_url="http://localhost:8000/v1",
    api_key="EMPTY",
    temperature=0.1,
    max_tokens=1024,
)
```

Dùng trong chain:

```python
chain = prompt | llm | parser
```

Dùng trong agent:

```python
agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt="You are a helpful assistant."
)
```

## 19.2. LangGraph

Nhiều node/agent có thể dùng chung một `llm` instance.

```text
Supervisor Node
RAG Node
Writer Node
Validator Node
        ↓
same vLLM server
```

Quan trọng:

```text
- model weights chỉ load một lần trong vLLM server
- mỗi node gửi request riêng
- request song song sẽ dùng KV cache riêng
- concurrency cao cần tune max_num_seqs / max_model_len
```

## 19.3. Một model cho nhiều agent

Dùng tốt cho prototype:

```text
1 vLLM server
1 local model
nhiều agent prompt khác nhau
```

Production có thể tách:

```text
- model lớn cho reasoning/writing
- model nhỏ cho routing/extraction
- embedding model riêng
- reranker riêng
- VLM/OCR riêng
```

---

# 20. Production checklist

## 20.1. Server

```text
- chạy vLLM bằng systemd/docker
- restart policy
- health check /health
- metrics /metrics
- log rotation
- firewall/network security
```

## 20.2. Model

```text
- đúng chat template
- đúng model id
- đúng dtype
- kiểm tra context length
- kiểm tra license model
```

## 20.3. Memory

```text
- gpu_memory_utilization phù hợp
- max_model_len phù hợp
- max_num_seqs phù hợp
- monitor OOM
```

## 20.4. Performance

```text
- benchmark throughput
- benchmark latency
- test concurrent users
- tune batching
- test streaming
```

## 20.5. App integration

```text
- timeout client
- retry client
- fallback nếu vLLM down
- queue nếu request quá nhiều
- request logging
```

## 20.6. Safety

```text
- không expose server public không auth
- dùng reverse proxy/auth nếu cần
- giới hạn max_tokens
- giới hạn request size
- kiểm soát tool side effects ở app layer
```

---

# 21. Troubleshooting

## 21.1. Connection error

Lỗi:

```text
APIConnectionError
Connection refused
```

Nguyên nhân:

```text
- vLLM server chưa chạy
- sai port
- sai host
- firewall
- notebook chạy máy khác server
```

Kiểm tra:

```bash
curl http://localhost:8000/v1/models
```

Nếu server ở máy khác:

```python
base_url="http://<SERVER_IP>:8000/v1"
```

## 21.2. Model does not exist

Lỗi:

```text
The model `local-qwen` does not exist.
```

Cách xử lý:

```bash
curl http://localhost:8000/v1/models
```

Lấy đúng `id` rồi sửa client:

```python
model="<id từ /v1/models>"
```

Hoặc lúc serve set:

```bash
--served-model-name local-qwen
```

## 21.3. CUDA OOM

Cách xử lý:

```text
- giảm max_model_len
- giảm max_num_seqs
- giảm max_num_batched_tokens
- giảm gpu_memory_utilization nếu tranh VRAM
- dùng quantized model
- dùng model nhỏ hơn
- tăng tensor_parallel_size
```

## 21.4. Output có thinking process

Nếu model trả “Thinking Process”, xử lý ở prompt:

```text
Do not include analysis.
Do not include thinking process.
Return only final answer.
```

Hoặc dùng model/config tắt thinking nếu model hỗ trợ.

## 21.5. JSON không đúng schema

Dùng:

```text
- structured outputs/guided decoding
- prompt strict JSON
- parser retry
- Pydantic validation
```

## 21.6. Token stream bị xen kẽ

Trong multi-agent song song, nếu nhiều request stream cùng lúc, log có thể bị trộn.

Cách xử lý:

```text
- stream theo node panel riêng ở frontend
- chỉ stream Writer Agent
- tạm chạy tuần tự khi debug
- log kèm request_id/node_name
```

---

# 22. Lệnh mẫu thực tế

## 22.1. Chạy model 7B single GPU

```bash
vllm serve Qwen/Qwen2.5-7B-Instruct \
  --host 0.0.0.0 \
  --port 8000 \
  --served-model-name local-qwen \
  --dtype auto \
  --gpu-memory-utilization 0.9 \
  --max-model-len 8192
```

## 22.2. Chạy model lớn hơn với tensor parallel 2 GPU

```bash
vllm serve Qwen/Qwen2.5-32B-Instruct \
  --host 0.0.0.0 \
  --port 8000 \
  --served-model-name local-qwen-32b \
  --tensor-parallel-size 2 \
  --dtype bfloat16 \
  --gpu-memory-utilization 0.9 \
  --max-model-len 8192
```

## 22.3. Giới hạn concurrency để tránh OOM

```bash
vllm serve Qwen/Qwen2.5-14B-Instruct \
  --host 0.0.0.0 \
  --port 8000 \
  --served-model-name local-qwen-14b \
  --max-model-len 8192 \
  --max-num-seqs 16 \
  --gpu-memory-utilization 0.85
```

## 22.4. Test API

```bash
curl http://localhost:8000/v1/models
```

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "local-qwen",
    "messages": [
      {"role": "user", "content": "Giải thích vLLM trong 3 ý."}
    ],
    "temperature": 0.1,
    "max_tokens": 256
  }'
```

## 22.5. LangChain client

```python
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    model="local-qwen",
    base_url="http://localhost:8000/v1",
    api_key="EMPTY",
    temperature=0.1,
    max_tokens=512,
)

response = await llm.ainvoke([
    {"role": "user", "content": "vLLM dùng để làm gì?"}
])

print(response.content)
```

---

# 23. Tóm tắt tư duy thiết kế

## 23.1. Công thức

```text
vLLM = model serving runtime + OpenAI-compatible API + efficient batching + KV cache management
```

## 23.2. Khi chạy local LLM, cần nghĩ về

```text
1. Model có fit VRAM không?
2. Context length cần bao nhiêu?
3. Concurrent requests bao nhiêu?
4. KV cache cần bao nhiêu?
5. Dùng single GPU hay multi-GPU?
6. Có cần quantization không?
7. Có cần streaming không?
8. Có cần structured outputs không?
9. Client gọi qua OpenAI API hay Python offline?
10. Production có health check/restart/metrics không?
```

## 23.3. Nguyên tắc thực tế

```text
- Prototype: chạy một vLLM server, một model, nhiều agent dùng chung.
- Không để mỗi agent load model riêng.
- Dùng /v1/models để kiểm tra model id.
- Tune max_model_len trước khi tune thứ khác.
- Context dài + concurrency cao = KV cache tăng mạnh.
- Nếu OOM, giảm max_model_len/max_num_seqs trước.
- Nếu model lớn không fit một GPU, dùng tensor_parallel_size.
- Nếu output cần JSON, dùng structured outputs/guided decoding nếu có.
- Với production, phải có health check, metrics, timeout, retry và fallback.
```

## 23.4. Câu chốt

```text
vLLM là cầu nối biến LLM local thành một server inference hiệu quả, có thể được gọi bởi LangChain, LangGraph, app backend hoặc bất kỳ client OpenAI-compatible nào.
```

---

# 24. Nguồn tham khảo chính

- vLLM Docs: https://docs.vllm.ai/
- Quickstart: https://docs.vllm.ai/en/stable/getting_started/quickstart/
- Installation: https://docs.vllm.ai/en/stable/getting_started/installation/
- OpenAI-Compatible Server: https://docs.vllm.ai/en/stable/serving/openai_compatible_server/
- Online Serving: https://docs.vllm.ai/en/stable/serving/online_serving/
- Engine Arguments: https://docs.vllm.ai/en/stable/configuration/engine_args/
- Optimization and Tuning: https://docs.vllm.ai/en/stable/configuration/optimization/
- Parallelism and Scaling: https://docs.vllm.ai/en/stable/serving/parallelism_scaling/
- Structured Outputs: https://docs.vllm.ai/en/stable/features/structured_outputs/
- vLLM GitHub: https://github.com/vllm-project/vllm

---

*Cập nhật tài liệu: 2026-06-03*
