"""LLM factory — Qwen qua endpoint OpenAI-compatible (vLLM).

Chốt cứng vào LLM thật: agent tự quyết hành động/giải thích/hỏi đáp, tự gọi tool.
Không còn mock.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any, List, Protocol

from .config import LLMConfig


@dataclass
class ToolCall:
    tool: str
    args: dict
    result: Any


@dataclass
class AgentResult:
    """Kết quả 1 lượt chạy agent có tool-calling."""
    final_text: str
    tool_calls: List[ToolCall] = field(default_factory=list)


def strip_think(text: str) -> str:
    """Bỏ block <think>...</think> mà reasoning model (Qwen) hay chèn."""
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


class LLMClient(Protocol):
    mode: str
    supports_tools: bool

    async def think(self, *, role: str, system: str, user: str, expect: str = "note") -> str:
        ...

    async def run_agent(self, *, role: str, system: str, user: str,
                        tools: list, params: dict) -> AgentResult:
        ...


# ----------------------------------------------------------------------------
# vLLM — Qwen qua endpoint OpenAI-compatible (langchain_openai)
# ----------------------------------------------------------------------------

class VLLMClient:
    """Gọi model thật qua endpoint OpenAI-compatible."""

    mode = "vllm"
    supports_tools = True

    def __init__(self, cfg: LLMConfig):
        from langchain_openai import ChatOpenAI

        self._llm = ChatOpenAI(
            model=cfg.model,
            base_url=cfg.base_url,
            api_key=cfg.api_key,
            temperature=cfg.temperature,
            max_tokens=cfg.max_tokens,
            streaming=True,
        )
        self.chat_model = self._llm  # cho create_react_agent dùng trực tiếp

    async def think(self, *, role: str, system: str, user: str, expect: str = "note") -> str:
        resp = await self._llm.ainvoke(
            [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ]
        )
        return strip_think(resp.content or "")

    async def run_agent(self, *, role, system, user, tools, params, max_iters: int = 4) -> AgentResult:
        """Vòng tool-calling thật: model tự quyết định gọi tool, ta thực thi rồi
        trả kết quả về cho model cho tới khi model không gọi tool nữa."""
        from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

        bound = self._llm.bind_tools(tools)
        by_name = {t.name: t for t in tools}
        messages: list = [SystemMessage(content=system), HumanMessage(content=user)]
        calls: List[ToolCall] = []

        for _ in range(max_iters):
            ai = await bound.ainvoke(messages)
            messages.append(ai)
            if not getattr(ai, "tool_calls", None):
                return AgentResult(final_text=(ai.content or "").strip(), tool_calls=calls)
            for tc in ai.tool_calls:
                tool = by_name.get(tc["name"])
                if tool is None:
                    result: Any = {"error": f"unknown tool {tc['name']}"}
                else:
                    result = await tool.ainvoke(tc["args"])
                calls.append(ToolCall(tc["name"], tc["args"], result))
                messages.append(ToolMessage(
                    content=json.dumps(result, ensure_ascii=False, default=str),
                    tool_call_id=tc["id"],
                ))
        final = await bound.ainvoke(messages)
        return AgentResult(final_text=(final.content or "").strip(), tool_calls=calls)


def build_llm(cfg: LLMConfig) -> LLMClient:
    return VLLMClient(cfg)
