"""Conversational Supply Chain agent — như một chatbot (GPT/Claude) có công cụ.

LLM TỰ quyết mỗi lượt: trò chuyện/giải thích, gọi tool lấy số liệu/phân tích,
mô phỏng what-if, hay đề xuất & (sau khi user duyệt) thực thi đặt PO.
Dùng create_react_agent + InMemorySaver (nhớ hội thoại qua các lượt). Stream
token + tool call live.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Dict

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.table import Table

from .agent_tools import build_agent_tools
from .llm import LLMClient, strip_think
from .world import World

console = Console(legacy_windows=False)

SYSTEM = """Bạn là trợ lý điều phối chuỗi cung ứng (Supply Chain Control Tower), hội thoại tự nhiên bằng tiếng Việt như một chatbot.

Mỗi lượt BẠN TỰ QUYẾT nên làm gì:
- Câu hỏi khái niệm/giải thích/trò chuyện chung: trả lời trực tiếp, KHÔNG cần tool.
- Câu hỏi về tồn kho/rủi ro/nguồn cung/so sánh vận tải/toàn portfolio: GỌI tool lấy số THẬT, tuyệt đối KHÔNG bịa số.
- "What-if" (vd NCC trễ X ngày, nhu cầu tăng Y%): gọi simulate_disruption rồi phân tích kết quả.
- Khi user muốn xử lý/ứng phó/lập kế hoạch: gọi propose_replenishment, trình bày phương án (NCC, số lượng, vận tải, ETA), nêu rõ nếu CẦN PHÊ DUYỆT (premium vượt trần / thủng safety), rồi HỎI user có duyệt không.
- CHỈ gọi place_purchase_order SAU KHI user đã đồng ý rõ ràng (vd 'duyệt', 'ok', 'đặt đi'). Không tự ý đặt.
- KHÔNG viết quá trình suy nghĩ/preamble kiểu "tôi sẽ gọi tool", "đã có đủ dữ liệu", "let me analyze". Chỉ trả lời kết quả cuối cho người dùng.

Phong cách: ngắn gọn, nghiệp vụ, có số liệu chính. Khi đã có đủ dữ liệu từ tool thì trả lời dứt khoát, không gọi tool lặp vô ích."""


class _ThinkBlockFilter:
    """Streaming filter for visible content.

    vLLM `--reasoning-parser qwen3` should put reasoning in `reasoning_content`.
    This also protects the terminal if the model still emits literal <think>.
    """

    _OPEN = "<think>"
    _CLOSE = "</think>"
    _KEEP = max(len(_OPEN), len(_CLOSE)) - 1

    def __init__(self) -> None:
        self._in_think = False
        self._at_start = True
        self._prefix = ""
        self._tail = ""

    @staticmethod
    def _fold(text: str) -> str:
        text = text.replace("đ", "d").replace("Đ", "D")
        return "".join(
            c for c in unicodedata.normalize("NFD", text)
            if unicodedata.category(c) != "Mn"
        ).lower()

    def _looks_like_reasoning(self, text: str) -> bool:
        folded = self._fold(text).lstrip()
        if folded.startswith((
            "nguoi dung", "user ", "the user ", "cau hoi nay", "yeu cau nay",
            "toi can", "toi se", "toi da", "toi co", "minh can", "minh se",
            "i need", "i should", "i will", "this is", "we need", "now i",
            "bay gio", "da co du", "can goi", "se goi", "khong can goi",
            "day la cau hoi", "day la yeu cau", "great", "let me",
            "i have all", "i'll", "toi se de xuat", "toi se trinh bay",
        )):
            return True
        head = folded[:350]
        if re.match(r"^\d+\.\s*['\"]?(does|for|the|sku|question|cau|nguoi dung)", head):
            return True
        return any(p in head for p in (
            "let me call", "let me analyze", "i need to use", "i will call",
            "toi se goi", "toi can goi", "can goi tool", "se goi tool",
        ))

    def _answer_start(self, text: str) -> int:
        folded = self._fold(text)
        candidates = [
            "\n# ", "\n##", "\n###", "\n|", "\n**",
            "\nket luan", "\nphan tich", "\nduoi day", "\nchao",
            "\n📌", "\n🚨", "\n⚠",
        ]
        hits = [folded.find(c) for c in candidates if folded.find(c) != -1]
        return min(hits) + 1 if hits else -1

    def feed(self, text: str) -> str:
        if not text:
            return ""
        if self._at_start:
            self._prefix += text
            low = self._prefix.lower()
            close_idx = low.find(self._CLOSE)
            if close_idx != -1:
                start = close_idx + len(self._CLOSE)
                remainder = self._prefix[start:]
                self._prefix = ""
                self._at_start = False
                return self.feed(remainder)

            open_idx = low.find(self._OPEN)
            if open_idx != -1:
                text = self._prefix[open_idx:]
                self._prefix = ""
                self._at_start = False
                return self.feed(text)

            if self._looks_like_reasoning(self._prefix):
                answer_start = self._answer_start(self._prefix)
                if answer_start != -1:
                    text = self._prefix[answer_start:]
                    self._prefix = ""
                    self._at_start = False
                    return self.feed(text)
                # Keep buffering reasoning until </think>. If the server never
                # closes it, drop the overlong prefix instead of leaking it.
                if len(self._prefix) < 4000:
                    return ""
                self._prefix = ""
                self._at_start = False
                return ""

            if len(self._prefix) < 32 and not self._prefix.endswith(("\n", ".", ":", "!", "?")):
                return ""

            text = self._prefix
            self._prefix = ""
            self._at_start = False

        s = self._tail + text
        self._tail = ""
        out: list[str] = []
        i = 0

        while i < len(s):
            if self._in_think:
                end = s.lower().find(self._CLOSE, i)
                if end == -1:
                    self._tail = s[max(i, len(s) - self._KEEP):]
                    return "".join(out)
                self._in_think = False
                i = end + len(self._CLOSE)
                continue

            low = s.lower()
            stray_close = low.find(self._CLOSE, i)
            start = low.find(self._OPEN, i)
            if stray_close != -1 and (start == -1 or stray_close < start):
                # Some Qwen/vLLM configs emit reasoning text without <think>
                # but still close with </think>. Drop everything before it.
                out.clear()
                i = stray_close + len(self._CLOSE)
                continue

            if start == -1:
                keep = max(i, len(s) - self._KEEP)
                out.append(s[i:keep])
                self._tail = s[keep:]
                return "".join(out)

            out.append(s[i:start])
            self._in_think = True
            i = start + len(self._OPEN)

        return "".join(out)

    def flush(self) -> str:
        if self._at_start:
            text, self._prefix = self._prefix, ""
            self._at_start = False
            if self._CLOSE in text.lower():
                text = re.sub(r"(?is)^.*?</think>", "", text)
            elif self._looks_like_reasoning(text):
                return ""
            return _clean_visible_answer(text)
        if self._in_think:
            self._tail = ""
            return ""
        tail, self._tail = self._tail, ""
        return tail


def _clean_visible_answer(text: str) -> str:
    """Clean final full-message fallback."""
    raw = text or ""
    if "</think>" in raw.lower():
        raw = re.sub(r"(?is)^.*?</think>", "", raw)
    raw = strip_think(raw)
    raw = re.sub(r"(?is)^\s*(?:ink>|/think>|</?th(?:ink)?>)\s*", "", raw)
    return raw.strip()


def _content_text(msg: Any) -> str:
    """Return visible content text; ignore provider-specific reasoning blocks."""
    content = getattr(msg, "content", "") or ""
    if isinstance(content, str):
        return content

    if not isinstance(content, list):
        return str(content)

    parts: list[str] = []
    for item in content:
        if isinstance(item, str):
            parts.append(item)
        elif isinstance(item, dict):
            typ = str(item.get("type", "")).lower()
            if "reasoning" in typ:
                continue
            if typ in {"text", "output_text"}:
                parts.append(str(item.get("text") or item.get("content") or ""))
    return "".join(parts)


def _has_reasoning_delta(msg: Any) -> bool:
    kwargs = getattr(msg, "additional_kwargs", {}) or {}
    meta = getattr(msg, "response_metadata", {}) or {}
    return bool(
        kwargs.get("reasoning_content")
        or kwargs.get("reasoning")
        or meta.get("reasoning_content")
        or meta.get("reasoning")
    )


def _has_tool_delta(msg: Any) -> bool:
    return bool(
        getattr(msg, "tool_calls", None)
        or getattr(msg, "tool_call_chunks", None)
        or getattr(msg, "invalid_tool_calls", None)
    )


def _portfolio_table(world: World) -> Table:
    t = Table(title=f"Portfolio (ngày {world.state.day})", header_style="bold")
    t.add_column("SKU"); t.add_column("Tồn", justify="right"); t.add_column("Safety", justify="right")
    t.add_column("Cover", justify="right")
    for sku, inv in world.state.inventory.items():
        daily = max(inv.daily_demand_eff(), 1.0)
        flag = "[red]🔴[/red]" if inv.on_hand_units < inv.safety_stock_units else "[green]🟢[/green]"
        t.add_row(f"{flag} {sku}", str(inv.on_hand_units), str(inv.safety_stock_units),
                  f"{inv.on_hand_units / daily:.1f}d")
    return t


async def _stream_turn(agent, text: str, config: Dict[str, Any]) -> None:
    """Stream tool calls/results and the final assistant answer token by token.

    Reasoning is ignored when vLLM exposes it as `reasoning_content`; literal
    <think>...</think> blocks are also filtered as a fallback.
    """
    answer_started = False
    fallback_answer = ""
    visible_filter = _ThinkBlockFilter()

    async for mode, data in agent.astream(
        {"messages": [("user", text)]},
        config=config,
        stream_mode=["messages", "updates"],
    ):
        if mode == "messages":
            msg, meta = data
            if meta.get("langgraph_node") != "agent":
                continue
            if _has_tool_delta(msg):
                visible_filter = _ThinkBlockFilter()
                continue
            token = _content_text(msg)
            if not token or _has_reasoning_delta(msg):
                continue
            visible = visible_filter.feed(token)
            if not visible:
                continue
            if not answer_started:
                visible = visible.lstrip()
                if not visible:
                    continue
                console.print("\n[bold green]Agent>[/bold green] ", end="")
                answer_started = True
            console.print(visible, end="", markup=False)
            continue

        if mode != "updates":
            continue

        for node, upd in data.items():
            msgs = upd.get("messages", []) if isinstance(upd, dict) else []
            if node == "agent":
                for m in msgs:
                    tcs = getattr(m, "tool_calls", None) or []
                    if tcs:
                        visible_filter = _ThinkBlockFilter()
                        if answer_started:
                            console.print()
                            answer_started = False
                        for tc in tcs:
                            console.print(f"[cyan]🔧 {tc['name']}[/cyan]([dim]{tc.get('args', {})}[/dim])")
                    else:
                        answer = _clean_visible_answer(_content_text(m))
                        if answer:
                            fallback_answer = answer
            elif node == "tools":
                if answer_started:
                    console.print()
                    answer_started = False
                for m in msgs:
                    content = (_content_text(m) or "")[:240]
                    console.print(f"   [magenta]↳[/magenta] [dim]{content}[/dim]")

    tail = visible_filter.flush()
    if tail:
        if not answer_started:
            console.print("\n[bold green]Agent>[/bold green] ", end="")
            answer_started = True
        console.print(tail, end="", markup=False)
    if answer_started:
        console.print()
    elif fallback_answer:
        console.print(Panel(Markdown(fallback_answer), title="[bold green]Agent[/bold green]",
                            border_style="green"))


async def run_chat(world: World, llm: LLMClient) -> None:
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.prebuilt import create_react_agent

    if getattr(llm, "chat_model", None) is None:
        console.print("[red]Chat agent cần LLM thật (vLLM). Đặt SCM_LLM_MODE=vllm.[/red]")
        return

    tools = build_agent_tools(world)
    agent = create_react_agent(llm.chat_model, tools, prompt=SYSTEM,
                               checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "chat-1"}, "recursion_limit": 40}

    console.rule(f"[bold]SUPPLY CHAIN AGENT — CHAT[/bold]  ·  {len(tools)} tools  ·  gõ 'exit' để thoát")
    console.print(_portfolio_table(world))
    console.print("[dim]Hỏi tự nhiên, vd: 'SKU-X100 có rủi ro không nếu NCC-A trễ 14 ngày?' · "
                  "'so sánh các phương án vận tải' · 'SKU nào rủi ro nhất?'[/dim]")

    while True:
        try:
            text = input("\n🟢 Bạn> ").strip()
        except (EOFError, KeyboardInterrupt):
            console.print("\n[dim]Kết thúc.[/dim]")
            return
        if not text:
            continue
        if text.lower() in ("exit", "quit", "thoát", "thoat", "q"):
            console.print("[dim]Kết thúc.[/dim]")
            return
        try:
            await _stream_turn(agent, text, config)
        except Exception as e:  # giữ REPL sống nếu 1 lượt lỗi
            console.print(f"[red]Lỗi lượt này: {type(e).__name__}: {e}[/red]")
