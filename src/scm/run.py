"""Entry: dựng world + graph + control tower và chạy mô phỏng."""

from __future__ import annotations

import asyncio

from .agents.react import build_react_agents
from .config import load_llm_config, load_sim_config
from .connectors import Connectors
from .control_tower import run_control_tower
from .graph import build_graph
from .llm import build_llm
from .tools import build_tools
from .world.seed import build_seed_world


async def build_runtime():
    """Dựng llm + sim + world + graph dùng chung cho mọi entry."""
    llm = build_llm(load_llm_config())
    sim = load_sim_config()
    world = build_seed_world()

    all_tools = None
    react_agents = None

    if sim.agent_mode in ("tool_calling", "react"):
        all_tools = build_tools(Connectors.for_world(world))

    if sim.agent_mode == "react":
        if getattr(llm, "chat_model", None) is None:
            print("[scm] agent_mode=react cần LLM thật (SCM_LLM_MODE=vllm) — "
                  "đang fallback deterministic ở các specialist.")
        else:
            react_agents = build_react_agents(llm.chat_model, all_tools)

    graph = build_graph(llm, sim.agent_mode, all_tools, react_agents)
    return llm, sim, world, graph


async def main() -> None:
    """Control tower tự động (vòng lặp theo ngày)."""
    llm, sim, world, graph = await build_runtime()
    await run_control_tower(world, graph, sim, llm)


async def main_interactive() -> None:
    """Chat agent hội thoại: LLM tự quyết chat/giải thích/phân tích/thực thi."""
    from .chat import run_chat

    llm = build_llm(load_llm_config())
    world = build_seed_world()
    await run_chat(world, llm)


if __name__ == "__main__":
    asyncio.run(main())
