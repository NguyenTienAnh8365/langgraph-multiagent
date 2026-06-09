"""Cấu hình hệ thống — đọc từ biến môi trường (.env), có default an toàn.

Triết lý: mặc định chạy OFFLINE bằng mock LLM để mô phỏng luồng mà không phụ
thuộc server. Khi cần suy luận thật, set SCM_LLM_MODE=vllm.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class LLMConfig:
    mode: str          # "mock" | "vllm"
    model: str
    base_url: str
    api_key: str
    temperature: float
    max_tokens: int


@dataclass(frozen=True)
class SimConfig:
    horizon_days: int      # số ngày mô phỏng
    seed: int              # random seed (cho phần ngẫu nhiên nếu có)
    auto_apply: bool       # control tower có tự áp quyết định lên world không
    agent_mode: str        # "deterministic" | "tool_calling"


def _get(name: str, default: str) -> str:
    return os.environ.get(name, default)


def load_llm_config() -> LLMConfig:
    return LLMConfig(
        mode=_get("SCM_LLM_MODE", "vllm").lower(),
        model=_get("SCM_LLM_MODEL", "Qwen/Qwen3.5-9B"),
        base_url=_get("SCM_LLM_BASE_URL", "http://100.119.186.48:8005/v1"),
        api_key=_get("SCM_LLM_API_KEY", "EMPTY"),
        temperature=float(_get("SCM_LLM_TEMPERATURE", "0.1")),
        max_tokens=int(_get("SCM_LLM_MAX_TOKENS", "1024")),
    )


def load_sim_config() -> SimConfig:
    return SimConfig(
        horizon_days=int(_get("SCM_HORIZON_DAYS", "20")),
        seed=int(_get("SCM_SEED", "42")),
        auto_apply=_get("SCM_AUTO_APPLY", "true").lower() in {"1", "true", "yes"},
        agent_mode=_get("SCM_AGENT_MODE", "deterministic").lower(),
    )
