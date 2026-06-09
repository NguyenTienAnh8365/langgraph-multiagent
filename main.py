"""Chạy mô phỏng Control Tower:  python main.py
(mặc định mock LLM, offline). Đặt SCM_LLM_MODE=vllm để dùng model thật.
"""

import asyncio
import pathlib
import sys
import warnings

# Dọn warning gây nhiễu khi stream (structured output + prebuilt deprecation)
warnings.filterwarnings("ignore", message=".*PydanticSerializationUnexpectedValue.*")
warnings.filterwarnings("ignore", message=".*Pydantic serializer warnings.*")
warnings.filterwarnings("ignore", message=".*create_react_agent has been moved.*")

# Windows console mặc định cp1252 -> ép UTF-8 để in được emoji/box-drawing.
try:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
except Exception:
    pass

sys.path.insert(0, str(pathlib.Path(__file__).parent / "src"))

from src.scm.run import main, main_interactive  # noqa: E402

if __name__ == "__main__":
    if any(a in ("--interactive", "-i", "chat") for a in sys.argv[1:]):
        asyncio.run(main_interactive())
    else:
        asyncio.run(main())
