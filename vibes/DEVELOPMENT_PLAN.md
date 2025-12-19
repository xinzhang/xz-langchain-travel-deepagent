# Development Plan - LangChain Travel Agent

Step-by-step implementation guide for recreating the LangChain Travel Agent from scratch.

## Prerequisites Checklist

- [ ] Python 3.9+ installed
- [ ] pip package manager (21.0+)
- [ ] Virtual environment tool (venv or conda)
- [ ] Git installed (optional, recommended)
- [ ] Alibaba DashScope account with API key
- [ ] Amap API key (for MCP server setup)
- [ ] Access to ModelScope MCP Hub
- [ ] Modern web browser (Chrome/Firefox)

## Project Setup (Estimated: 15 minutes)

### Step 1.1: Create Project Directory
```bash
# Create new directory
mkdir langchain-travel-agent
cd langchain-travel-agent

# Initialize git (optional)
git init
```

### Step 1.2: Create Virtual Environment
```bash
# Using venv (recommended)
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Or using conda
conda create -n travel-agent python=3.9
conda activate travel-agent
```

### Step 1.3: Create Project Structure
```bash
# Create files
touch config.py
touch tools.py
touch middleware.py
touch agent.py
touch ui.py
touch main.py
touch requirements.txt
touch .env
touch .env.example
touch .gitignore
touch readme.md

# Expected structure:
# langchain-travel-agent/
# ├── config.py
# ├── tools.py
# ├── middleware.py
# ├── agent.py
# ├── ui.py
# ├── main.py
# ├── requirements.txt
# ├── .env
# ├── .env.example
# ├── .gitignore
# └── readme.md
```

### Step 1.4: Create .gitignore
```bash
cat > .gitignore << 'EOF'
# Environment
.env
venv/
__pycache__/
*.pyc
*.pyo
*.pyd
.Python

# IDEs
.vscode/
.idea/
*.swp
*.swo

# OS
.DS_Store
Thumbs.db

# Logs
*.log
EOF
```

**Verification**: Run `ls -la` and confirm all files exist.

---

## Phase 1: Configuration Layer (Estimated: 20 minutes)

### Step 2.1: Create requirements.txt
**File**: `requirements.txt`
```txt
langchain>=1.0.0
langchain-community>=0.3.0
langchain-mcp-adapters>=0.0.8
dashscope>=1.14.0
gradio>=4.1.0
python-dotenv>=1.0.0
anyio>=4.0.0
```

**Action**:
```bash
# Install dependencies
pip install -r requirements.txt

# Verify installation
python -c "import langchain; print(langchain.__version__)"
# Expected output: 1.0.x or higher
```

### Step 2.2: Configure Environment Variables
**File**: `.env.example` (template for users)
```bash
# Qwen LLM Configuration
DASHSCOPE_API_KEY=sk-XXXXXXXXX
DASHSCOPE_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1

# Amap Configuration
AMAP_MCP_URL=https://mcp.api-inference.modelscope.net/XXXXXXXXXXXX/sse
```

**File**: `.env` (your actual keys - never commit)
```bash
# Get your DashScope API key from: https://dashscope.console.aliyun.com/
DASHSCOPE_API_KEY=sk-your-actual-key-here
DASHSCOPE_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1

# Get Amap MCP URL from ModelScope MCP Hub
AMAP_MCP_URL=https://mcp.api-inference.modelscope.net/your-token/sse
```

**Setup Guide for API Keys**:

**DashScope API Key**:
1. Visit https://dashscope.console.aliyun.com/
2. Sign in with Alibaba Cloud account (create if needed)
3. Navigate to API Keys section
4. Click "Create API Key"
5. Copy the key (starts with `sk-`)
6. Paste into `.env` file

**Amap MCP URL**:
1. Visit ModelScope MCP Hub: https://modelscope.cn/studios/iic/MCP_Server_Hub
2. Find "amap-maps" or "高德地图" MCP server
3. Click configure, enter your Amap API key (get from https://lbs.amap.com/)
4. System generates SSE URL with embedded token
5. Copy full URL (includes `/sse` endpoint)
6. Paste into `.env` file

### Step 2.3: Implement config.py
**File**: `config.py`

**Implementation**:
```python
"""Configuration management and constants"""
import os
from dotenv import load_dotenv

load_dotenv()


class Config:
    """Project-level configuration constants"""

    # Tool budget (max rounds of tool calls)
    # With parallel calling enabled, 1 round can complete most queries
    MAX_TOOL_ROUNDS: int = 1

    # Model output settings
    MAX_OUTPUT_TOKENS: int = 1200
    ENABLE_THINKING: bool = True
    INCREMENTAL_OUTPUT: bool = True

    # Async tool timeout (seconds)
    ASYNC_TOOL_TIMEOUT: int = 10

    # City indicators for cross-city detection
    # Maps target city to "foreign" indicators (other cities, adcodes)
    CITY_INDICATORS = {
        "成都": ["杭州", "西湖", "330100", "330102", "北京", "110000", "上海", "310000"],
        "杭州": ["成都", "510100", "北京", "110000", "上海", "310000"],
        "北京": ["杭州", "330100", "成都", "510100", "上海", "310000"],
    }


# Environment variables (exposed for module use)
DASHSCOPE_API_KEY: str | None = os.getenv("DASHSCOPE_API_KEY")
AMAP_MCP_URL: str | None = os.getenv("AMAP_MCP_URL")
```

**Testing**:
```bash
# Test config loading
python -c "from config import DASHSCOPE_API_KEY, Config; \
    print('API Key loaded:', bool(DASHSCOPE_API_KEY)); \
    print('Max rounds:', Config.MAX_TOOL_ROUNDS)"

# Expected output:
# API Key loaded: True
# Max rounds: 1
```

**Checkpoint**: Config module loads without errors, API keys present.

---

## Phase 2: MCP Integration Layer (Estimated: 45 minutes)

### Step 3.1: Implement Event Loop Management
**File**: `tools.py` (Part 1/3)

**Implementation**:
```python
"""MCP tool loading and LangChain tool wrapping"""

import asyncio
import logging
import threading
from concurrent.futures import Future
from typing import List, Iterable, Tuple

import anyio
from langchain_core.tools import Tool, StructuredTool
from langchain_mcp_adapters.client import MultiServerMCPClient

from config import AMAP_MCP_URL, Config

logger = logging.getLogger(__name__)

# Global caches
_GLOBAL_TOOLS: List = []
_TOOL_NAME_SET: Tuple[str, ...] | None = None

# Async event loop management
_ASYNC_LOOP: asyncio.AbstractEventLoop | None = None
_ASYNC_LOOP_THREAD: threading.Thread | None = None
_ASYNC_LOOP_LOCK = threading.Lock()


# ======== Async-to-Sync Adaptation ========

def _ensure_async_loop() -> asyncio.AbstractEventLoop | None:
    """Ensure persistent event loop exists (thread-safe)"""
    global _ASYNC_LOOP, _ASYNC_LOOP_THREAD

    # Fast path: loop already running
    if _ASYNC_LOOP and _ASYNC_LOOP.is_running():
        return _ASYNC_LOOP

    # Slow path: create loop with lock
    with _ASYNC_LOOP_LOCK:
        # Double-check
        if _ASYNC_LOOP and _ASYNC_LOOP.is_running():
            return _ASYNC_LOOP

        try:
            loop = asyncio.new_event_loop()
        except Exception as e:
            logger.warning("[AsyncLoop] Failed to create loop, will fallback to anyio: %s", e)
            return None

        def _runner(lp: asyncio.AbstractEventLoop):
            asyncio.set_event_loop(lp)
            lp.run_forever()

        thread = threading.Thread(
            target=_runner,
            args=(loop,),
            daemon=True,
            name="AsyncToolLoop",
        )
        thread.start()
        _ASYNC_LOOP = loop
        _ASYNC_LOOP_THREAD = thread
        logger.info("[AsyncLoop] Persistent event loop thread started")
        return _ASYNC_LOOP


def _run_coroutine_sync(coro_func, *args, **kwargs):
    """Execute async coroutine synchronously; fallback to anyio if needed"""
    loop = _ensure_async_loop()

    # Strategy 1: Use persistent loop
    if loop:
        try:
            fut: Future = asyncio.run_coroutine_threadsafe(
                coro_func(*args, **kwargs), loop
            )
            return fut.result(timeout=Config.ASYNC_TOOL_TIMEOUT)
        except Exception as e:
            logger.warning("[AsyncLoop] Execution failed/timeout, fallback to anyio: %s", e)

    # Strategy 2: One-off execution
    async def _runner():
        return await coro_func(*args, **kwargs)

    return anyio.run(_runner)
```

**Testing**:
```bash
# Test event loop creation
python << 'EOF'
from tools import _ensure_async_loop
import asyncio

loop = _ensure_async_loop()
assert loop is not None, "Loop creation failed"
assert loop.is_running(), "Loop not running"

async def test_coro():
    return "success"

from tools import _run_coroutine_sync
result = _run_coroutine_sync(test_coro)
print(f"Sync execution result: {result}")
assert result == "success"
print("✓ Event loop working")
EOF
```

### Step 3.2: Implement Tool Wrapping
**File**: `tools.py` (Part 2/3)

**Add to existing tools.py**:
```python
def wrap_async_tool_to_sync(t):
    """Convert MCP async tool to sync LangChain Tool/StructuredTool

    - If tool defines args_schema -> StructuredTool (kwargs form)
    - Otherwise -> Tool (single parameter)
    """
    # Already sync? Return as-is
    if getattr(t, "func", None):
        return t

    name = getattr(t, "name", "tool")
    desc = getattr(t, "description", "") or ""
    args_schema = getattr(t, "args_schema", None)
    coroutine = getattr(t, "coroutine", None)

    # Case 1: No coroutine, try ainvoke
    if not coroutine:
        if hasattr(t, "ainvoke"):
            if args_schema is not None:
                def _sync(**kwargs):
                    return _run_coroutine_sync(t.ainvoke, kwargs)

                return StructuredTool.from_function(
                    func=_sync,
                    name=name,
                    description=desc,
                    args_schema=args_schema,
                )
            else:
                def _sync(tool_input):
                    return _run_coroutine_sync(t.ainvoke, tool_input)

                return Tool.from_function(
                    func=_sync,
                    name=name,
                    description=desc,
                )
        # No async interface, return as-is
        return t

    # Case 2: Has coroutine
    if args_schema is not None:
        def _sync(**kwargs):
            return _run_coroutine_sync(coroutine, **kwargs)

        return StructuredTool.from_function(
            func=_sync,
            name=name,
            description=desc,
            args_schema=args_schema,
        )
    else:
        def _sync(tool_input):
            return _run_coroutine_sync(coroutine, tool_input)

        return Tool.from_function(
            func=_sync,
            name=name,
            description=desc,
        )
```

### Step 3.3: Implement MCP Client and Tool Loading
**File**: `tools.py` (Part 3/3)

**Add to existing tools.py**:
```python
# ======== MCP Client Initialization ========

def init_mcp_client() -> MultiServerMCPClient:
    """Initialize MCP MultiServer client"""
    if not AMAP_MCP_URL:
        raise RuntimeError("AMAP_MCP_URL not configured, check .env")

    client = MultiServerMCPClient(
        {
            "amap-maps": {
                "transport": "sse",
                "url": AMAP_MCP_URL,
            }
        }
    )
    return client


def load_tools() -> List:
    """Load MCP tools and wrap to sync"""
    global _GLOBAL_TOOLS, _TOOL_NAME_SET

    client = init_mcp_client()
    raw_tools = asyncio.run(client.get_tools())

    tools = [wrap_async_tool_to_sync(t) for t in raw_tools]
    _GLOBAL_TOOLS = tools
    _TOOL_NAME_SET = None  # Rebuild on next access

    logger.info("[Init] Loaded %d MCP tools", len(_GLOBAL_TOOLS))

    # Warmup: Reduce first-call latency
    try:
        for tool in tools:
            if "weather" in tool.name.lower():
                try:
                    tool.run({"city": "北京"})
                    logger.info("[Warmup] Tool '%s' warmed up", tool.name)
                    break
                except Exception as e:
                    logger.debug("[Warmup] Tool '%s' warmup failed (ignored): %s", tool.name, e)
    except Exception as e:
        logger.debug("[Warmup] Warmup exception (ignored): %s", e)

    # Debug output
    print("=" * 60)
    print("Loaded tools:")
    for i, tool in enumerate(tools, 1):
        print(f"  {i}. {tool.name}")
    print("=" * 60)

    return tools


# ======== Query APIs ========

def get_global_tools() -> List:
    """Get global tool list"""
    return _GLOBAL_TOOLS or []


def get_tool_names_sorted() -> Iterable[str]:
    """Get tool names sorted by length (longest first)"""
    global _TOOL_NAME_SET
    if _TOOL_NAME_SET is None and _GLOBAL_TOOLS:
        _TOOL_NAME_SET = tuple(
            sorted(
                [t.name for t in _GLOBAL_TOOLS if hasattr(t, "name")],
                key=len,
                reverse=True,
            )
        )
    return _TOOL_NAME_SET or ()
```

**Testing**:
```bash
# Test tool loading (requires valid AMAP_MCP_URL)
python << 'EOF'
from tools import load_tools, get_global_tools

print("Loading MCP tools...")
tools = load_tools()
print(f"✓ Loaded {len(tools)} tools")

# Verify tool list
tool_names = [t.name for t in get_global_tools()]
expected_tools = ["searchPOI", "getRoute", "getWeather"]

for expected in expected_tools:
    assert expected in tool_names, f"Missing tool: {expected}"

print("✓ All expected tools present")
EOF
```

**Checkpoint**: MCP tools load successfully, warmup call completes.

---

## Phase 3: Middleware Layer (Estimated: 90 minutes)

### Step 4.1: Implement Utility Functions
**File**: `middleware.py` (Part 1/5)

**Implementation**:
```python
"""LangChain Agent middleware collection"""

import logging
import re
from typing import Callable

from langchain.agents.middleware import (
    AgentState,
    ModelRequest,
    ModelResponse,
    before_model,
    after_model,
    wrap_model_call,
    wrap_tool_call,
)
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    AIMessage,
    ToolMessage,
    BaseMessage,
)

from config import Config
from tools import get_tool_names_sorted, get_global_tools

logger = logging.getLogger(__name__)


# === Utility Functions ===

def msg_is_human(m) -> bool:
    """Check if message is from human (compatible with BaseMessage and dict)"""
    try:
        if isinstance(m, BaseMessage):
            t = getattr(m, "type", None) or getattr(m, "role", None)
            return t == "human"
        if isinstance(m, dict):
            r = (m.get("role") or "").lower()
            return r in ("user", "human")
    except Exception:
        pass
    return False


def msg_text(m) -> str:
    """Extract text from message (handles string and list content)"""
    if isinstance(m, BaseMessage):
        c = getattr(m, "content", "")
        if isinstance(c, str):
            return c
        if isinstance(c, list):
            parts = []
            for p in c:
                if isinstance(p, dict):
                    if p.get("type") == "text" and "text" in p:
                        parts.append(str(p["text"]))
                    elif "text" in p:
                        parts.append(str(p["text"]))
                elif isinstance(p, str):
                    parts.append(p)
            return "\n".join(parts)
        return str(c or "")

    if isinstance(m, dict):
        c = m.get("content", "")
        if isinstance(c, str):
            return c
        if isinstance(c, list):
            parts = []
            for p in c:
                if isinstance(p, dict) and "text" in p:
                    parts.append(str(p["text"]))
                elif isinstance(p, str):
                    parts.append(p)
            return "\n".join(parts)
        return str(c or "")

    return ""


# City extraction regex (30+ major Chinese cities)
CITY_REGEX = (
    r"(?:北京|上海|杭州|苏州|成都|重庆|广州|深圳|西安|南京|武汉|长沙|青岛|厦门|天津|"
    r"昆明|大连|合肥|沈阳|哈尔滨|长春|石家庄|太原|郑州|济南|南昌|福州|南宁|海口|贵阳|银川|"
    r"乌鲁木齐|拉萨|西宁)"
)


def extract_cities(text: str) -> list[str]:
    """Extract city names from text, deduplicated"""
    hits = re.findall(CITY_REGEX, text or "", flags=re.U)
    # Deduplicate while preserving order
    return list(dict.fromkeys(hits))


def _ensure_system_first_in_messages(messages: list) -> list:
    """Ensure only first SystemMessage is kept and placed first"""
    sys_first = None
    normalized = []

    for m in messages:
        if isinstance(m, SystemMessage):
            if sys_first is None:
                sys_first = m
            continue
        if isinstance(m, dict) and (m.get("role") or "").lower() == "system":
            if sys_first is None:
                sys_first = SystemMessage(content=m.get("content", "") or "")
            continue
        normalized.append(m)

    if sys_first is None:
        return messages

    return [sys_first] + normalized
```

**Testing utility functions**:
```bash
python << 'EOF'
from middleware import extract_cities, msg_text, msg_is_human
from langchain_core.messages import HumanMessage, SystemMessage

# Test city extraction
assert extract_cities("去北京和上海玩") == ["北京", "上海"]
assert extract_cities("杭州一日游") == ["杭州"]
print("✓ City extraction working")

# Test message utilities
msg = HumanMessage(content="测试消息")
assert msg_is_human(msg)
assert msg_text(msg) == "测试消息"
print("✓ Message utilities working")
EOF
```

### Step 4.2: Implement before_model Middlewares
**File**: `middleware.py` (Part 2/5)

**Add to middleware.py**:
```python
# === before_model Middlewares ===

@before_model
def pin_cities_and_adcodes(state: AgentState, runtime) -> dict | None:
    """Extract cities from user input and inject system constraints"""
    query = ""
    cities: list[str] = []

    # Method 1: Last HumanMessage
    all_msgs = state.get("messages", []) if isinstance(state, dict) else []
    human_msgs = [m for m in all_msgs if msg_is_human(m) or isinstance(m, HumanMessage)]
    if human_msgs:
        query = msg_text(human_msgs[-1]) or ""

    # Method 2: state["input"]
    if not query and isinstance(state, dict) and "input" in state:
        query = str(state["input"] or "")

    # Method 3: runtime.state backup
    if not query:
        try:
            query = (runtime.state.get("__original_input__", "") or "").strip()
        except Exception:
            pass

    # Extract cities
    cities = extract_cities(query) if query else []

    # Store in runtime state
    try:
        if query:
            runtime.state["__original_input__"] = query
        runtime.state["target_cities"] = set(cities)
        runtime.state["target_cities_source_text"] = query
    except Exception:
        pass

    # Build constraint prompt
    if cities:
        city_tips = (
            f"\n【强制约束】本轮用户指定城市：{', '.join(cities)}。"
            f"仅在这些城市范围内规划；所有 MCP 工具调用必须携带匹配的 city/cityd。"
            f"禁止使用其他城市的 adcode 或坐标；若出现其他城市名，将被视为错误并强制重写。"
        )
    else:
        city_tips = "\n【强制约束】请从用户问题中判断目标城市；禁止跨城或引入未出现的城市。"

    # Create system message
    sys_msg = SystemMessage(
        content=(
            "你是旅行规划助手。需要本地信息时优先使用 MCP(amap-maps) 的工具："
            "searchPOI / getRoute / getWeather。风格：\"轻松不赶\"；"
            "输出包含可验证的检索要点（如POI名、路线段、adcode等）。"
            "\n【并行调用策略】强烈建议在同一轮中并行调用多个工具以提升效率："
            "\n- 示例：同时调用 searchPOI（获取景点）+ getRoute（规划路线）+ getWeather（查询天气）"
            "\n【停止条件-必须遵守】满足以下任一条件时，必须立即停止调用工具，直接给出最终答案："
            f"\n1. 已获取关键信息：目标城市、2-3个POI、基本路线信息"
            f"\n2. 工具调用达到{Config.MAX_TOOL_ROUNDS}回合上限（严格限制，因启用并行调用）"
            "\n3. 收到\"强制停止\"提示"
            + city_tips
        )
    )

    # Replace messages: SystemMessage first, then others
    new_messages = [sys_msg] + [
        m for m in state["messages"]
        if not isinstance(m, SystemMessage)
        and not (isinstance(m, dict) and (m.get("role") or "").lower() == "system")
    ]

    return {"messages": new_messages}


@before_model
def ensure_single_system_first(state: AgentState, runtime) -> dict | None:
    """Ensure only one SystemMessage at first position"""
    try:
        msgs = list(state.get("messages", []))
        if not msgs:
            return None

        normalized = _ensure_system_first_in_messages(msgs)
        return {"messages": normalized}
    except Exception:
        return None


@before_model
def inject_budget_status(state: AgentState, runtime) -> dict | None:
    """Check tool budget and inject warning if exceeded"""
    try:
        tool_rounds = runtime.state.get("tool_rounds", 0)
        runtime.state["_tools_in_round"] = set()

        logger.info(
            "[Budget] Before model: %d/%d rounds completed",
            tool_rounds,
            Config.MAX_TOOL_ROUNDS,
        )

        if tool_rounds >= Config.MAX_TOOL_ROUNDS:
            budget_tip = (
                f"\n【强制停止】工具预算已耗尽（{tool_rounds}/{Config.MAX_TOOL_ROUNDS}）。"
                "禁止再调用任何工具！立即基于已知信息给出最终答案。"
            )

            msgs = list(state["messages"])
            system_msgs = [m for m in msgs if isinstance(m, SystemMessage)]
            other_msgs = [
                m for m in msgs
                if not isinstance(m, SystemMessage)
                and not (isinstance(m, dict) and (m.get("role") or "").lower() == "system")
            ]

            if system_msgs:
                new_system = SystemMessage(content=system_msgs[0].content + budget_tip)
                return {"messages": [new_system] + other_msgs}
    except Exception:
        pass

    return None
```

### Step 4.3: Implement wrap_tool_call Middlewares
**File**: `middleware.py` (Part 3/5)

**Add to middleware.py**:
```python
# === wrap_tool_call Middlewares ===

@wrap_tool_call
def track_tool_budget(req, handler):
    """Track tool call rounds and block if budget exceeded"""
    try:
        if hasattr(req, "runtime") and hasattr(req.runtime, "state"):
            current_round = req.runtime.state.get("tool_rounds", 0)
            tools_in_round = req.runtime.state.get("_tools_in_round", set())
            last_batch_prefix = req.runtime.state.get("_last_batch_prefix", None)

            # Extract call ID
            tc = getattr(req, "tool_call", None)
            call_id = getattr(tc, "id", None) if tc else None

            # Detect batch prefix
            batch_prefix = None
            if call_id:
                if "_split_" in str(call_id):
                    batch_prefix = str(call_id).rsplit("_split_", 1)[0]
                else:
                    batch_prefix = str(call_id)

            # New batch = new round
            if batch_prefix and batch_prefix != last_batch_prefix:
                if tools_in_round:
                    logger.info("[Budget] Previous batch complete: %d tools", len(tools_in_round))

                current_round += 1
                req.runtime.state["tool_rounds"] = current_round
                req.runtime.state["_tools_in_round"] = {call_id}
                req.runtime.state["_last_batch_prefix"] = batch_prefix

                logger.info(
                    "[Budget] 🔄 Round %d/%d started",
                    current_round,
                    Config.MAX_TOOL_ROUNDS,
                )
            elif call_id and call_id not in tools_in_round:
                tools_in_round.add(call_id)
                req.runtime.state["_tools_in_round"] = tools_in_round

            # Block if over budget
            if current_round > Config.MAX_TOOL_ROUNDS:
                logger.warning(
                    "[Budget] ⛔ Budget exceeded (%d/%d), blocking tool",
                    current_round - 1,
                    Config.MAX_TOOL_ROUNDS,
                )
                return ToolMessage(
                    tool_call_id=call_id or "call_budget_exceeded",
                    content=(
                        '{"error":"预算已耗尽",'
                        f'"message":"工具调用已达到{Config.MAX_TOOL_ROUNDS}轮上限，请直接给出最终答案。"}}'
                    ),
                    name="budget_guard",
                )
    except Exception as e:
        logger.warning("[Budget] Tracking error (continuing): %s", e)

    return handler(req)


@wrap_tool_call
def enforce_city_on_tools(req, handler):
    """Override tool city/adcode parameters to match target cities"""
    try:
        # Check if this is a map/location tool
        tool_name = ""
        if hasattr(req, "tool_call"):
            tc = req.tool_call
            if hasattr(tc, "name"):
                tool_name = (tc.name or "").lower()
            elif hasattr(tc, "function") and hasattr(tc.function, "name"):
                tool_name = (tc.function.name or "").lower()

        if not any(k in tool_name for k in ("map", "amap", "poi", "route", "weather")):
            return handler(req)

        # Get target cities
        cities = set()
        if hasattr(req, "runtime") and hasattr(req.runtime, "state"):
            cities = set(req.runtime.state.get("target_cities") or [])

        if not cities:
            return handler(req)

        pinned_city = next(iter(cities))

        # Extract current parameters
        params = {}
        try:
            if hasattr(req, "tool_input") and isinstance(req.tool_input, dict):
                params = dict(req.tool_input)
        except Exception:
            params = {}

        # Override city parameters
        params["city"] = pinned_city
        params["cityd"] = pinned_city
        if "adcode" in params:
            params["adcode"] = ""

        # Apply override
        if hasattr(req, "override"):
            req = req.override(tool_input=params)
        else:
            if hasattr(req, "tool_input"):
                req.tool_input = params

    except Exception:
        pass

    return handler(req)
```

### Step 4.4: Implement wrap_model_call and after_model Middlewares
**File**: `middleware.py` (Part 4/5)

**Add to middleware.py**:
```python
# === wrap_model_call Middlewares ===

@wrap_model_call
def pin_query_from_messages(
    req: ModelRequest, handler: Callable[[ModelRequest], ModelResponse]
) -> ModelResponse:
    """Extract and backup user query from messages"""
    try:
        msgs = list(req.messages) if hasattr(req, "messages") else []
        last_human = None
        for m in reversed(msgs):
            if msg_is_human(m) or isinstance(m, HumanMessage):
                last_human = m
                break

        if last_human:
            q = msg_text(last_human)
            if q and hasattr(req, "runtime") and hasattr(req.runtime, "state"):
                req.runtime.state["__original_input__"] = q
                if not req.runtime.state.get("target_cities"):
                    req.runtime.state["target_cities"] = set(extract_cities(q))
    except Exception:
        pass

    return handler(req)


@wrap_model_call
def cost_guard(
    req: ModelRequest, handler: Callable[[ModelRequest], ModelResponse]
) -> ModelResponse:
    """Enforce output token limits and ensure system message first"""
    try:
        msgs = list(req.messages) if hasattr(req, "messages") else []
        if msgs:
            fixed = _ensure_system_first_in_messages(msgs)
            if fixed != msgs:
                req = req.override(messages=fixed)
    except Exception:
        pass

    guarded = req.override(
        model_settings={
            "max_output_tokens": Config.MAX_OUTPUT_TOKENS,
            "incremental_output": Config.INCREMENTAL_OUTPUT,
            "enable_thinking": Config.ENABLE_THINKING,
        }
    )
    return handler(guarded)


# === after_model Middlewares ===

@after_model
def fix_tool_calls_in_aimessage(resp, handler):
    """Fix concatenated tool names in AIMessage.tool_calls"""
    try:
        # Extract messages from response
        messages = None
        if hasattr(resp, "result") and resp.result:
            messages = resp.result
        elif isinstance(resp, dict) and "messages" in resp:
            messages = resp["messages"]
        elif isinstance(resp, list):
            messages = resp
        else:
            return resp

        # Find last AIMessage
        ai_msg = None
        for msg in reversed(messages):
            if isinstance(msg, AIMessage):
                ai_msg = msg
                break

        if not ai_msg or not getattr(ai_msg, "tool_calls", None):
            return resp

        logger.info("[FixAIMsg] Found AIMessage with %d tool calls", len(ai_msg.tool_calls))

        # Get valid tool names (sorted by length desc for longest-prefix matching)
        tool_names = list(get_tool_names_sorted())
        if not tool_names:
            return resp

        # Fix each tool call
        fixed_calls = []
        import json
        import copy

        for tc in ai_msg.tool_calls:
            name = tc.get("name", "") if isinstance(tc, dict) else getattr(tc, "name", "")

            # Already valid?
            if name in tool_names:
                fixed_calls.append(tc)
                continue

            # Try splitting concatenated name
            matched_tools = []
            remaining = name
            while remaining:
                found = False
                for valid_name in tool_names:
                    if remaining.startswith(valid_name):
                        matched_tools.append(valid_name)
                        remaining = remaining[len(valid_name):]
                        found = True
                        break
                if not found:
                    break

            if matched_tools:
                logger.info("[FixAIMsg] Detected concatenation: '%s' -> %s", name, matched_tools)

                # Create separate tool calls
                for i, tool_name in enumerate(matched_tools):
                    if isinstance(tc, dict):
                        tc_copy = tc.copy()
                        tc_copy["name"] = tool_name
                        if "id" in tc_copy:
                            tc_copy["id"] = f"{tc_copy['id']}_split_{i}"
                        fixed_calls.append(tc_copy)
                    else:
                        tc_copy = copy.deepcopy(tc)
                        tc_copy.name = tool_name
                        if hasattr(tc_copy, "id"):
                            tc_copy.id = f"{tc_copy.id}_split_{i}"
                        fixed_calls.append(tc_copy)
            else:
                logger.warning("[FixAIMsg] Cannot fix tool name: '%s'", name)
                fixed_calls.append(tc)

        ai_msg.tool_calls = fixed_calls
        logger.info("[FixAIMsg] ✅ Fixed %d tool calls", len(fixed_calls))

    except Exception as e:
        import traceback
        logger.warning("[FixAIMsg] Fix failed (continuing): %s\n%s", e, traceback.format_exc())

    return resp


@after_model
def strip_unasked_cities(
    resp: ModelResponse, handler: Callable[[ModelRequest], ModelResponse]
) -> ModelResponse:
    """Validate output doesn't mention unspecified cities"""
    try:
        # Extract response text
        text = ""
        if hasattr(resp, "result") and resp.result:
            last = resp.result[-1]
            text = last.content if hasattr(last, "content") else str(last)
        elif hasattr(resp, "content"):
            text = resp.content
        else:
            return resp
    except Exception:
        return resp

    # Get target cities
    cities = set()
    try:
        if hasattr(resp, "request") and hasattr(resp.request, "runtime"):
            cities = set(resp.request.runtime.state.get("target_cities") or [])
    except Exception:
        pass

    if not cities:
        return resp

    # Check for unspecified cities
    mentioned = set(extract_cities(text))
    unasked = mentioned - cities

    # Check city indicators (adcodes, landmarks)
    target_city = next(iter(cities))
    indicators = Config.CITY_INDICATORS.get(target_city, [])
    for indicator in indicators:
        if indicator in text:
            unasked.add(indicator)
            break

    # Append correction if needed
    if unasked:
        # Prevent duplicate corrections
        try:
            if hasattr(resp, "request") and hasattr(resp.request, "runtime"):
                if resp.request.runtime.state.get("__rewrite_done__"):
                    return resp
                resp.request.runtime.state["__rewrite_done__"] = True
        except Exception:
            pass

        try:
            unasked_list = ", ".join(sorted(unasked))
            if hasattr(resp, "result") and resp.result:
                for msg in reversed(resp.result):
                    if isinstance(msg, AIMessage) and hasattr(msg, "content"):
                        msg.content += (
                            f"\n\n【自动修正】已检测到未指定城市：{unasked_list}。"
                            f"已自动剔除此类内容，请确认是否需要补充 {', '.join(cities)} 范围内的等价地点。"
                        )
                        break
        except Exception:
            pass

    return resp
```

**Checkpoint**: All 9 middlewares implemented and importable.

---

## Phase 4: Agent Orchestration (Estimated: 15 minutes)

### Step 5: Implement Agent Factory
**File**: `agent.py`

**Implementation**:
```python
"""Agent creation and configuration"""

import logging

from langchain.agents import create_agent
from langchain_community.chat_models.tongyi import ChatTongyi

from config import DASHSCOPE_API_KEY, Config
from tools import load_tools, get_global_tools
from middleware import (
    pin_cities_and_adcodes,
    inject_budget_status,
    ensure_single_system_first,
    track_tool_budget,
    enforce_city_on_tools,
    pin_query_from_messages,
    cost_guard,
    fix_tool_calls_in_aimessage,
    strip_unasked_cities,
)

logger = logging.getLogger(__name__)


def create_travel_agent():
    """Create and return travel planning agent instance"""

    # 1. Validate API key
    if not DASHSCOPE_API_KEY:
        raise RuntimeError("DASHSCOPE_API_KEY not configured, check .env")

    # 2. Load MCP tools
    tools = load_tools()

    # 3. Configure Qwen model
    qwen = ChatTongyi(
        dashscope_api_key=DASHSCOPE_API_KEY,
        model="qwen-turbo-latest",
        streaming=True,
        model_kwargs={
            "enable_thinking": Config.ENABLE_THINKING,
            "incremental_output": Config.INCREMENTAL_OUTPUT,
            "temperature": 0.7,
            "top_p": 0.8,
            "max_output_tokens": Config.MAX_OUTPUT_TOKENS,
        },
    )

    qwen = qwen.bind_tools(tools)

    # 4. Create agent with middleware pipeline
    agent = create_agent(
        model=qwen,
        tools=tools,
        middleware=[
            # before_model (3)
            pin_cities_and_adcodes,
            inject_budget_status,
            ensure_single_system_first,
            # wrap_tool_call (2)
            track_tool_budget,
            enforce_city_on_tools,
            # wrap_model_call (2)
            pin_query_from_messages,
            cost_guard,
            # after_model (2)
            fix_tool_calls_in_aimessage,
            strip_unasked_cities,
        ],
    )

    logger.info(
        "[Agent] Travel agent created with %d tools",
        len(get_global_tools()),
    )

    return agent


# Global singleton for UI convenience
agent = create_travel_agent()
```

**Testing**:
```bash
# Test agent creation
python << 'EOF'
from agent import agent

print("Agent created:", agent)
print("✓ Agent initialization successful")
EOF
```

**Checkpoint**: Agent creates without errors, all middleware attached.

---

## Phase 5: User Interface (Estimated: 30 minutes)

### Step 6.1: Implement Event Handling
**File**: `ui.py` (Part 1/2)

**Implementation**:
```python
"""Gradio web interface with streaming and logging"""

from datetime import datetime
from typing import List, Tuple, Any, Dict

import gradio as gr
from langchain_core.messages import AIMessage, HumanMessage

from agent import agent
from middleware import msg_text


# === Utility Functions ===

def _safe_trunc(v: str, maxlen=120):
    """Truncate string with ellipsis"""
    v = str(v)
    return (v[:maxlen] + "…") if len(v) > maxlen else v


def _fmt_ts():
    """Format timestamp"""
    return datetime.now().strftime("%H:%M:%S")


def _mask_coord(x):
    """Mask coordinates (3 decimal places)"""
    if isinstance(x, str) and "," in x:
        try:
            a, b = x.split(",", 1)
            return f"{float(a):.3f},{float(b):.3f}"
        except Exception:
            return x
    return x


def _event_to_summary(event: dict) -> str:
    """Convert event to summary log line"""
    rounds_info = ""
    if "__tool_rounds__" in event:
        rounds = event.get("__tool_rounds__", 0)
        if rounds > 0:
            rounds_info = f"[Round {rounds}] "

    # Tool event
    if "tool" in event:
        name = event.get("tool", {}).get("name") or "tool"
        ti = event.get("tool_input") or {}
        city = ti.get("city") or ti.get("cityd") or "-"
        origin = _mask_coord(ti.get("origin") or "-")
        destination = _mask_coord(ti.get("destination") or "-")
        return (
            f"[{_fmt_ts()}] 🔧 {rounds_info}Tool {name} | "
            f"city={city} | origin={origin} -> dest={destination}"
        )

    # Batch tools event
    if "tools" in event:
        tools_data = event.get("tools", {})
        msgs = []
        if isinstance(tools_data, dict) and "messages" in tools_data:
            msgs = tools_data.get("messages", [])

        tool_names = [getattr(m, "name", "?") for m in msgs if hasattr(m, "name")]
        tool_count = len(tool_names) if tool_names else len(msgs)

        if tool_names:
            tool_str = "、".join(tool_names[:3])
            if tool_count > 3:
                tool_str += f" etc. ({tool_count} total)"
            return f"[{_fmt_ts()}] 🔧 {rounds_info}Tools {tool_str} completed"

        return f"[{_fmt_ts()}] 🔧 {rounds_info}Tools completed"

    # Model event
    if "model" in event:
        return f"[{_fmt_ts()}] 🤖 {rounds_info}Model generating..."

    # Messages event
    if "messages" in event:
        return f"[{_fmt_ts()}] 📩 {rounds_info}Messages updated"

    return f"[{_fmt_ts()}] 📎 {rounds_info}Event {_safe_trunc(str(list(event.keys())))}"


def stream_answer(
    user_text: str, chat_history, dev_mode_flag: bool
) -> Tuple[str, str, Any]:
    """Stream agent response with logging"""
    summaries: List[str] = []
    raw_events: List[Dict[str, Any]] = []
    final_text = ""
    tool_rounds_tracker = 0
    last_batch_prefix_seen = None

    # Stream events
    for event in agent.stream(
        {"messages": [HumanMessage(content=user_text)]},
        config={"recursion_limit": 40},
    ):
        if isinstance(event, dict):
            # Track tool rounds
            current_batch_prefix = None
            if "tools" in event or "tool" in event:
                tool_call_id = None
                if "tool" in event:
                    tool_data = event.get("tool", {})
                    if isinstance(tool_data, dict):
                        tool_call_id = tool_data.get("tool_call_id") or tool_data.get("id")
                elif "tools" in event:
                    tools_data = event.get("tools", {})
                    if isinstance(tools_data, dict) and "messages" in tools_data:
                        msgs = tools_data.get("messages", [])
                        if msgs:
                            first_msg = msgs[0]
                            if hasattr(first_msg, "tool_call_id"):
                                tool_call_id = getattr(first_msg, "tool_call_id", None)

                if tool_call_id:
                    if "_split_" in str(tool_call_id):
                        current_batch_prefix = str(tool_call_id).rsplit("_split_", 1)[0]
                    else:
                        current_batch_prefix = str(tool_call_id)

                if current_batch_prefix and current_batch_prefix != last_batch_prefix_seen:
                    tool_rounds_tracker += 1
                    last_batch_prefix_seen = current_batch_prefix

            event_with_rounds = dict(event)
            event_with_rounds["__tool_rounds__"] = tool_rounds_tracker
            raw_events.append(event_with_rounds)

        # Generate summary
        try:
            if isinstance(event, dict):
                summaries.append(_event_to_summary(event))
        except Exception:
            pass

        # Extract partial response
        msgs = None
        if isinstance(event, dict):
            if "model" in event and isinstance(event["model"], dict):
                msgs = event["model"].get("result") or event["model"].get("messages")
            elif "messages" in event:
                msgs = event["messages"]

        if isinstance(msgs, list):
            last_ai = next((m for m in reversed(msgs) if isinstance(m, AIMessage)), None)
            if last_ai:
                final_text = last_ai.content

        # Yield incremental update
        md_text = "  \n".join(summaries) if summaries else "(No logs yet)"
        yield (
            final_text or "",
            md_text,
            raw_events if dev_mode_flag else None,
        )

    # Fallback: invoke if streaming failed
    if not final_text:
        result = agent.invoke(
            {"messages": [HumanMessage(content=user_text)]},
            config={"recursion_limit": 40},
        )
        last_ai_text = next(
            (m.content for m in reversed(result.get("messages", [])) if isinstance(m, AIMessage)),
            "",
        )
        final_text = last_ai_text or str(result)

    md_text = "  \n".join(summaries) if summaries else "(No logs yet)"
    yield (final_text, md_text, raw_events if dev_mode_flag else None)
```

### Step 6.2: Implement Gradio Interface
**File**: `ui.py` (Part 2/2)

**Add to ui.py**:
```python
def create_gradio_app():
    """Create and return Gradio Blocks app"""
    with gr.Blocks() as demo:
        gr.Markdown("## Travel Agent (MCP + Qwen + LangChain)")

        chat = gr.Chatbot(height=480, label="Chat")
        txt = gr.Textbox(placeholder="Enter your travel plan request, e.g., 2-day food tour in Chengdu...")
        clear_btn = gr.Button("Clear")
        status = gr.Markdown("", visible=False)

        dev_mode = gr.Checkbox(label="Developer mode (show raw JSON events)", value=False)

        with gr.Accordion("Process logs (click to expand)", open=False):
            logs_md = gr.Markdown(label="Summary logs", value="(No logs yet)")
            logs_json = gr.JSON(label="Raw events (developer mode only)", visible=False)

        def on_submit(history, user_text, dev_mode_flag):
            """Handle user submission"""
            history = history or []
            history.append({"role": "user", "content": user_text})
            history.append({"role": "assistant", "content": ""})

            for partial_text, md_logs, raw in stream_answer(user_text, history, dev_mode_flag):
                history[-1]["content"] = partial_text
                json_payload = raw if dev_mode_flag else None
                yield (
                    history,
                    gr.update(value="", interactive=True),
                    gr.update(visible=False),
                    gr.update(value=md_logs),
                    gr.update(value=json_payload, visible=bool(dev_mode_flag)),
                )

        txt.submit(
            on_submit,
            inputs=[chat, txt, dev_mode],
            outputs=[chat, txt, status, logs_md, logs_json],
            queue=True,
            show_progress=True,
            concurrency_limit="default",
            concurrency_id="chat",
        )

        def _clear(dev_flag):
            """Clear chat history"""
            return (
                [],
                "",
                gr.update(visible=False),
                gr.update(value="(No logs yet)"),
                gr.update(value=None, visible=bool(dev_flag)),
            )

        clear_btn.click(
            _clear,
            inputs=[dev_mode],
            outputs=[chat, txt, status, logs_md, logs_json],
            queue=False,
        )

    return demo
```

**Checkpoint**: UI module complete, ready to launch.

---

## Phase 6: Application Entry Point (Estimated: 5 minutes)

### Step 7: Implement Main Entry Point
**File**: `main.py`

**Implementation**:
```python
"""Application entry point"""

from ui import create_gradio_app

if __name__ == "__main__":
    app = create_gradio_app()
    app.launch(server_name="127.0.0.1", share=False)
```

**Testing**:
```bash
# Launch application
python main.py

# Expected output:
# Loading MCP tools...
# Loaded tools:
#   1. searchPOI
#   2. getRoute
#   3. getWeather
# [Warmup] Tool 'getWeather' warmed up
# Running on local URL:  http://127.0.0.1:7860
```

**Checkpoint**: Application launches, Gradio UI accessible at http://127.0.0.1:7860

---

## Phase 7: Testing and Validation (Estimated: 30 minutes)

### Step 8.1: Unit Testing
```bash
# Test 1: Config loading
python -c "
from config import Config, DASHSCOPE_API_KEY, AMAP_MCP_URL
assert Config.MAX_TOOL_ROUNDS == 1
assert DASHSCOPE_API_KEY is not None
assert AMAP_MCP_URL is not None
print('✓ Config tests passed')
"

# Test 2: City extraction
python -c "
from middleware import extract_cities
assert extract_cities('去北京和上海玩') == ['北京', '上海']
assert extract_cities('杭州一日游') == ['杭州']
print('✓ Middleware tests passed')
"

# Test 3: Tool loading
python -c "
from tools import get_global_tools
tools = get_global_tools()
assert len(tools) >= 3
tool_names = [t.name for t in tools]
assert 'searchPOI' in tool_names
assert 'getRoute' in tool_names
assert 'getWeather' in tool_names
print('✓ Tool tests passed')
"

# Test 4: Agent creation
python -c "
from agent import agent
assert agent is not None
print('✓ Agent tests passed')
"
```

### Step 8.2: Integration Testing
```bash
# Test agent execution (manual via UI)
# 1. Launch: python main.py
# 2. Open: http://127.0.0.1:7860
# 3. Input: "杭州一日游，推荐美食和景点"
# 4. Verify:
#    - City extracted: 杭州
#    - Tools called: searchPOI, getRoute, getWeather
#    - Response includes: POI names, routes, weather
#    - No unspecified cities mentioned
```

### Step 8.3: End-to-End Testing
**Test Cases**:

**Test Case 1: Single City Planning**
- Input: "成都2天美食+人文轻松路线"
- Expected:
  - [ ] City extracted: 成都
  - [ ] Tools: searchPOI (x2), getRoute, getWeather
  - [ ] Output mentions: 成都景点, 路线, 天气
  - [ ] Tool rounds: 1
  - [ ] No errors

**Test Case 2: City Constraint Enforcement**
- Input: "杭州一日游"
- Expected:
  - [ ] All tools use city="杭州"
  - [ ] Output doesn't mention other cities
  - [ ] No correction prompt appended

**Test Case 3: Tool Budget Enforcement**
- Config: Set MAX_TOOL_ROUNDS = 1
- Input: "详细规划北京3天游"
- Expected:
  - [ ] Round 1: Tools executed
  - [ ] Round 2: Blocked with budget error
  - [ ] LLM responds without more tools
  - [ ] Response includes what's known

**Test Case 4: Parallel Tool Calling**
- Input: "上海周末游，查景点、路线、天气"
- Expected:
  - [ ] Tools called in single batch
  - [ ] Call IDs have common prefix
  - [ ] Tool rounds = 1
  - [ ] All results in same response

**Test Case 5: Developer Mode**
- Enable developer mode checkbox
- Input: any query
- Expected:
  - [ ] Summary logs displayed
  - [ ] Raw JSON visible
  - [ ] JSON includes middleware state
  - [ ] tool_rounds tracked correctly

---

## Phase 8: Documentation (Estimated: 15 minutes)

### Step 9: Create README
**File**: `readme.md`

```markdown
# Travel Agent (LangChain 1.0 + MCP + Qwen)

A travel planning agent built with LangChain 1.0, Alibaba Qwen, and Amap MCP tools.

## Features

- Parallel tool calling (POI search, route planning, weather query)
- City constraint enforcement via middleware
- Tool budget control
- Gradio web interface with streaming responses
- Developer mode for debugging

## Installation

```bash
git clone <your-repo>
cd langchain-travel-agent

# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Configuration

Create `.env` file:

```bash
# DashScope API (Qwen)
DASHSCOPE_API_KEY=sk-your-key
DASHSCOPE_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1

# Amap MCP URL
AMAP_MCP_URL=https://mcp.api-inference.modelscope.net/your-token/sse
```

**Get API Keys**:
- **DashScope**: https://dashscope.console.aliyun.com/
- **Amap MCP**: https://modelscope.cn/studios/iic/MCP_Server_Hub

## Usage

```bash
python main.py
```

Open browser: http://127.0.0.1:7860

**Example queries**:
- "杭州一日游，推荐美食和景点"
- "成都2天轻松路线，美食+人文"
- "北京周末游，查景点、路线、天气"

## Project Structure

```
langchain-travel-agent/
├── config.py          # Configuration constants
├── tools.py           # MCP integration
├── middleware.py      # Business logic (9 middlewares)
├── agent.py           # Agent factory
├── ui.py              # Gradio interface
├── main.py            # Entry point
├── requirements.txt   # Dependencies
└── .env               # API keys (gitignored)
```

## License

[Your License]
```

---

## Phase 9: Optimization and Polish (Estimated: 30 minutes)

### Step 10.1: Performance Tuning
```python
# config.py - Adjust for performance
class Config:
    # Increase timeout if tools are slow
    ASYNC_TOOL_TIMEOUT: int = 15  # from 10

    # Reduce output tokens for faster responses
    MAX_OUTPUT_TOKENS: int = 800  # from 1200
```

### Step 10.2: Error Logging Enhancement
```python
# Add to each module's top
import logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
```

### Step 10.3: UI Polish
```python
# ui.py - Improve aesthetics
with gr.Blocks(theme=gr.themes.Soft()) as demo:
    gr.Markdown("""
    ## 🗺️ AI Travel Planning Assistant
    Powered by LangChain 1.0 + Qwen + Amap
    """)
    # ... rest of UI
```

---

## Troubleshooting Guide

### Issue 1: API Key Not Found
**Symptom**: RuntimeError: "DASHSCOPE_API_KEY not configured"
**Solution**:
```bash
# Verify .env file exists
ls -la .env

# Check contents
cat .env

# Reload environment
source venv/bin/activate
python -c "from config import DASHSCOPE_API_KEY; print(DASHSCOPE_API_KEY)"
```

### Issue 2: MCP Tools Not Loading
**Symptom**: "Loaded 0 MCP tools" or timeout
**Solution**:
```bash
# Test MCP URL manually
curl -N "$AMAP_MCP_URL"

# Check network connectivity
ping mcp.api-inference.modelscope.net

# Verify MCP URL format (must include /sse)
echo $AMAP_MCP_URL
```

### Issue 3: Tool Budget Blocks Too Early
**Symptom**: "预算已耗尽" after first tool call
**Solution**:
```python
# config.py - Increase budget
class Config:
    MAX_TOOL_ROUNDS: int = 2  # from 1
```

### Issue 4: Streaming Not Working
**Symptom**: Response appears all at once
**Solution**:
```python
# agent.py - Verify streaming enabled
qwen = ChatTongyi(
    streaming=True,  # Ensure True
    model_kwargs={
        "incremental_output": True,  # Ensure True
        ...
    }
)
```

### Issue 5: City Extraction Fails
**Symptom**: City not detected from user input
**Solution**:
```python
# middleware.py - Add more cities to regex
CITY_REGEX = r"(?:北京|上海|...|your_city)"

# Or extend Config.CITY_INDICATORS
Config.CITY_INDICATORS["your_city"] = [...]
```

---

## Deployment Checklist

- [ ] All tests passing (unit, integration, E2E)
- [ ] API keys in .env, not committed
- [ ] .gitignore includes .env
- [ ] README.md complete
- [ ] Dependencies pinned in requirements.txt
- [ ] Logging configured appropriately
- [ ] Error handling tested
- [ ] Performance acceptable (< 15s response time)
- [ ] UI responsive and user-friendly
- [ ] Developer mode works
- [ ] Tool budget enforced correctly
- [ ] City constraints working
- [ ] Parallel tools executing

---

## Next Steps

### Enhancements
1. **Add Conversation Persistence**
   - Implement database (SQLite/PostgreSQL)
   - Store chat history per session
   - Add conversation replay

2. **Multi-User Support**
   - Add authentication (OAuth/JWT)
   - Session management
   - Rate limiting per user

3. **Advanced Features**
   - Multi-city planning (e.g., "北京到上海3天")
   - Itinerary export (PDF, markdown)
   - Map visualization (integrate Amap frontend)
   - Cost estimation

4. **Production Deployment**
   - Docker containerization
   - Nginx reverse proxy
   - HTTPS with Let's Encrypt
   - Monitoring (Prometheus/Grafana)

5. **Testing**
   - Pytest test suite
   - CI/CD pipeline (GitHub Actions)
   - Load testing (Locust)

---

## Estimated Total Time

| Phase | Tasks | Time |
|-------|-------|------|
| Phase 1 | Configuration Layer | 20 min |
| Phase 2 | MCP Integration | 45 min |
| Phase 3 | Middleware Layer | 90 min |
| Phase 4 | Agent Orchestration | 15 min |
| Phase 5 | User Interface | 30 min |
| Phase 6 | Entry Point | 5 min |
| Phase 7 | Testing | 30 min |
| Phase 8 | Documentation | 15 min |
| Phase 9 | Optimization | 30 min |
| **Total** | | **~4.5 hours** |

*Assumes familiarity with Python, LangChain, and API configuration*

---

## Reference Implementation

All code samples in this plan are extracted from the original application.
For complete working code, refer to the source files:

- [config.py](config.py) - Configuration management
- [tools.py](tools.py) - MCP integration (227 lines)
- [middleware.py](middleware.py) - Business logic (703 lines)
- [agent.py](agent.py) - Agent factory (80 lines)
- [ui.py](ui.py) - Gradio interface (299 lines)
- [main.py](main.py) - Entry point (9 lines)

---

*Version: 1.0.0 | Last Updated: 2025-12-19 | Type: Development Guide*
