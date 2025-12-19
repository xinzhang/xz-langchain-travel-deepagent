# CLAUDE.md - LangChain Travel Agent Code Standards

Project-specific coding standards and conventions for the LangChain Travel Agent application.

## Code Philosophy

- Flat, modular architecture with clear separation of concerns
- Single responsibility per module
- Explicit over implicit
- Graceful degradation with comprehensive logging
- Type hints for clarity (Python 3.9+ union syntax: `str | None`)

## Module Organization

### File Structure Pattern
```
project/
├── config.py          # Configuration constants and environment variables
├── tools.py           # External service integrations (MCP adapters)
├── middleware.py      # Control logic and constraints
├── agent.py           # Agent factory and initialization
├── ui.py             # User interface layer
└── main.py           # Application entry point
```

### Module Responsibilities

**config.py**
- Centralize all configuration constants
- Load and validate environment variables
- Define immutable settings via class attributes
- No business logic

**tools.py**
- Abstract external service integrations
- Provide sync/async adapters
- Manage connection lifecycles
- Cache and warmup strategies

**middleware.py**
- Implement cross-cutting concerns
- Enforce business constraints
- Separate middleware by execution phase
- Document decorator usage (@before_model, @wrap_tool_call, etc.)

**agent.py**
- Factory pattern for agent creation
- Dependency injection
- Configuration validation
- Global singleton export for convenience

**ui.py**
- Pure presentation logic
- Stream processing and event formatting
- No business logic beyond display
- Gradio-specific implementations

**main.py**
- Minimal entry point
- Direct dependency import
- Single responsibility: launch application

## Code Style Standards

### Import Organization
```python
# 1. Standard library
import logging
import re
from typing import List, Dict, Any

# 2. Third-party frameworks
from langchain.agents import create_agent
from langchain_core.messages import SystemMessage

# 3. Local modules (absolute imports)
from config import Config, DASHSCOPE_API_KEY
from tools import load_tools
from middleware import pin_cities_and_adcodes
```

### Naming Conventions

**Variables and Functions**
- snake_case for functions, variables, parameters
- Descriptive names over abbreviations
- Prefix private with underscore: `_ensure_async_loop()`
- Global constants: SCREAMING_SNAKE_CASE
- Module-level caches: `_GLOBAL_TOOLS`, `_TOOL_NAME_SET`

**Classes**
- PascalCase for class names
- Configuration classes use singular: `Config` (not `Configs`)
- Avoid manager/handler suffixes unless truly managing lifecycle

**Constants**
- Define in `Config` class for project settings
- Use module-level for API keys: `DASHSCOPE_API_KEY`
- Group related constants in dictionaries: `CITY_INDICATORS`

### Type Hints
```python
# Modern union syntax (Python 3.10+)
def load_tools() -> List[Tool]:
    ...

def _ensure_async_loop() -> asyncio.AbstractEventLoop | None:
    ...

# Dictionary types
def extract_cities(text: str) -> list[str]:
    ...

# Callable types with full signature
from typing import Callable
def middleware(
    req: ModelRequest,
    handler: Callable[[ModelRequest], ModelResponse]
) -> ModelResponse:
    ...
```

### Documentation Strings

**Module Level**
```python
"""Short description of module purpose

Optional extended description for complex modules.
"""
```

**Function Level**
```python
def wrap_async_tool_to_sync(t):
    """Convert async MCP tool to sync LangChain Tool/StructuredTool

    - If tool defines args_schema -> StructuredTool (kwargs form)
    - Otherwise -> Tool (single parameter)
    """
```

**Inline Comments**
- Use for complex logic explanation
- Prefer self-documenting code over comments
- Chinese acceptable for domain-specific terms (城市, 工具预算)

## Error Handling Standards

### Exception Strategy
```python
# Pattern: Try-Warn-Continue
try:
    # Critical but recoverable operation
    loop = asyncio.new_event_loop()
except Exception as e:
    logger.warning("[Context] Operation failed, fallback strategy: %s", e)
    return fallback_value

# Pattern: Try-Log-Return
try:
    # Non-critical enhancement
    runtime.state["debug_info"] = debug_data
except Exception:
    pass  # Silent failure acceptable

# Pattern: Fail-Fast
if not DASHSCOPE_API_KEY:
    raise RuntimeError("DASHSCOPE_API_KEY not configured, check .env")
```

### Logging Levels

**INFO**: Lifecycle events, successful operations
```python
logger.info("[Agent] Travel agent created with %d tools", len(tools))
logger.info("[Budget] Round %d/%d started", current, max_rounds)
```

**WARNING**: Recoverable errors, fallbacks triggered
```python
logger.warning("[AsyncLoop] Failed to create loop, fallback to anyio.run(): %s", e)
logger.warning("[FixAIMsg] Cannot fix tool name: '%s'", name)
```

**DEBUG**: Detailed diagnostics, normally disabled
```python
logger.debug("[Warmup] Tool '%s' warmup failed (ignored): %s", tool.name, e)
```

### Logging Format
```python
# Context prefix in brackets
logger.info("[Module] Event description: %s", variable)

# Emoji for visual scanning (optional, UI layer only)
logger.info("[Budget] 🔄 Starting round %d", round_num)
```

## LangChain 1.0 Patterns

### Middleware Architecture

**Execution Phases**
```python
# 1. Before Model Call - Modify state/messages before LLM
@before_model
def middleware_name(state: AgentState, runtime) -> dict | None:
    return {"messages": modified_messages}  # or None for no change

# 2. Wrap Model Call - Intercept LLM requests
@wrap_model_call
def middleware_name(req: ModelRequest, handler: Callable) -> ModelResponse:
    modified_req = req.override(messages=...)
    return handler(modified_req)

# 3. Wrap Tool Call - Intercept tool executions
@wrap_tool_call
def middleware_name(req, handler):
    modified_req = req.override(tool_input=...)
    return handler(modified_req)

# 4. After Model Call - Process LLM responses
@after_model
def middleware_name(resp: ModelResponse, handler: Callable) -> ModelResponse:
    # Modify resp.result messages
    return resp
```

### Runtime State Management
```python
# Read from runtime state
cities = runtime.state.get("target_cities", set())

# Write to runtime state (non-invasive tracking)
runtime.state["tool_rounds"] = current_round
runtime.state["_tools_in_round"] = set()

# Use __ prefix for internal flags
runtime.state["__rewrite_done__"] = True
```

### Message Handling
```python
# Always check message type
if isinstance(m, SystemMessage):
    ...
elif isinstance(m, HumanMessage):
    ...
elif isinstance(m, AIMessage):
    if hasattr(m, "tool_calls"):
        ...

# Handle dict messages (compatibility)
if isinstance(m, dict) and m.get("role") == "system":
    ...

# Extract content safely
def msg_text(m) -> str:
    if isinstance(m, BaseMessage):
        c = getattr(m, "content", "")
        if isinstance(c, str):
            return c
        # Handle list content (multimodal)
        ...
    return ""
```

## Async/Sync Integration

### Event Loop Management
```python
# Global persistent loop for MCP async tools
_ASYNC_LOOP: asyncio.AbstractEventLoop | None = None
_ASYNC_LOOP_THREAD: threading.Thread | None = None
_ASYNC_LOOP_LOCK = threading.Lock()

def _ensure_async_loop() -> asyncio.AbstractEventLoop | None:
    """Thread-safe loop initialization"""
    global _ASYNC_LOOP, _ASYNC_LOOP_THREAD

    # Double-check locking pattern
    if _ASYNC_LOOP and _ASYNC_LOOP.is_running():
        return _ASYNC_LOOP

    with _ASYNC_LOOP_LOCK:
        if _ASYNC_LOOP and _ASYNC_LOOP.is_running():
            return _ASYNC_LOOP

        # Create daemon thread with loop
        ...
```

### Sync Wrapper Pattern
```python
def _run_coroutine_sync(coro_func, *args, **kwargs):
    """Execute async function synchronously with timeout"""
    loop = _ensure_async_loop()
    if loop:
        try:
            fut = asyncio.run_coroutine_threadsafe(
                coro_func(*args, **kwargs), loop
            )
            return fut.result(timeout=Config.ASYNC_TOOL_TIMEOUT)
        except Exception as e:
            logger.warning("Execution failed, fallback to anyio.run(): %s", e)

    # Fallback: anyio.run() for one-off execution
    async def _runner():
        return await coro_func(*args, **kwargs)
    return anyio.run(_runner)
```

## Configuration Management

### Environment Variables
```python
# .env file (never commit)
DASHSCOPE_API_KEY=sk-xxx
AMAP_MCP_URL=https://...

# config.py loading
from dotenv import load_dotenv
load_dotenv()

# Export for module use
DASHSCOPE_API_KEY: str | None = os.getenv("DASHSCOPE_API_KEY")

# Validation at runtime (agent.py)
if not DASHSCOPE_API_KEY:
    raise RuntimeError("DASHSCOPE_API_KEY not configured")
```

### Configuration Class
```python
class Config:
    """Project-level configuration constants"""

    # Tool budget
    MAX_TOOL_ROUNDS: int = 1

    # Model settings
    MAX_OUTPUT_TOKENS: int = 1200
    ENABLE_THINKING: bool = True
    INCREMENTAL_OUTPUT: bool = True

    # Timeouts
    ASYNC_TOOL_TIMEOUT: int = 10

    # Domain mappings
    CITY_INDICATORS = {
        "成都": ["杭州", "西湖", "330100", ...],
    }
```

## Testing Standards

### Current State
- No automated tests (manual testing via Gradio UI)
- Test strategy: Interactive validation with real APIs

### Future Testing Recommendations
```python
# Unit tests: Pure functions
def test_extract_cities():
    assert extract_cities("去北京和上海玩") == ["北京", "上海"]

# Integration tests: MCP adapters
@pytest.mark.asyncio
async def test_mcp_tool_loading():
    client = init_mcp_client()
    tools = await client.get_tools()
    assert len(tools) > 0

# E2E tests: Full agent flow
def test_agent_city_constraint():
    response = agent.invoke({"messages": [HumanMessage("杭州一日游")]})
    assert "成都" not in extract_cities(response["messages"][-1].content)
```

## UI/UX Standards

### Gradio Interface Principles
- Minimal, focused interface
- Clear feedback on agent actions
- Developer mode for debugging transparency
- Stream-first for perceived performance

### Event Logging Format
```python
# Timestamp + emoji + context + info
"[12:34:56] 🛰 Round 1 - Parsed cities: 杭州"
"[12:34:57] 🔧 Round 1 - Tool searchPOI | city=杭州"
"[12:34:58] 🤖 Round 1 - Model generating..."
```

### Progressive Disclosure
```python
# Default view: Chat + summary logs
chat = gr.Chatbot(height=480)
logs_md = gr.Markdown("Summary logs...")

# Advanced view: Raw JSON events (accordion)
with gr.Accordion("Details", open=False):
    logs_json = gr.JSON(visible=False)  # Only show in dev mode
```

## Security and Privacy

### Sensitive Data Handling
```python
# Mask coordinates in logs
def _mask_coord(x):
    if isinstance(x, str) and "," in x:
        try:
            a, b = x.split(",", 1)
            return f"{float(a):.3f},{float(b):.3f}"
        except Exception:
            return x
    return x
```

### API Key Management
- Never hardcode API keys
- Load from environment variables
- Use `.env` file (gitignored)
- Provide `.env.example` template
- Validate presence at runtime, not import time

### Input Validation
```python
# City extraction (regex-based allowlist)
CITY_REGEX = r"(?:北京|上海|杭州|...)"

def extract_cities(text: str) -> list[str]:
    hits = re.findall(CITY_REGEX, text or "", flags=re.U)
    return list(dict.fromkeys(hits))  # Deduplicate preserving order
```

## Performance Optimization

### Caching Strategies
```python
# Global tool list cache
_GLOBAL_TOOLS: List[Tool] = []

# Lazy-loaded sorted tool names
_TOOL_NAME_SET: Tuple[str, ...] | None = None

def get_tool_names_sorted() -> Iterable[str]:
    global _TOOL_NAME_SET
    if _TOOL_NAME_SET is None and _GLOBAL_TOOLS:
        _TOOL_NAME_SET = tuple(
            sorted([t.name for t in _GLOBAL_TOOLS], key=len, reverse=True)
        )
    return _TOOL_NAME_SET or ()
```

### Warmup Pattern
```python
# Reduce first-request latency
def load_tools() -> List[Tool]:
    tools = [wrap_async_tool_to_sync(t) for t in raw_tools]

    # Warmup: Call one tool to initialize connections
    try:
        for tool in tools:
            if "weather" in tool.name.lower():
                tool.run({"city": "北京"})
                logger.info("[Warmup] Tool '%s' warmed up", tool.name)
                break
    except Exception as e:
        logger.debug("[Warmup] Failed (ignored): %s", e)

    return tools
```

### Streaming for Responsiveness
```python
# Generator-based incremental yield
for event in agent.stream({"messages": [HumanMessage(content=text)]}):
    # Process event
    partial_result = extract_partial_response(event)
    yield partial_result  # Update UI immediately

# Fallback: invoke() if streaming fails
if not final_text:
    result = agent.invoke({"messages": [HumanMessage(content=text)]})
    final_text = extract_final_response(result)
```

## Version Control Standards

### Git Practices
```bash
# .gitignore essentials
.env
__pycache__/
*.pyc
*.log
.vscode/
```

### Commit Message Format
```
type: Short description

Detailed explanation if needed.

Examples:
- feat: Add parallel tool calling support
- fix: Resolve tool name concatenation issue
- refactor: Extract city parsing to middleware
- docs: Update CLAUDE.md with async patterns
- chore: Upgrade langchain to 1.0.1
```

## Dependencies Management

### Version Pinning Strategy
```txt
# requirements.txt
# Core frameworks: Pin minor version for stability
langchain>=1.0.0,<2.0.0
langchain-community>=0.3.0,<1.0.0

# Adapters: Pin patch version for compatibility
langchain-mcp-adapters>=0.0.8

# External services: Pin minor version
dashscope>=1.14.0,<2.0.0

# UI/utilities: Flexible patch versions
gradio>=4.1.0
python-dotenv>=1.0.0
anyio>=4.0.0
```

### Upgrade Protocol
1. Test in isolated environment
2. Check breaking changes in changelogs
3. Update version in requirements.txt
4. Manual regression testing via UI
5. Document migration notes if API changes

## Code Review Checklist

- [ ] Module follows single responsibility principle
- [ ] Type hints on public functions
- [ ] Error handling uses appropriate pattern (fail-fast vs. try-warn-continue)
- [ ] Logging at appropriate levels with context
- [ ] No hardcoded API keys or secrets
- [ ] Sensitive data masked in logs
- [ ] Docstrings on complex functions
- [ ] Thread-safety for global state
- [ ] Middleware phase correctly chosen
- [ ] No business logic in UI layer
- [ ] Configuration in Config class, not inline
- [ ] Imports organized (stdlib, third-party, local)

## Project-Specific Patterns

### City Constraint Enforcement
```python
# Pattern: Extract -> Store -> Enforce -> Validate

# 1. Extract cities from user input (before_model)
@before_model
def pin_cities_and_adcodes(state, runtime):
    cities = extract_cities(user_query)
    runtime.state["target_cities"] = set(cities)
    # Inject system prompt with constraints

# 2. Enforce on tool calls (wrap_tool_call)
@wrap_tool_call
def enforce_city_on_tools(req, handler):
    cities = runtime.state.get("target_cities")
    pinned_city = next(iter(cities))
    params["city"] = pinned_city
    params["cityd"] = pinned_city
    params["adcode"] = ""  # Clear to prevent conflicts

# 3. Validate output (after_model)
@after_model
def strip_unasked_cities(resp, handler):
    mentioned = extract_cities(response_text)
    unasked = mentioned - target_cities
    if unasked:
        append_correction_prompt(resp)
```

### Tool Budget Tracking
```python
# Pattern: Detect Batch -> Count Rounds -> Block Excess

# Use call ID prefix to detect parallel batches
batch_prefix = call_id.rsplit("_split_", 1)[0] if "_split_" in call_id else call_id

# New batch = new round
if batch_prefix != last_batch_prefix:
    tool_rounds += 1

# Parallel calls in same batch = same round
tools_in_round.add(call_id)

# Block when budget exceeded
if tool_rounds > MAX_TOOL_ROUNDS:
    return ToolMessage(content='{"error":"Budget exceeded"}')
```

### Tool Name Concatenation Fix
```python
# Pattern: Detect Invalid -> Split Greedily -> Reconstruct Args

# Detect: Tool name not in valid list
if name not in valid_tool_names:
    # Split: Longest-first matching
    matched = []
    remaining = name
    for valid_name in sorted_tool_names:  # By length desc
        if remaining.startswith(valid_name):
            matched.append(valid_name)
            remaining = remaining[len(valid_name):]

    # Reconstruct: Create separate tool calls with split IDs
    for i, tool_name in enumerate(matched):
        new_call = copy(original_call)
        new_call.name = tool_name
        new_call.id = f"{original_id}_split_{i}"
        new_call.args = original_calls[i].args  # From raw API response
```

## Chinese Language Support

### Acceptable Use Cases
- Domain-specific terms: 城市 (city), 工具预算 (tool budget)
- User-facing messages: System prompts, UI labels
- Log messages for debugging: "【DEBUG】本轮解析城市"
- Comments explaining business logic

### English-Only Requirements
- Code identifiers (variables, functions, classes)
- Module names and file names
- Git commit messages (optional, but preferred)
- API parameter names
- Error types and exception names

---

*Version: 1.0.0 | Last Updated: 2025-12-19 | Language: Python 3.9+*
