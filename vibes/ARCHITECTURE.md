# Architecture Documentation - LangChain Travel Agent

Comprehensive architectural design and code structure documentation.

## Table of Contents
1. [System Overview](#system-overview)
2. [Architecture Patterns](#architecture-patterns)
3. [Module Design](#module-design)
4. [Data Flow](#data-flow)
5. [Middleware Architecture](#middleware-architecture)
6. [Async/Sync Integration](#asyncsync-integration)
7. [State Management](#state-management)
8. [Error Handling Strategy](#error-handling-strategy)

## System Overview

### High-Level Architecture
```
┌─────────────────────────────────────────────────────────────┐
│                         User (Browser)                       │
└────────────────────┬────────────────────────────────────────┘
                     │ HTTP
                     ▼
┌─────────────────────────────────────────────────────────────┐
│                    Gradio Web Interface                      │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────────┐  │
│  │   Chatbot    │  │   Logs MD    │  │   Logs JSON      │  │
│  └──────────────┘  └──────────────┘  └──────────────────┘  │
└────────────────────┬────────────────────────────────────────┘
                     │ Python Function Calls
                     ▼
┌─────────────────────────────────────────────────────────────┐
│                    LangChain Agent                           │
│  ┌─────────────────────────────────────────────────────┐    │
│  │              Middleware Pipeline                    │    │
│  │  before_model → wrap_model → wrap_tool → after     │    │
│  └─────────────────────────────────────────────────────┘    │
│                          │                                   │
│                          ▼                                   │
│  ┌───────────────┐  ┌────────────────┐  ┌──────────────┐  │
│  │  Qwen Model   │  │  Tool Executor │  │  State Mgmt  │  │
│  │  (Tongyi)     │  │                │  │  (Runtime)   │  │
│  └───────┬───────┘  └────────┬───────┘  └──────────────┘  │
└──────────┼──────────────────┼──────────────────────────────┘
           │                   │
           │ HTTPS/API        │ MCP/SSE
           ▼                   ▼
┌────────────────────┐  ┌──────────────────────────────────┐
│  DashScope API     │  │  ModelScope MCP Hub              │
│  (Qwen LLM)        │  │  └─> Amap MCP Server             │
│                    │  │      ├─ searchPOI                │
│  - Streaming       │  │      ├─ getRoute                 │
│  - Function Call   │  │      └─ getWeather               │
│  - Deep Thinking   │  │                                  │
└────────────────────┘  └──────────────────────────────────┘
```

### Technology Stack
```
┌──────────────────────────────────────────────────────────┐
│                    Application Layer                      │
│  Python 3.9+  │  Gradio 4.1+  │  LangChain 1.0+          │
└──────────────────────────────────────────────────────────┘
┌──────────────────────────────────────────────────────────┐
│                   Integration Layer                       │
│  langchain-community  │  langchain-mcp-adapters          │
│  dashscope           │  anyio                            │
└──────────────────────────────────────────────────────────┘
┌──────────────────────────────────────────────────────────┐
│                    External Services                      │
│  Alibaba Qwen API  │  Amap MCP (via ModelScope)          │
└──────────────────────────────────────────────────────────┘
```

## Architecture Patterns

### 1. Layered Architecture
```
┌─────────────────────────────────────────────────────────┐
│  Presentation Layer (ui.py)                             │
│  - Gradio components                                    │
│  - Event formatting                                     │
│  - Stream processing                                    │
└────────────────────┬────────────────────────────────────┘
                     │
┌────────────────────▼────────────────────────────────────┐
│  Orchestration Layer (agent.py)                         │
│  - Agent factory                                        │
│  - Middleware composition                               │
│  - Model binding                                        │
└────────────────────┬────────────────────────────────────┘
                     │
┌────────────────────▼────────────────────────────────────┐
│  Business Logic Layer (middleware.py)                   │
│  - City constraint enforcement                          │
│  - Tool budget tracking                                 │
│  - Output validation                                    │
└────────────────────┬────────────────────────────────────┘
                     │
┌────────────────────▼────────────────────────────────────┐
│  Integration Layer (tools.py)                           │
│  - MCP client management                                │
│  - Async/sync adapters                                  │
│  - Tool wrapping                                        │
└────────────────────┬────────────────────────────────────┘
                     │
┌────────────────────▼────────────────────────────────────┐
│  Configuration Layer (config.py)                        │
│  - Environment variables                                │
│  - Constants                                            │
│  - Settings                                             │
└─────────────────────────────────────────────────────────┘
```

**Benefits**:
- Clear separation of concerns
- Easy to test individual layers
- Flexible to replace implementations
- Dependency flow is unidirectional (top → bottom)

### 2. Middleware Pipeline Pattern
```
┌─────────────────────────────────────────────────────────┐
│                    Agent Execution                       │
└────────────────────┬────────────────────────────────────┘
                     │
         ┌───────────▼───────────┐
         │   before_model (3)    │  ← Extract cities, inject prompts
         └───────────┬───────────┘
                     │
         ┌───────────▼───────────┐
         │   Model Call (LLM)    │  ← Generate response with tool_calls
         └───────────┬───────────┘
                     │
         ┌───────────▼───────────┐
         │  wrap_tool_call (2)   │  ← Track budget, enforce city
         └───────────┬───────────┘
                     │
         ┌───────────▼───────────┐
         │   Tool Execution      │  ← Call MCP tools
         └───────────┬───────────┘
                     │
         ┌───────────▼───────────┐
         │  wrap_model_call (2)  │  ← Pin query, cost guard
         └───────────┬───────────┘
                     │
         ┌───────────▼───────────┐
         │   Model Call (LLM)    │  ← Generate final response
         └───────────┬───────────┘
                     │
         ┌───────────▼───────────┐
         │   after_model (2)     │  ← Fix tool names, validate cities
         └───────────┬───────────┘
                     │
         ┌───────────▼───────────┐
         │   Final Response      │
         └───────────────────────┘
```

**LangChain 1.0 Middleware Hooks**:
- `@before_model`: Modify state before LLM call
- `@wrap_model_call`: Intercept and modify model requests/responses
- `@wrap_tool_call`: Control tool execution
- `@after_model`: Post-process LLM outputs

### 3. Factory Pattern
```python
# agent.py - Factory for Agent creation
def create_travel_agent():
    """Factory method for agent instantiation"""
    # 1. Validate configuration
    if not DASHSCOPE_API_KEY:
        raise RuntimeError("API key missing")

    # 2. Initialize dependencies
    tools = load_tools()
    model = ChatTongyi(...)

    # 3. Compose middleware
    agent = create_agent(
        model=model,
        tools=tools,
        middleware=[...7 middleware functions...]
    )

    return agent

# Global singleton for convenience
agent = create_travel_agent()
```

**Benefits**:
- Centralized configuration
- Easy to test (mock dependencies)
- Single point of validation
- Supports both singleton and multi-instance patterns

### 4. Adapter Pattern
```python
# tools.py - Async to Sync Adapter
def wrap_async_tool_to_sync(async_tool):
    """Adapt MCP async tool to LangChain sync interface"""

    # Detect tool schema
    if hasattr(async_tool, 'args_schema'):
        # Structured tool (kwargs)
        def _sync(**kwargs):
            return _run_coroutine_sync(async_tool.coroutine, **kwargs)

        return StructuredTool.from_function(
            func=_sync,
            name=async_tool.name,
            args_schema=async_tool.args_schema
        )
    else:
        # Simple tool (single arg)
        def _sync(tool_input):
            return _run_coroutine_sync(async_tool.coroutine, tool_input)

        return Tool.from_function(func=_sync, name=async_tool.name)
```

**Benefits**:
- Bridges incompatible interfaces (async MCP ↔ sync LangChain)
- Transparent to consumers
- Preserves tool schema and metadata
- Handles both structured and simple tools

### 5. Observer Pattern (Event Streaming)
```python
# ui.py - Event stream observer
def stream_answer(user_text, chat_history, dev_mode):
    """Observe agent events and update UI incrementally"""
    for event in agent.stream({"messages": [HumanMessage(content=user_text)]}):
        # Process event
        summary = _event_to_summary(event)
        partial_text = extract_partial_response(event)

        # Notify observers (Gradio UI)
        yield (partial_text, summary, raw_events)
```

**Benefits**:
- Real-time UI updates
- Decouples agent execution from presentation
- Supports multiple observers (chat + logs)
- Graceful handling of incomplete events

## Module Design

### File Structure
```
langchain-travel-agent/
├── config.py              (35 lines)   ← Configuration constants
├── tools.py               (227 lines)  ← MCP integration
├── middleware.py          (703 lines)  ← Business logic
├── agent.py               (80 lines)   ← Agent factory
├── ui.py                  (299 lines)  ← Gradio interface
├── main.py                (9 lines)    ← Entry point
├── requirements.txt       (8 lines)    ← Dependencies
├── .env.example           (7 lines)    ← Config template
└── readme.md              (56 lines)   ← Documentation
```

**Total Application Code**: ~1350 lines (excluding docs, config files)

### Module Dependency Graph
```
main.py
  └─> ui.py
        └─> agent.py
              ├─> config.py
              ├─> tools.py
              │     └─> config.py
              └─> middleware.py
                    ├─> config.py
                    └─> tools.py
```

**Dependency Rules**:
- No circular dependencies
- Config is leaf dependency (imported by all)
- UI depends on agent, never vice versa
- Middleware can import tools, but not agent

### config.py - Configuration Module
```python
"""Purpose: Centralize all configuration constants"""

# Structure:
1. Import and load dotenv
2. Define Config class with typed constants
3. Export environment variables as module-level constants

# Key Components:
class Config:
    # Tool budget
    MAX_TOOL_ROUNDS: int = 1

    # Model settings
    MAX_OUTPUT_TOKENS: int = 1200
    ENABLE_THINKING: bool = True
    INCREMENTAL_OUTPUT: bool = True

    # Async timeouts
    ASYNC_TOOL_TIMEOUT: int = 10

    # Business rules
    CITY_INDICATORS = {
        "成都": ["杭州", "西湖", "330100", ...],
    }

# Exported variables:
DASHSCOPE_API_KEY: str | None = os.getenv("DASHSCOPE_API_KEY")
AMAP_MCP_URL: str | None = os.getenv("AMAP_MCP_URL")
```

**Design Decisions**:
- Config class for structured settings (not dict)
- Type hints for IDE support
- Module-level exports for convenience
- No validation (happens in agent.py)

### tools.py - MCP Integration Module
```python
"""Purpose: Load MCP tools and adapt async to sync"""

# Structure:
1. Global state (tool cache, event loop)
2. Async event loop management
3. Async-to-sync wrapper
4. MCP client initialization
5. Tool loading and warmup
6. Query APIs (get_global_tools, get_tool_names_sorted)

# Key Components:

## Global State
_GLOBAL_TOOLS: List[Tool] = []
_TOOL_NAME_SET: Tuple[str, ...] | None = None
_ASYNC_LOOP: asyncio.AbstractEventLoop | None = None

## Event Loop Management
def _ensure_async_loop() -> asyncio.AbstractEventLoop | None:
    # Double-check locking pattern
    # Create daemon thread running loop.run_forever()

def _run_coroutine_sync(coro_func, *args, **kwargs):
    # Try: run_coroutine_threadsafe with timeout
    # Fallback: anyio.run() for one-off execution

## Tool Adaptation
def wrap_async_tool_to_sync(async_tool):
    # Detect schema type (structured vs. simple)
    # Wrap coroutine in sync function
    # Return LangChain Tool or StructuredTool

## Initialization
def init_mcp_client() -> MultiServerMCPClient:
    # Configure SSE transport
    # Return client instance

def load_tools() -> List[Tool]:
    # Initialize MCP client
    # Fetch async tools
    # Wrap to sync
    # Warmup (optional)
    # Cache globally
    # Return tool list
```

**Design Decisions**:
- Persistent event loop for performance
- Thread-safe initialization (lock)
- Graceful fallback (anyio.run)
- Warmup to reduce first-call latency
- Global cache to avoid re-initialization

### middleware.py - Business Logic Module
```python
"""Purpose: Implement agent constraints and enhancements"""

# Structure:
1. Utility functions (msg_is_human, msg_text, extract_cities)
2. before_model middlewares (3)
3. wrap_tool_call middlewares (2)
4. wrap_model_call middlewares (2)
5. after_model middlewares (2)

# Middleware Breakdown:

## before_model Phase
1. pin_cities_and_adcodes:
   - Extract cities from user input
   - Store in runtime.state["target_cities"]
   - Inject system prompt with constraints

2. inject_budget_status:
   - Check tool_rounds vs. MAX_TOOL_ROUNDS
   - Add budget warning to system prompt if exceeded

3. ensure_single_system_first:
   - Deduplicate SystemMessage
   - Ensure single SystemMessage at position 0

## wrap_tool_call Phase
4. track_tool_budget:
   - Detect new batch via call ID prefix
   - Increment tool_rounds on new batch
   - Block tools if budget exceeded
   - Return error ToolMessage on block

5. enforce_city_on_tools:
   - Override tool args: city, cityd
   - Clear adcode to prevent conflicts
   - Only affect map/amap/poi/route tools

## wrap_model_call Phase
6. pin_query_from_messages:
   - Extract last HumanMessage content
   - Store in runtime.state["__original_input__"]
   - Backup city extraction

7. cost_guard:
   - Enforce max_output_tokens
   - Ensure system message first
   - Override model settings

## after_model Phase
8. fix_tool_calls_in_aimessage:
   - Detect concatenated tool names
   - Split using longest-prefix matching
   - Reconstruct args from raw API response
   - Update AIMessage.tool_calls

9. strip_unasked_cities:
   - Extract cities from LLM output
   - Compare with target_cities
   - Check CITY_INDICATORS (adcodes, landmarks)
   - Append correction prompt if mismatch
```

**Design Decisions**:
- Each middleware has single responsibility
- Middleware order matters (documented in agent.py)
- Non-invasive state tracking (runtime.state)
- Try-except in all middlewares (fail-safe)
- Logging at INFO/WARNING levels for debugging

### agent.py - Agent Factory Module
```python
"""Purpose: Create and configure LangChain agent"""

# Structure:
1. Imports (dependencies)
2. Logger initialization
3. Factory function (create_travel_agent)
4. Global singleton export

# Factory Logic:
def create_travel_agent():
    # 1. Validate API key
    if not DASHSCOPE_API_KEY:
        raise RuntimeError("...")

    # 2. Load tools
    tools = load_tools()

    # 3. Configure model
    qwen = ChatTongyi(
        dashscope_api_key=DASHSCOPE_API_KEY,
        model="qwen-turbo-latest",
        streaming=True,
        model_kwargs={...}
    )
    qwen = qwen.bind_tools(tools)

    # 4. Create agent with middleware
    agent = create_agent(
        model=qwen,
        tools=tools,
        middleware=[
            # Order matters!
            pin_cities_and_adcodes,
            inject_budget_status,
            ensure_single_system_first,
            track_tool_budget,
            enforce_city_on_tools,
            pin_query_from_messages,
            cost_guard,
            fix_tool_calls_in_aimessage,
            strip_unasked_cities,
        ]
    )

    logger.info("Agent created with %d tools", len(tools))
    return agent
```

**Design Decisions**:
- Factory pattern for flexibility
- Validation at creation time
- Explicit middleware ordering (comments)
- Global singleton for UI convenience
- Logging for initialization tracking

### ui.py - Gradio Interface Module
```python
"""Purpose: Web interface with streaming and logging"""

# Structure:
1. Utility functions (_safe_trunc, _fmt_ts, _mask_coord)
2. Event summarizer (_event_to_summary)
3. Stream handler (stream_answer)
4. Gradio app factory (create_gradio_app)

# Key Components:

## Event Summarizer
def _event_to_summary(event: dict) -> str:
    # Parse event type (tool, tools, model, messages)
    # Extract key info (tool name, city, timestamps)
    # Format as human-readable log line
    # Return: "[HH:MM:SS] emoji context | details"

## Stream Handler
def stream_answer(user_text, chat_history, dev_mode):
    # Track state (summaries, raw_events, tool_rounds)
    # Iterate: agent.stream(...)
    # For each event:
    #   - Update tool_rounds tracker
    #   - Append summary
    #   - Extract partial response
    #   - Yield (text, logs, json)
    # Fallback: agent.invoke() if streaming fails

## Gradio App
def create_gradio_app():
    with gr.Blocks() as demo:
        # Components
        chat = gr.Chatbot(...)
        txt = gr.Textbox(...)
        logs_md = gr.Markdown(...)
        logs_json = gr.JSON(...)
        dev_mode = gr.Checkbox(...)

        # Event handlers
        def on_submit(history, user_text, dev_mode_flag):
            # Append user message
            # Stream agent response
            # Update history incrementally
            # Yield UI updates

        txt.submit(on_submit, inputs=[...], outputs=[...])

    return demo
```

**Design Decisions**:
- Pure presentation logic (no business rules)
- Generator-based streaming for responsiveness
- Progressive disclosure (accordion, dev mode)
- Coordinate masking for privacy
- Fallback invoke() for reliability

### main.py - Entry Point Module
```python
"""Purpose: Application bootstrap"""

from ui import create_gradio_app

if __name__ == "__main__":
    app = create_gradio_app()
    app.launch(server_name="127.0.0.1", share=False)
```

**Design Decisions**:
- Minimal entry point (9 lines)
- Direct import (no abstractions)
- Localhost-only (security)
- No command-line args (simplicity)

## Data Flow

### Request-Response Flow
```
1. User Input
   ├─> Gradio Textbox
   └─> HumanMessage(content=user_text)

2. Agent Stream
   ├─> agent.stream({"messages": [HumanMessage(...)]})
   │
   ├─> [before_model] pin_cities_and_adcodes
   │   ├─ Extract cities: "成都2天游" → ["成都"]
   │   ├─ Store: runtime.state["target_cities"] = {"成都"}
   │   └─ Inject: SystemMessage with constraints
   │
   ├─> [before_model] inject_budget_status
   │   ├─ Check: tool_rounds (0) < MAX_TOOL_ROUNDS (1)
   │   └─ No warning needed
   │
   ├─> [before_model] ensure_single_system_first
   │   └─ Normalize: [SystemMessage, HumanMessage]
   │
   ├─> Model Call (Qwen)
   │   ├─ Input: System prompt + user query
   │   ├─ Output: AIMessage with tool_calls
   │   └─ tool_calls: [searchPOI, getRoute, getWeather]
   │
   ├─> [wrap_tool_call] track_tool_budget
   │   ├─ Detect batch: call_id prefix
   │   ├─ Increment: tool_rounds = 1
   │   └─ Allow: 1 <= MAX_TOOL_ROUNDS
   │
   ├─> [wrap_tool_call] enforce_city_on_tools
   │   ├─ Override: params["city"] = "成都"
   │   ├─ Override: params["cityd"] = "成都"
   │   └─ Clear: params["adcode"] = ""
   │
   ├─> Tool Execution (Amap MCP)
   │   ├─ searchPOI(city="成都", keyword="美食")
   │   ├─ getRoute(city="成都", origin="...", destination="...")
   │   └─ getWeather(city="成都")
   │   └─> ToolMessage results
   │
   ├─> [wrap_model_call] pin_query_from_messages
   │   └─ Backup: runtime.state["__original_input__"] = "成都2天游"
   │
   ├─> [wrap_model_call] cost_guard
   │   └─ Enforce: max_output_tokens = 1200
   │
   ├─> Model Call (Qwen)
   │   ├─ Input: System + user + AIMessage + ToolMessage
   │   └─ Output: AIMessage(content="规划建议...")
   │
   ├─> [after_model] fix_tool_calls_in_aimessage
   │   └─ Check: Tool names valid (no concatenation)
   │
   ├─> [after_model] strip_unasked_cities
   │   ├─ Extract: cities from output
   │   ├─ Compare: mentioned vs. target_cities
   │   └─ No mismatch (only "成都" mentioned)
   │
   └─> Final Response: AIMessage with recommendations

3. UI Update
   ├─> stream_answer yields (text, logs, json)
   ├─> Gradio updates chat + logs incrementally
   └─> User sees streaming response
```

### State Management Flow
```
┌─────────────────────────────────────────────────────────┐
│                  Runtime State (Dict)                    │
├─────────────────────────────────────────────────────────┤
│  target_cities: Set[str]                                │
│    - Set by: pin_cities_and_adcodes                     │
│    - Read by: enforce_city_on_tools, strip_unasked      │
│                                                          │
│  tool_rounds: int                                       │
│    - Incremented by: track_tool_budget                  │
│    - Read by: inject_budget_status, track_tool_budget   │
│                                                          │
│  _tools_in_round: Set[str]                              │
│    - Managed by: track_tool_budget                      │
│    - Purpose: Track parallel calls in batch             │
│                                                          │
│  _last_batch_prefix: str | None                         │
│    - Managed by: track_tool_budget                      │
│    - Purpose: Detect new batches                        │
│                                                          │
│  __rewrite_done__: bool                                 │
│    - Set by: strip_unasked_cities                       │
│    - Purpose: Prevent duplicate corrections             │
│                                                          │
│  __original_input__: str                                │
│    - Set by: pin_cities_and_adcodes, pin_query          │
│    - Purpose: Backup user query                         │
└─────────────────────────────────────────────────────────┘

State Lifecycle:
1. Initialize: Empty dict at agent start
2. Populate: before_model middlewares
3. Read/Write: wrap_* middlewares
4. Cleanup: Cleared on next conversation round
5. Scope: Per agent execution (not persistent)
```

## Middleware Architecture

### Execution Order
```
Agent Invocation
    │
    ▼
┌─────────────────────────────────────────────┐
│ 1. pin_cities_and_adcodes (@before_model)   │
│    - Extract cities from user input         │
│    - Store in runtime.state                 │
│    - Inject system prompt                   │
└─────────────────┬───────────────────────────┘
                  │
┌─────────────────▼───────────────────────────┐
│ 2. inject_budget_status (@before_model)     │
│    - Check tool_rounds vs. MAX_TOOL_ROUNDS  │
│    - Add budget warning if needed           │
└─────────────────┬───────────────────────────┘
                  │
┌─────────────────▼───────────────────────────┐
│ 3. ensure_single_system_first               │
│    - Deduplicate SystemMessage              │
│    - Ensure first position                  │
└─────────────────┬───────────────────────────┘
                  │
                  ▼
            [Model Call #1]
                  │
                  ▼
┌─────────────────────────────────────────────┐
│ 4. track_tool_budget (@wrap_tool_call)      │
│    - Detect batch via call ID               │
│    - Increment rounds on new batch          │
│    - Block if over budget                   │
└─────────────────┬───────────────────────────┘
                  │
┌─────────────────▼───────────────────────────┐
│ 5. enforce_city_on_tools (@wrap_tool_call)  │
│    - Override city/cityd parameters         │
│    - Clear adcode                           │
└─────────────────┬───────────────────────────┘
                  │
                  ▼
            [Tool Execution]
                  │
                  ▼
┌─────────────────────────────────────────────┐
│ 6. pin_query_from_messages                  │
│    (@wrap_model_call)                       │
│    - Backup user query to runtime.state     │
└─────────────────┬───────────────────────────┘
                  │
┌─────────────────▼───────────────────────────┐
│ 7. cost_guard (@wrap_model_call)            │
│    - Enforce max_output_tokens              │
│    - Ensure system message first            │
└─────────────────┬───────────────────────────┘
                  │
                  ▼
            [Model Call #2]
                  │
                  ▼
┌─────────────────────────────────────────────┐
│ 8. fix_tool_calls_in_aimessage              │
│    (@after_model)                           │
│    - Split concatenated tool names          │
└─────────────────┬───────────────────────────┘
                  │
┌─────────────────▼───────────────────────────┐
│ 9. strip_unasked_cities (@after_model)      │
│    - Validate output cities                 │
│    - Append correction if needed            │
└─────────────────┬───────────────────────────┘
                  │
                  ▼
            Final Response
```

### Middleware Communication
```
Middleware communicate via:

1. Runtime State (runtime.state)
   - Shared dictionary
   - Persistent across middleware calls
   - Cleared on new conversation round
   - Example: runtime.state["target_cities"]

2. Message Modification
   - before_model: Return {"messages": [...]}
   - after_model: Modify resp.result[...].content

3. Request Override
   - wrap_model_call: req.override(messages=...)
   - wrap_tool_call: req.override(tool_input=...)

4. Handler Delegation
   - Call handler(req) to continue pipeline
   - Return alternative value to short-circuit
   - Example: return ToolMessage(...) to block tool

Pattern:
┌───────────────────────────────────────────┐
│ Middleware A                              │
│  - Read: runtime.state["target_cities"]   │
│  - Modify: SystemMessage content          │
│  - Write: runtime.state["processed"] = T  │
└────────────────┬──────────────────────────┘
                 │
                 ▼ runtime.state shared
┌────────────────────────────────────────────┐
│ Middleware B                               │
│  - Read: runtime.state["processed"]        │
│  - Conditional: if processed...            │
│  - Action: override(tool_input=...)        │
└────────────────────────────────────────────┘
```

## Async/Sync Integration

### Event Loop Architecture
```
┌──────────────────────────────────────────────────────┐
│                   Main Thread                         │
│  ┌────────────────────────────────────────────┐      │
│  │  LangChain Agent (Sync)                    │      │
│  │    │                                        │      │
│  │    ├─> Tool Call (Sync Interface)          │      │
│  │    │     │                                  │      │
│  │    │     └─> wrap_async_tool_to_sync()     │      │
│  │    │           │                            │      │
│  │    │           └─> _run_coroutine_sync()   │      │
│  │    │                 │                      │      │
│  │    │                 ├─ Try: threadsafe     │      │
│  │    │                 │                      │      │
│  └────┼─────────────────┼──────────────────────┘      │
│       │                 │                             │
│       │                 ├──────────────┐              │
│       │                 │              │              │
│       │                 │              ▼              │
│       │                 │   ┌──────────────────────┐ │
│       │                 │   │  Daemon Thread       │ │
│       │                 │   │  "AsyncToolLoop"     │ │
│       │                 │   │                      │ │
│       │                 │   │  ┌────────────────┐ │ │
│       │                 └──────>│  Event Loop    │ │ │
│       │                     │  │  run_forever() │ │ │
│       │                     │  └────────┬───────┘ │ │
│       │                     │           │         │ │
│       │                     │           ▼         │ │
│       │                     │  ┌────────────────┐ │ │
│       │                     │  │ Coroutine      │ │ │
│       │                     │  │ Execution      │ │ │
│       │                     │  └────────┬───────┘ │ │
│       │                     └───────────┼─────────┘ │
│       │                                 │           │
│       │◄────────────────────────────────┘           │
│       │         Future.result()                     │
│       │                                              │
│       │         Fallback: anyio.run()                │
│       │                 │                            │
│       └─────────────────┼────────────────────────────┘
│                         │
│                         ▼
│              ┌──────────────────────┐
│              │  MCP Server (Amap)   │
│              │  SSE Transport       │
│              └──────────────────────┘
└──────────────────────────────────────────────────────┘
```

### Sync Wrapper Implementation
```python
# Strategy: Persistent Loop + Fallback

# Global state
_ASYNC_LOOP: asyncio.AbstractEventLoop | None = None
_ASYNC_LOOP_THREAD: threading.Thread | None = None
_ASYNC_LOOP_LOCK = threading.Lock()

# 1. Ensure event loop exists (thread-safe)
def _ensure_async_loop():
    global _ASYNC_LOOP, _ASYNC_LOOP_THREAD

    # Fast path: Loop already running
    if _ASYNC_LOOP and _ASYNC_LOOP.is_running():
        return _ASYNC_LOOP

    # Slow path: Create loop (with lock)
    with _ASYNC_LOOP_LOCK:
        # Double-check
        if _ASYNC_LOOP and _ASYNC_LOOP.is_running():
            return _ASYNC_LOOP

        try:
            loop = asyncio.new_event_loop()

            # Daemon thread runner
            def _runner(lp):
                asyncio.set_event_loop(lp)
                lp.run_forever()

            thread = threading.Thread(
                target=_runner,
                args=(loop,),
                daemon=True,
                name="AsyncToolLoop"
            )
            thread.start()

            _ASYNC_LOOP = loop
            _ASYNC_LOOP_THREAD = thread
            return loop

        except Exception as e:
            logger.warning("Loop creation failed: %s", e)
            return None

# 2. Execute coroutine synchronously
def _run_coroutine_sync(coro_func, *args, **kwargs):
    loop = _ensure_async_loop()

    # Strategy 1: Persistent loop (preferred)
    if loop:
        try:
            fut = asyncio.run_coroutine_threadsafe(
                coro_func(*args, **kwargs),
                loop
            )
            return fut.result(timeout=Config.ASYNC_TOOL_TIMEOUT)
        except Exception as e:
            logger.warning("Execution failed: %s", e)

    # Strategy 2: One-off execution (fallback)
    async def _runner():
        return await coro_func(*args, **kwargs)

    return anyio.run(_runner)
```

**Design Rationale**:
- **Persistent loop**: Avoid overhead of creating loop per call
- **Thread-safe**: Lock prevents race conditions
- **Graceful fallback**: anyio.run() if loop creation fails
- **Timeout**: 10 seconds prevents hanging
- **Daemon thread**: Exits with main program

## Error Handling Strategy

### Error Handling Tiers
```
┌──────────────────────────────────────────────────────┐
│ Tier 1: Fail-Fast (Critical Errors)                  │
│  - API key missing                                   │
│  - MCP URL not configured                            │
│  - Agent creation failure                            │
│                                                       │
│  Strategy: raise RuntimeError, stop execution        │
│  Example: if not DASHSCOPE_API_KEY: raise ...        │
└──────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────┐
│ Tier 2: Graceful Degradation (Recoverable Errors)    │
│  - Event loop creation failure                       │
│  - Tool execution timeout                            │
│  - Streaming failure                                 │
│                                                       │
│  Strategy: Log warning, use fallback, continue       │
│  Example:                                            │
│    try:                                              │
│        loop = asyncio.new_event_loop()               │
│    except Exception as e:                            │
│        logger.warning("Fallback to anyio: %s", e)    │
│        return anyio.run(...)                         │
└──────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────┐
│ Tier 3: Silent Failure (Non-Critical Enhancements)   │
│  - Warmup call failure                               │
│  - Debug info setting failure                        │
│  - Coordinate masking failure                        │
│                                                       │
│  Strategy: Try-except-pass, log at DEBUG level       │
│  Example:                                            │
│    try:                                              │
│        runtime.state["debug_info"] = ...             │
│    except Exception:                                 │
│        pass  # Non-critical                          │
└──────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────┐
│ Tier 4: User-Facing Errors (Business Logic Blocks)   │
│  - Tool budget exceeded                              │
│  - Unspecified city detected                         │
│                                                       │
│  Strategy: Return error message to LLM, continue     │
│  Example:                                            │
│    return ToolMessage(                               │
│        content='{"error":"Budget exceeded"}',        │
│        tool_call_id=call_id                          │
│    )                                                 │
└──────────────────────────────────────────────────────┘
```

### Logging Strategy
```python
# Module-level logger
logger = logging.getLogger(__name__)

# Logging Levels by Context

## INFO: Normal operations
logger.info("[Agent] Created with %d tools", len(tools))
logger.info("[Budget] Round %d/%d started", current, max)

## WARNING: Recoverable errors, fallbacks
logger.warning("[AsyncLoop] Failed, fallback: %s", e)
logger.warning("[FixAIMsg] Cannot fix tool: '%s'", name)

## DEBUG: Detailed diagnostics (disabled by default)
logger.debug("[Warmup] Tool warmup failed: %s", e)
logger.debug("[State] Runtime state: %s", runtime.state)

# Format: [Context] Message with %s placeholders
# Context prefixes: [Agent], [Budget], [AsyncLoop], [FixAIMsg], etc.
# Emoji optional (UI layer only)
```

### Timeout Handling
```python
# Global timeout constant
class Config:
    ASYNC_TOOL_TIMEOUT: int = 10  # seconds

# Applied in async wrapper
def _run_coroutine_sync(coro_func, *args, **kwargs):
    fut = asyncio.run_coroutine_threadsafe(coro_func(...), loop)
    return fut.result(timeout=Config.ASYNC_TOOL_TIMEOUT)
    #                 ^^^^^^^^ Raises TimeoutError after 10s

# Caught and logged
try:
    result = _run_coroutine_sync(...)
except TimeoutError:
    logger.warning("Tool timeout after %ds", Config.ASYNC_TOOL_TIMEOUT)
    # Fallback to anyio.run() or return error
```

---

*Version: 1.0.0 | Last Updated: 2025-12-19 | Type: Architecture Documentation*
