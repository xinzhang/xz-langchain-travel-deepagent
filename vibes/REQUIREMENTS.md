# Technical Requirements - LangChain Travel Agent

Comprehensive technical specifications for recreating the LangChain Travel Agent application.

## Executive Summary

A web-based travel planning agent that uses LangChain 1.0 framework to orchestrate conversations with Alibaba's Qwen LLM and integrates with Amap (高德地图) geospatial services via Model Context Protocol (MCP). The system enforces strict city constraints and tool usage budgets through a middleware architecture.

## Functional Requirements

### FR1: Travel Planning Conversation
**Priority**: Critical
**Description**: Enable natural language travel planning conversations
- Accept user queries in Chinese about travel planning
- Support multi-turn conversations with context retention
- Stream responses in real-time for better UX
- Extract intent and parameters from unstructured text

**Acceptance Criteria**:
- User can input: "规划成都2天美食+人文轻松路线"
- System extracts: city=成都, duration=2天, themes=[美食, 人文]
- Response includes POI suggestions, routes, weather info
- Streaming updates appear within 200ms of first token

### FR2: City Constraint Enforcement
**Priority**: Critical
**Description**: Restrict all information to user-specified cities
- Extract city names from user input via regex
- Prevent LLM from hallucinating information about unspecified cities
- Override tool parameters to match detected city
- Validate output doesn't mention other cities

**Acceptance Criteria**:
- Input "杭州一日游" → All tools use city="杭州"
- Output mentioning "成都" triggers auto-correction
- Support 30+ major Chinese cities (北京, 上海, 杭州, etc.)
- Adcode parameters cleared to prevent conflicts

### FR3: Parallel Tool Calling
**Priority**: High
**Description**: Execute multiple MCP tools concurrently
- Call searchPOI + getRoute + getWeather in single round
- Detect batch calls via call ID prefix matching
- Reduce conversation rounds from 3+ to 1
- Handle tool call concatenation edge cases

**Acceptance Criteria**:
- Single round completes: POI search, route planning, weather query
- Batch detection works for call IDs with "_split_" markers
- Tool results return within 10 seconds (timeout)
- Concatenated tool names auto-split: "searchPOIgetRoute" → ["searchPOI", "getRoute"]

### FR4: Tool Budget Control
**Priority**: High
**Description**: Limit tool invocations to prevent infinite loops
- Track tool call rounds (default max: 1 round)
- Count parallel calls in same batch as single round
- Block excess tool calls with error message
- Enforce via middleware, not model instructions alone

**Acceptance Criteria**:
- Round counter increments only on new batch prefix
- After MAX_TOOL_ROUNDS, tools return budget error
- LLM receives error and responds without more tools
- Configurable via Config.MAX_TOOL_ROUNDS

### FR5: Web Interface with Logging
**Priority**: High
**Description**: Provide Gradio-based chat interface with transparency
- Chat window with streaming responses
- Summary log (timestamps, tool calls, city parsing)
- Developer mode: raw JSON event stream
- Clear conversation button

**Acceptance Criteria**:
- Interface loads at http://127.0.0.1:7860
- Streaming shows incremental updates
- Logs display: "[12:34:56] 🔧 Tool searchPOI | city=杭州"
- Developer mode JSON includes full middleware state

### FR6: Deep Thinking Support
**Priority**: Medium
**Description**: Leverage Qwen model's reasoning capabilities
- Enable chain-of-thought reasoning via enable_thinking=True
- Strip thinking process from user-facing output
- Use for complex multi-step planning
- Configurable via Config.ENABLE_THINKING

**Acceptance Criteria**:
- Model generates internal reasoning steps
- User sees only final output, not thinking process
- Planning quality improves for complex queries
- No performance degradation (thinking happens in parallel)

## Non-Functional Requirements

### NFR1: Performance
**Requirement**: System responds within acceptable latency bounds

**Metrics**:
- First token (streaming): < 2 seconds
- Tool execution: < 10 seconds (timeout enforced)
- Full response (3 tools): < 15 seconds
- UI responsiveness: No blocking operations

**Implementation**:
- Persistent async event loop for MCP tools
- Warmup call on app startup (weather tool)
- Gradio queue for concurrent requests
- Streaming over batch processing

### NFR2: Reliability
**Requirement**: Graceful degradation on failures

**Strategies**:
- Fallback: Persistent loop → anyio.run() on failure
- Timeout: 10 second default for all async tools
- Retry: Single retry on streaming failure (invoke fallback)
- Logging: All errors logged at WARNING level
- Validation: API keys checked at agent creation, not runtime

**Target Uptime**: 99% for single-user development use

### NFR3: Maintainability
**Requirement**: Code remains readable and modifiable

**Standards**:
- Flat module structure (6 files, no nested packages)
- Single responsibility per module (< 300 lines except middleware.py)
- Type hints on all public functions
- Comprehensive docstrings on complex logic
- Middleware separation by execution phase

**Code Metrics**:
- Cyclomatic complexity: < 10 per function
- Module coupling: Minimal (config → tools → middleware → agent → ui)
- Test coverage target: 80% (future)

### NFR4: Security
**Requirement**: Protect sensitive data and prevent abuse

**Measures**:
- API keys from environment variables only
- .env file gitignored
- Coordinate masking in logs (3 decimal places)
- No SQL injection risk (no database)
- Input validation via regex allowlist

**Threat Model**: Single-user trusted environment (no auth required)

### NFR5: Usability
**Requirement**: Intuitive interface for non-technical users

**Design Principles**:
- Minimal UI: Chat + logs accordion
- Progressive disclosure: Developer mode hidden by default
- Clear feedback: Emoji + timestamps in logs
- Error messages: Chinese, user-friendly
- No configuration required (uses .env)

**Target Users**: Travel planners, developers, demo audiences

### NFR6: Scalability
**Requirement**: Handle expected load patterns

**Current Scope**:
- Concurrent users: 1-5 (Gradio default concurrency)
- Conversations: Unlimited (stateless agent)
- Message history: In-memory (cleared on page refresh)
- Tool calls: Rate-limited by API provider

**Future Considerations**:
- Add conversation persistence (database)
- Implement user authentication
- Deploy behind reverse proxy (nginx)
- Add request rate limiting

## System Requirements

### Hardware Requirements
**Development Environment**:
- CPU: 2+ cores (for async event loop thread)
- RAM: 4GB minimum, 8GB recommended
- Storage: 500MB (Python + dependencies)
- Network: Stable internet (API access to DashScope, MCP)

**Production Environment** (future):
- CPU: 4+ cores (concurrent users)
- RAM: 8GB minimum
- Storage: 1GB
- Network: Low latency to API providers (< 100ms)

### Software Requirements
**Operating System**:
- Linux (Ubuntu 20.04+, Debian 11+)
- macOS (11.0+)
- Windows (10+, with WSL2 recommended)

**Python**:
- Version: 3.9, 3.10, 3.11, 3.12
- Package manager: pip 21.0+
- Virtual environment: venv or conda recommended

**Browser** (for Gradio UI):
- Chrome 90+
- Firefox 88+
- Safari 14+
- Edge 90+

### Dependency Requirements

#### Core Frameworks
```
langchain>=1.0.0,<2.0.0
  - Purpose: Agent orchestration, middleware system
  - License: MIT
  - Breaking changes: Monitor 1.x releases

langchain-community>=0.3.0,<1.0.0
  - Purpose: ChatTongyi integration
  - License: MIT
  - Note: Separate from langchain core

langchain-mcp-adapters>=0.0.8
  - Purpose: MCP client integration
  - License: MIT
  - Status: Early version, may have breaking changes
```

#### LLM Integration
```
dashscope>=1.14.0,<2.0.0
  - Purpose: Qwen model API client
  - License: Apache 2.0
  - Provider: Alibaba Cloud
  - Models: qwen-turbo-latest, qwen-plus
```

#### UI Framework
```
gradio>=4.1.0
  - Purpose: Web interface with streaming
  - License: Apache 2.0
  - Features: Chat, JSON display, streaming
```

#### Utilities
```
python-dotenv>=1.0.0
  - Purpose: Environment variable loading
  - License: BSD-3-Clause

anyio>=4.0.0
  - Purpose: Cross-platform async runtime
  - License: MIT
  - Fallback for MCP async tools
```

## API Requirements

### Alibaba DashScope API
**Purpose**: Qwen LLM access
**Authentication**: API key (DASHSCOPE_API_KEY)
**Endpoint**: https://dashscope.aliyuncs.com/compatible-mode/v1
**Rate Limits**: Depends on account tier
**Pricing**: Pay-per-token (check Alibaba pricing)

**Required API Key Permissions**:
- Model access: qwen-turbo-latest
- Streaming support enabled
- Function calling enabled

**Configuration**:
```bash
DASHSCOPE_API_KEY=sk-xxxxxxxxxxxxxx
DASHSCOPE_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
```

### Amap MCP Server (via ModelScope)
**Purpose**: Geospatial tool access (POI, routes, weather)
**Authentication**: MCP URL with embedded token
**Transport**: SSE (Server-Sent Events)
**Endpoint**: https://mcp.api-inference.modelscope.net/{token}/sse

**Setup Process**:
1. Visit ModelScope MCP Hub
2. Find "amap-maps" server
3. Configure with Amap API key
4. Obtain SSE URL with embedded token
5. Set AMAP_MCP_URL environment variable

**Available Tools**:
- searchPOI: Find points of interest
  - Inputs: city (string), keyword (string)
  - Outputs: POI list with names, addresses, coordinates

- getRoute: Plan routes between points
  - Inputs: origin (lat,lng), destination (lat,lng), city (string)
  - Outputs: Route segments, distance, duration

- getWeather: Query weather conditions
  - Inputs: city (string)
  - Outputs: Temperature, conditions, forecast

**Rate Limits**: Depends on Amap API tier
**Timeout**: 10 seconds per tool call (configurable)

## Data Requirements

### Input Data
**User Queries**:
- Language: Chinese (simplified)
- Format: Plain text, conversational
- Length: 10-500 characters
- Encoding: UTF-8

**Environment Variables**:
- DASHSCOPE_API_KEY: 40-50 character API key
- AMAP_MCP_URL: Full HTTPS URL with token
- Format: .env file (KEY=value)

### Output Data
**Chat Responses**:
- Language: Chinese
- Format: Markdown-compatible text
- Length: 100-1200 tokens (configurable)
- Includes: POI names, routes, weather, recommendations

**Logs**:
- Summary format: [HH:MM:SS] emoji context | details
- JSON format: Full event stream with middleware state
- Retention: Session-only (cleared on refresh)

### State Data
**Runtime State** (in-memory):
- target_cities: Set[str]
- tool_rounds: int
- _tools_in_round: Set[str]
- _last_batch_prefix: str | None
- __rewrite_done__: bool
- __original_input__: str

**Session State** (Gradio):
- Chat history: List of user/assistant message dicts
- Developer mode flag: bool
- No persistent storage

## Integration Requirements

### MCP Integration
**Protocol**: Model Context Protocol
**Transport**: SSE (Server-Sent Events)
**Adapter**: langchain-mcp-adapters 0.0.8+

**Integration Points**:
1. Client initialization: MultiServerMCPClient with SSE config
2. Tool loading: async client.get_tools() → sync wrappers
3. Tool execution: async tool.ainvoke() via event loop
4. Error handling: Timeout, fallback, logging

**Configuration**:
```python
client = MultiServerMCPClient({
    "amap-maps": {
        "transport": "sse",
        "url": AMAP_MCP_URL,
    }
})
```

### LangChain Integration
**Framework**: LangChain 1.0+
**Agent Type**: create_agent with middleware
**Model Binding**: bind_tools() for function calling

**Middleware Phases**:
1. before_model: State modification pre-LLM
2. wrap_model_call: Request/response interception
3. wrap_tool_call: Tool execution control
4. after_model: Response post-processing

**Execution Modes**:
- agent.stream(): Generator-based streaming
- agent.invoke(): Batch execution (fallback)
- Recursion limit: 40 (prevents infinite loops)

### Gradio Integration
**Framework**: Gradio 4.1+
**Interface Type**: Blocks (custom layout)
**Deployment**: Local server (127.0.0.1:7860)

**Components**:
- Chatbot: Streaming message display
- Textbox: User input
- Markdown: Summary logs
- JSON: Developer mode raw events
- Checkbox: Developer mode toggle
- Button: Clear conversation

**Event Handling**:
- txt.submit(): Trigger agent stream
- clear_btn.click(): Reset state
- Queue: Enabled for streaming support
- Concurrency: Default limit ("default")

## Environment Configuration

### Development Environment
```bash
# .env file
DASHSCOPE_API_KEY=sk-your-key-here
DASHSCOPE_BASE_URL=https://dashscope.aliyuncs.com/compatible-mode/v1
AMAP_MCP_URL=https://mcp.api-inference.modelscope.net/your-token/sse
```

### Configuration Constants
```python
# config.py
class Config:
    MAX_TOOL_ROUNDS: int = 1
    MAX_OUTPUT_TOKENS: int = 1200
    ENABLE_THINKING: bool = True
    INCREMENTAL_OUTPUT: bool = True
    ASYNC_TOOL_TIMEOUT: int = 10
    CITY_INDICATORS = {
        "成都": ["杭州", "西湖", "330100", ...],
        "杭州": ["成都", "510100", ...],
        "北京": ["杭州", "330100", ...],
    }
```

### Model Configuration
```python
# agent.py
qwen = ChatTongyi(
    dashscope_api_key=DASHSCOPE_API_KEY,
    model="qwen-turbo-latest",
    streaming=True,
    model_kwargs={
        "enable_thinking": True,
        "incremental_output": True,
        "temperature": 0.7,
        "top_p": 0.8,
        "max_output_tokens": 1200,
    }
)
```

## Constraints and Limitations

### Technical Constraints
1. **Python Version**: Requires 3.9+ for modern type hints (str | None)
2. **Network Dependency**: Cannot run offline (requires API access)
3. **Concurrency**: Limited by Gradio default (recommended 1-5 users)
4. **Memory**: Full conversation history kept in memory (no pagination)
5. **MCP Version**: Early adapter version (0.0.8), API may change

### Business Constraints
1. **API Costs**: Qwen API charges per token, monitor usage
2. **Rate Limits**: Depends on DashScope account tier
3. **City Coverage**: Limited to 30+ predefined Chinese cities
4. **Language**: Chinese-only for user interactions
5. **Tool Budget**: Hard limit prevents complex multi-step planning

### Known Limitations
1. **Tool Concatenation Bug**: Model occasionally merges tool names, requires middleware fix
2. **No Persistence**: Conversation history lost on refresh
3. **No Authentication**: Single-user deployment only
4. **No Mobile Optimization**: Gradio interface desktop-first
5. **No Offline Mode**: Requires internet for all operations

## Success Metrics

### Technical Metrics
- **Response Time**: 95th percentile < 15 seconds
- **Tool Success Rate**: > 95% (excluding budget blocks)
- **City Constraint Accuracy**: 100% (no unspecified cities in output)
- **Stream Completion Rate**: > 99% (fallback to invoke)
- **Error Rate**: < 5% (logged warnings acceptable)

### Quality Metrics
- **Relevance**: POI suggestions match user intent (manual evaluation)
- **Completeness**: Response includes POI + route + weather when requested
- **Accuracy**: Tool results match Amap API data
- **Coherence**: Multi-turn conversation maintains context

### User Experience Metrics
- **Time to First Token**: < 2 seconds
- **Perceived Responsiveness**: Streaming updates feel real-time
- **Log Clarity**: Developers understand process flow from logs
- **Error Recovery**: Graceful fallback on failures (no crashes)

## Compliance and Legal

### Data Privacy
- No user data persistence (privacy by design)
- No third-party analytics
- API keys in environment variables (not committed)
- Coordinate masking in logs (optional privacy measure)

### Licensing
- **Application Code**: No license specified (private project)
- **Dependencies**: MIT, Apache 2.0, BSD-3-Clause (permissive)
- **LLM API**: Subject to Alibaba Cloud terms of service
- **Amap API**: Subject to Amap developer agreement

### Usage Restrictions
- Not for production use without authentication
- Respect API rate limits and terms
- No commercial use without proper licensing
- Educational/demo purposes only

---

*Version: 1.0.0 | Last Updated: 2025-12-19 | Status: Development*
