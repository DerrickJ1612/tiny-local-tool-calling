# Embedding-Based Tool Calling System

This directory contains a novel tool calling system that uses **semantic embeddings** and **cosine similarity** for intelligent tool selection, integrated with local LLM inference via Ollama.

## Overview

Traditional tool calling relies on keyword matching or hardcoded patterns. This system uses **semantic understanding** to match user intent with available tools, combined with local LLM inference for a complete solution.

### Key Features

- **🧠 Semantic Tool Selection**: Uses embeddinggemma-300m to match queries to tools by meaning, not keywords
- **⚡ Local LLM Integration**: Runs entirely locally with Ollama (no API keys required)
- **🔧 Modular Architecture**: Separate tool registry for easy extension
- **🎯 Intelligent Matching**: Cosine similarity scoring with configurable threshold
- **📦 Lightweight Models**: Optimized for CPU inference with small models (0.5B-1.5B parameters)

## How It Works

```
User Query → Embedding Model → Cosine Similarity → Tool Selection → LLM Processing → Response
```

1. **Encode** user query and tool descriptions into vectors
2. **Compare** using cosine similarity to find best match
3. **Select** tool if similarity exceeds threshold
4. **Extract** parameters using local LLM
5. **Execute** the selected tool
6. **Format** response with natural language

## Directory Structure

```
local_tool/
├── embedding_tool_selector.py          # Core tool selection logic
├── tool_registry.py                    # Tool definitions and implementations
├── ollama_tool_calling.py              # Minimal example with Ollama + streaming
├── tool_calling_demo.py                # Standalone demo (no LLM)
├── TOOL_CALLING_README.md              # Detailed documentation
├── tools/                              # Optimization and testing utilities
│   ├── test_probabilities.py          # Probability-based selection demo
│   ├── find_optimal_threshold.py      # Threshold optimizer
│   └── find_optimal_config.py         # Temperature + threshold optimizer
└── README.md                           # This file
```

## Quick Start

### 1. Install Dependencies

```bash
# Core dependencies
pip install sentence-transformers numpy ollama

# Install Ollama from https://ollama.ai
```

### 2. Pull a Local Model

```bash
# Best choice: Ultra-lightweight, fast, no tool-calling interference
ollama pull qwen3:0.6b

# Alternative: Also excellent
ollama pull qwen2.5:0.5b

# Larger (not recommended for this system, but works)
ollama pull qwen2.5:1.5b
```

### 3. Run the Demo

```bash
python ollama_tool_calling.py
```

## Example Usage

```python
from embedding_tool_selector import EmbeddingToolSelector
from tool_registry import TOOLS
import ollama

# Initialize selector
selector = EmbeddingToolSelector(debug=True)

# Get tool descriptions
tool_descriptions = {
    name: tool["description"]
    for name, tool in TOOLS.items()
}

# Select tool based on query
query = "What's 25 multiplied by 17?"
selected_tool = selector.select_tool(query, tool_descriptions)

print(f"Selected: {selected_tool}")  # Output: "calculate"

# Execute tool
tool_function = TOOLS[selected_tool]["function"]
result = tool_function(expression="25 * 17")
print(result)  # {"success": True, "result": 425, "expression": "25 * 17"}
```

## Available Tools

The system comes with 7 pre-built tools (mix of real and mock implementations):

| Tool | Type | Description |
|------|------|-------------|
| `calculate` | ✅ Real | Mathematical expression evaluation |
| `get_current_time` | ✅ Real | Current date/time retrieval |
| `get_weather` | 🔧 Mock | Weather information (integrate with API) |
| `search_web` | 🔧 Mock | Web search (integrate with API) |
| `send_email` | 🔧 Mock | Email sending (integrate with SMTP) |
| `get_stock_price` | 🔧 Mock | Stock prices (integrate with API) |
| `translate_text` | 🔧 Mock | Text translation (integrate with API) |

Mock tools include integration notes for real APIs.

## Adding Custom Tools

Edit `tool_registry.py`:

```python
def my_custom_tool(param1: str) -> dict:
    """Your implementation"""
    return {"result": "success"}

# Add to TOOLS dictionary
TOOLS["my_custom_tool"] = {
    "description": "Clear description for semantic matching",
    "function": my_custom_tool,
    "parameters": ["param1"]
}
```

The system automatically picks up new tools!

## Architecture Components

### 1. **embedding_tool_selector.py**
Core tool selection using:
- `SentenceTransformer` for embeddings
- Cosine similarity calculation
- Configurable threshold matching

### 2. **tool_registry.py**
Centralized tool management:
- Tool implementations (functions)
- Tool metadata (descriptions, parameters)
- Helper functions for tool access

### 3. **ollama_tool_calling.py**
Minimal example with complete integration:
- Tool selection via embeddings
- Argument extraction via LLM
- Tool execution
- Response formatting via LLM
- Streaming support

## Why This Approach?

### Traditional Tool Calling
```python
if "weather" in query or "temperature" in query:
    use_weather_tool()
elif "calculate" in query or "math" in query:
    use_calculator()
```
❌ Brittle keyword matching
❌ Doesn't understand intent
❌ Requires manual patterns for each tool

### Embedding-Based Tool Calling
```python
query_vector = embed("What's it like outside?")
weather_vector = embed("Get weather for a location")
similarity = cosine(query_vector, weather_vector)  # 0.87 ✓
```
✅ Understands semantic meaning
✅ Works with natural language variations
✅ No manual patterns needed

## Model Recommendations

### ✅ Recommended: Qwen Models (Smaller is Better!)

**Best to Good:**
1. **qwen3:0.6b** ⭐ - Optimal! Smallest, fastest, no tool-calling interference
2. **qwen2.5:0.5b** - Also excellent, very lightweight
3. **qwen2.5:1.5b** - Larger but still safe (slower, overkill for this use case)

**Why smaller models?**
- Your **embedding model** does the intelligent tool selection
- The LLM only needs to: extract parameters + format responses (simple tasks)
- Smaller = Faster inference, less memory, less likely to interfere with your embedding-based logic
- At 0.5-0.6B size, models lack sophisticated tool-calling training that could conflict

### ❌ Avoid These Models
- **Llama 3.x** - Has native tool calling that may conflict
- **Phi-3.5** - Explicitly designed for function calling
- **Command-R** - Finetuned for tool use

## Configuration

```python
selector = EmbeddingToolSelector(
    embedding_model_name="google/embeddinggemma-300m",
    similarity_threshold=0.4,  # Adjust based on needs
    debug=True
)
```

**Threshold tuning:**
- **0.2-0.3**: More permissive (may select wrong tool)
- **0.4-0.5**: Recommended (good balance)
- **0.6-0.7**: Very strict (may miss valid matches)

## Performance

- **Embedding generation**: ~50-100ms per query (first time)
- **Tool selection**: ~10-20ms (comparing N tools)
- **LLM inference**: Depends on model size and hardware
- **Total latency**: Typically <500ms on CPU for small models

## Documentation

See [TOOL_CALLING_README.md](TOOL_CALLING_README.md) for:
- Detailed architecture explanation
- Complete code examples
- Integration guides
- API reference
- Troubleshooting

## Original Implementation

The original `openai_api_adapter.py` integrates this tool calling approach with:
- FastAPI server
- OpenAI-compatible API endpoints
- ONNX Runtime inference (Gemma models on Qualcomm NPU)
- Full request/response handling

## License

This is a demonstration/educational implementation showcasing embedding-based tool calling with local LLMs.
