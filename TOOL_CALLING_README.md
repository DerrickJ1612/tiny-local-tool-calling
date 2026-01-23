# Embedding-Based Tool Calling System

This directory contains a standalone demonstration of an intelligent tool calling system that uses **semantic embeddings** and **cosine similarity** to automatically select the most appropriate tool based on user queries.

## Overview

Traditional tool calling systems rely on:
- Hardcoded keywords
- Pattern matching
- Manual routing logic

This system uses **semantic understanding** via embeddings to intelligently match user intent to available tools.

## How It Works

### 1. **Embedding Generation**
- Uses Google's `embeddinggemma-300m` model (via SentenceTransformers)
- Converts text (user queries and tool descriptions) into dense vector representations
- Similar meanings result in similar vectors

### 2. **Cosine Similarity Calculation**
```python
similarity = (A · B) / (||A|| * ||B||)
```
- Measures the angle between two vectors
- Returns values from -1 (opposite) to 1 (identical)
- Values closer to 1 indicate higher semantic similarity

### 3. **Tool Selection**
```
User Query → Embedding → Compare with all tool embeddings → Select best match (if above threshold)
```

## Architecture

### Files

1. **`embedding_tool_selector.py`** - Core tool selection logic
   - `EmbeddingToolSelector` class
   - Embedding generation
   - Cosine similarity calculation
   - Tool selection with threshold
   - Softmax probability calculation

2. **`tool_registry.py`** - Centralized tool management
   - Tool definitions and implementations
   - Real and mock tool examples
   - Integration notes for APIs

3. **`ollama_tool_calling.py`** - Minimal example
   - Complete workflow demonstration
   - Automatic argument extraction
   - Streaming support
   - LLM-powered response formatting

4. **`tool_calling_demo.py`** - Standalone demo
   - No LLM dependency
   - Manual argument specification
   - Educational example

## Key Components

### EmbeddingToolSelector

```python
selector = EmbeddingToolSelector(
    embedding_model_name="google/embeddinggemma-300m",
    similarity_threshold=0.4,
    debug=True
)

tools = {
    "get_weather": "Get the current weather for a specific location",
    "calculate": "Perform mathematical calculations"
}

selected = selector.select_tool("What's 5 + 7?", tools)
# Returns: "calculate"
```

### Tool Definition

```python
@dataclass
class ToolDefinition:
    name: str                    # Tool identifier
    description: str             # Semantic description for matching
    parameters: Dict[str, Any]   # Expected parameters
    function: Callable           # Actual implementation
```

### Tool Calling Flow

```
1. User Query: "What's the weather in Paris?"
   ↓
2. Encode query to vector: [0.23, -0.45, 0.67, ...]
   ↓
3. Encode each tool description to vector
   ↓
4. Calculate cosine similarity for each tool
   - get_weather: 0.78 ✓
   - search_web: 0.35
   - calculate: 0.12
   ↓
5. Select tool with highest score above threshold (0.4)
   → get_weather
   ↓
6. Execute with arguments: {"location": "Paris"}
   ↓
7. Return result
```

## Installation

### Core Dependencies

```bash
pip install sentence-transformers numpy
```

### For Local LLM Integration (Ollama)

1. **Install Ollama**: Download from [ollama.ai](https://ollama.ai)

2. **Pull a lightweight model**:
   ```bash
   # BEST: Ultra-lightweight, fastest, optimal for this system
   ollama pull qwen3:0.6b

   # Also excellent: Very small and fast
   ollama pull qwen2.5:0.5b

   # Larger option: Works but slower (not recommended)
   ollama pull qwen2.5:1.5b
   ```

3. **Install Ollama Python client**:
   ```bash
   pip install ollama
   ```

### Why Qwen Models for This System?

**Key Principle: Smaller is Better!**

The Qwen 0.5B-0.6B models are ideal because:
- ✅ **NOT finetuned for tool calling** - won't interfere with embedding-based selection
- ✅ **Ultra-lightweight** - Extremely fast inference on CPU (50-100ms)
- ✅ **Simple task focused** - Perfect for parameter extraction and response formatting
- ✅ **No conflicting behavior** - Too small to have learned complex tool-calling patterns
- ✅ **Your embedding model is the brain** - LLM is just a helper for simple tasks

**Why NOT larger models?**

Larger models (even 1.5B+) might:
- Try to "help" with their own tool-calling logic (conflicts with your embedding approach)
- Be slower (unnecessary for simple tasks)
- Have tool-calling training that interferes with your custom system

**Models to avoid:**
- ❌ **Llama 3.x** (3B+) - Has aggressive native tool calling
- ❌ **Phi-3.5** (3.8B) - Explicitly designed for function calling
- ❌ **Command-R** (7B+) - Heavily finetuned for tool use
- ❌ **Larger Qwen** (7B+) - Has tool-calling capabilities that may conflict

**Your architecture**: Embedding does selection (smart) → Tiny LLM does formatting (simple)

## Usage

### Basic Tool Selection

```python
from embedding_tool_selector import EmbeddingToolSelector

selector = EmbeddingToolSelector(debug=True)

tools = {
    "get_weather": "Get weather information for a location",
    "calculate": "Perform mathematical calculations",
}

result = selector.select_tool("What's the temperature today?", tools)
print(result)  # "get_weather"
```

### Complete System

```python
from tool_calling_demo import ToolCallingSystem, ToolDefinition

system = ToolCallingSystem(debug=True)

# Register a tool
system.register_tool(ToolDefinition(
    name="get_weather",
    description="Get current weather for a location",
    parameters={"location": "string"},
    function=my_weather_function
))

# Process a query
result = system.process_query(
    query="What's the weather in Tokyo?",
    arguments={"location": "Tokyo"}
)
```

### Run the Demo

```bash
python tool_calling_demo.py
```

Output:
```
================================================================================
COMPLETE TOOL CALLING SYSTEM DEMO
================================================================================
Registered tool: get_weather
Registered tool: search_web
...

================================================================================
TEST CASE 1
================================================================================
Query: 'What's the temperature in Paris?'
--------------------------------------------------------------------------------
Tool: get_weather                      | Score: 0.7234
Tool: search_web                       | Score: 0.3421
...

✓ Selected: get_weather (score: 0.7234)

Result:         {
  "success": true,
  "tool": "get_weather",
  "result": {"location": "Paris", "temperature": 22, ...}
}
```

### Using with Local LLM (Ollama)

#### Step 1: Start Ollama Model

```bash
# Run your chosen model (keeps it loaded in memory)
ollama run qwen3:0.6b
```

Keep this terminal open, or run in background. The model stays loaded and ready.

#### Step 2: Create Integration Script

See `ollama_tool_calling_demo.py` (example below) for a complete working implementation.

```python
from embedding_tool_selector import EmbeddingToolSelector
import ollama

# Initialize selector
selector = EmbeddingToolSelector(debug=True)

# Define tools
tools = {
    "calculate": "Perform mathematical calculations and arithmetic operations",
    "get_weather": "Get current weather information for a specific location",
    "search": "Search for information on the internet"
}

# User query
query = "What is 25 multiplied by 17?"

# Step 1: Select tool using embeddings
selected_tool = selector.select_tool(query, tools)
print(f"Selected tool: {selected_tool}")

# Step 2: Use Ollama to generate response or extract parameters
if selected_tool:
    response = ollama.chat(
        model="qwen3:0.6b",
        messages=[{
            "role": "user",
            "content": f"Tool selected: {selected_tool}\nUser query: {query}\nProvide the answer."
        }]
    )
    print(response['message']['content'])
```

#### Step 3: Run Real Tools

```python
# Define actual tool implementations
def calculate(expression: str) -> float:
    """Evaluate mathematical expression"""
    return eval(expression)  # In production, use safe evaluation

def get_weather(location: str) -> dict:
    """Get weather (mock or real API)"""
    # Could integrate with real weather API
    return {"location": location, "temp": 72, "condition": "sunny"}

# Execute based on selection
if selected_tool == "calculate":
    result = calculate("25 * 17")
    print(f"Result: {result}")
```

See the full working example in `ollama_tool_calling_demo.py`.

## Configuration

### Similarity Threshold
- **Default**: 0.4
- **Lower** (0.2-0.3): More permissive, may select less relevant tools
- **Higher** (0.5-0.7): More strict, may miss valid matches
- **Recommended**: 0.4-0.5 for general use

### Embedding Model
- **Default**: `google/embeddinggemma-300m`
- Alternatives:
  - `all-MiniLM-L6-v2` (smaller, faster)
  - `all-mpnet-base-v2` (larger, more accurate)

## Advantages

✓ **Semantic Understanding**: Matches intent, not just keywords
✓ **Flexible Queries**: Works with natural language variations
✓ **No Manual Rules**: No need to write pattern matching logic
✓ **Extensible**: Easy to add new tools without changing routing logic
✓ **Language Agnostic**: Can work across multiple languages with multilingual models

## Limitations

⚠ **Model Download**: First run downloads the embedding model (~300MB)
⚠ **Computation**: Requires embedding generation for each query
⚠ **Threshold Tuning**: May need adjustment based on use case
⚠ **Argument Extraction**: Demo uses manual arguments (could be enhanced with LLM)

## Complete Ollama Integration Example

### Architecture with Ollama

```
User Query
    ↓
[Embedding Model] ← Encodes query + tool descriptions
    ↓
[Cosine Similarity] ← Calculates similarity scores
    ↓
[Tool Selector] ← Selects best matching tool
    ↓
[Tool Execution] ← Runs the selected tool
    ↓
[Ollama LLM] ← Formats/explains the result (optional)
    ↓
Final Response
```

### Example: ollama_tool_calling_demo.py

Here's a complete working example integrating Ollama:

```python
"""
Complete Ollama + Embedding Tool Calling Demo
Run: python ollama_tool_calling_demo.py
"""

from embedding_tool_selector import EmbeddingToolSelector
import ollama
import datetime
import json

# ============================================================================
# Tool Implementations (Mock + Real)
# ============================================================================

def calculate(expression: str) -> dict:
    """Evaluate mathematical expression"""
    try:
        result = eval(expression)  # Use ast.literal_eval or safer eval in production
        return {"success": True, "result": result, "expression": expression}
    except Exception as e:
        return {"success": False, "error": str(e)}

def get_weather(location: str) -> dict:
    """Get weather (mock - replace with real API)"""
    # In production: requests.get(f"https://api.weather.com/{location}")
    import random
    return {
        "location": location,
        "temperature": random.randint(60, 85),
        "condition": random.choice(["sunny", "cloudy", "rainy"]),
        "humidity": random.randint(30, 80)
    }

def get_current_time(timezone: str = "UTC") -> dict:
    """Get current time"""
    return {
        "timezone": timezone,
        "time": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "timestamp": datetime.datetime.now().timestamp()
    }

def search_web(query: str) -> dict:
    """Search web (mock - replace with real API)"""
    # In production: integrate with DuckDuckGo, Google, etc.
    return {
        "query": query,
        "results": [
            {"title": f"Result 1 about {query}", "url": "https://example.com/1"},
            {"title": f"Result 2 about {query}", "url": "https://example.com/2"}
        ]
    }

# ============================================================================
# Tool Registry
# ============================================================================

TOOLS = {
    "calculate": {
        "description": "Perform mathematical calculations and solve arithmetic expressions",
        "function": calculate,
        "parameters": ["expression"]
    },
    "get_weather": {
        "description": "Get current weather information for a specific city or location",
        "function": get_weather,
        "parameters": ["location"]
    },
    "get_current_time": {
        "description": "Get the current time and date for a timezone",
        "function": get_current_time,
        "parameters": ["timezone"]
    },
    "search_web": {
        "description": "Search the internet for information on a topic",
        "function": search_web,
        "parameters": ["query"]
    }
}

# ============================================================================
# Main Tool Calling System
# ============================================================================

class OllamaToolCallingSystem:
    def __init__(self, model_name="qwen3:0.6b", threshold=0.4, debug=True):
        self.selector = EmbeddingToolSelector(similarity_threshold=threshold, debug=debug)
        self.model_name = model_name
        self.debug = debug
        self.tools = TOOLS

    def get_tool_descriptions(self):
        """Extract tool descriptions for embedding matching"""
        return {name: tool["description"] for name, tool in self.tools.items()}

    def extract_arguments_with_llm(self, query: str, tool_name: str) -> dict:
        """Use Ollama to extract tool arguments from natural language query"""
        tool_params = self.tools[tool_name]["parameters"]

        prompt = f"""Extract the parameters for the '{tool_name}' function from this user query.
The function needs these parameters: {', '.join(tool_params)}

User query: "{query}"

Respond ONLY with a JSON object containing the parameter values. Example: {{"param1": "value1"}}
"""

        response = ollama.chat(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": 0.1}  # Low temperature for structured output
        )

        try:
            # Extract JSON from response
            content = response['message']['content'].strip()
            # Try to find JSON in the response
            if '{' in content:
                json_start = content.find('{')
                json_end = content.rfind('}') + 1
                json_str = content[json_start:json_end]
                return json.loads(json_str)
            return {}
        except:
            return {}

    def format_response_with_llm(self, query: str, tool_name: str, tool_result: dict) -> str:
        """Use Ollama to format the tool result into a natural response"""
        prompt = f"""User asked: "{query}"

The '{tool_name}' tool returned: {json.dumps(tool_result)}

Provide a natural, conversational response to the user based on this result. Be concise."""

        response = ollama.chat(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}]
        )

        return response['message']['content']

    def process_query(self, query: str, manual_args: dict = None):
        """Process a complete user query with tool calling"""
        print(f"\n{'='*80}")
        print(f"Query: '{query}'")
        print(f"{'='*80}\n")

        # Step 1: Select tool using embeddings
        tool_descriptions = self.get_tool_descriptions()
        selected_tool = self.selector.select_tool(query, tool_descriptions)

        if not selected_tool:
            # No tool needed - just chat with LLM
            response = ollama.chat(
                model=self.model_name,
                messages=[{"role": "user", "content": query}]
            )
            return {
                "tool_used": None,
                "response": response['message']['content']
            }

        # Step 2: Extract arguments (use manual if provided, otherwise use LLM)
        if manual_args:
            arguments = manual_args
        else:
            arguments = self.extract_arguments_with_llm(query, selected_tool)

        print(f"Tool: {selected_tool}")
        print(f"Arguments: {arguments}\n")

        # Step 3: Execute tool
        tool_function = self.tools[selected_tool]["function"]
        tool_result = tool_function(**arguments)

        print(f"Tool Result: {json.dumps(tool_result, indent=2)}\n")

        # Step 4: Format response with LLM
        formatted_response = self.format_response_with_llm(query, selected_tool, tool_result)

        return {
            "tool_used": selected_tool,
            "arguments": arguments,
            "tool_result": tool_result,
            "response": formatted_response
        }

# ============================================================================
# Demo
# ============================================================================

def main():
    print("="*80)
    print("OLLAMA + EMBEDDING TOOL CALLING SYSTEM")
    print("="*80)
    print("\nMake sure Ollama is running: ollama run qwen3:0.6b\n")

    # Initialize system
    system = OllamaToolCallingSystem(model_name="qwen3:0.6b", debug=True)

    # Test cases
    test_cases = [
        {"query": "What's 156 + 234 * 5?", "args": {"expression": "156 + 234 * 5"}},
        {"query": "What's the weather like in Tokyo?", "args": {"location": "Tokyo"}},
        {"query": "What time is it?", "args": {"timezone": "UTC"}},
        {"query": "Search for information about machine learning", "args": {"query": "machine learning"}},
        {"query": "Tell me a joke", "args": None},  # No tool needed
    ]

    for test in test_cases:
        result = system.process_query(test["query"], test["args"])
        print(f"\nFinal Response: {result['response']}")
        print(f"\n{'='*80}\n")

if __name__ == "__main__":
    main()
```

### Running the Ollama Integration

1. **Start Ollama**:
   ```bash
   ollama run qwen3:0.6b
   ```

2. **Run the demo**:
   ```bash
   python ollama_tool_calling_demo.py
   ```

3. **Expected output**:
   ```
   ================================================================================
   OLLAMA + EMBEDDING TOOL CALLING SYSTEM
   ================================================================================

   Query: 'What's 156 + 234 * 5?'
   ================================================================================

   Tool: calculate                        | Score: 0.8234
   Tool: get_weather                      | Score: 0.2341
   ...

   ✓ Selected: calculate (score: 0.8234)

   Tool: calculate
   Arguments: {'expression': '156 + 234 * 5'}

   Tool Result: {
     "success": true,
     "result": 1326,
     "expression": "156 + 234 * 5"
   }

   Final Response: The answer is 1,326. This is calculated as 234 multiplied by 5
   (which equals 1,170) plus 156.
   ```

## Integration with Original System

The original `openai_api_adapter.py` integrates this tool calling approach with:
- FastAPI server
- OpenAI-compatible API endpoints
- Local LLM inference (Gemma)
- Full request/response handling

Key differences:
- **Standalone**: `embedding_tool_selector.py` and `tool_calling_demo.py` are independent
- **Original**: Integrated into a complete API server with LLM inference
- **Ollama**: Simple integration with local models via Ollama API

## Performance Benchmarks

### Precomputed vs On-the-Fly Embeddings

The system supports **precomputed tool embeddings** for significant performance improvements:

```
================================================================================
BENCHMARK: Precomputed vs On-the-Fly Tool Embeddings
================================================================================
Number of tools: 7
Number of queries: 50
================================================================================

1️⃣  WITHOUT Precomputation (on-the-fly):
--------------------------------------------------------------------------------
⏱️  Total time: 32.2752s
⏱️  Avg per query: 645.50ms

2️⃣  WITH Precomputation (fast):
--------------------------------------------------------------------------------
⚙️  Precomputation time: 0.2585s
⏱️  Total inference time: 3.6714s
⏱️  Avg per query: 73.43ms

================================================================================
SUMMARY
================================================================================
Speedup: 8.79x faster
Time saved per query: 572.08ms

💡 Precomputation overhead amortized over 50 queries
================================================================================
```

### How to Use Precomputed Embeddings

```python
from embedding_tool_selector import EmbeddingToolSelector

# Initialize selector
selector = EmbeddingToolSelector(similarity_threshold=0.45)

# Precompute embeddings once (at startup)
tool_descriptions = {
    "get_weather": "Get the current weather for a specific location",
    "calculate": "Perform mathematical calculations"
}
selector.precompute_tool_embeddings(tool_descriptions)

# Fast inference - no tool_descriptions needed!
selected_tool = selector.select_tool("What's 5 + 7?")
```

**Key Benefits:**
- **8.79x faster** inference
- **~73ms** per query (vs 645ms without precomputation)
- **One-time cost**: 0.26s precomputation overhead
- **Scales better**: Performance gain increases with number of tools

Run the benchmark yourself:
```bash
python tools/benchmark_precompute.py
```

## Future Enhancements

1. **Argument Extraction**: Use LLM to extract tool arguments from query ✅ (Implemented in `ollama_tool_calling.py`)
2. **Multi-Tool Selection**: Support selecting multiple tools for complex queries
3. **Caching**: Cache embeddings for tool descriptions ✅ (Implemented with `precompute_tool_embeddings()`)
4. **Feedback Loop**: Learn from successful/failed selections
5. **Context Awareness**: Consider conversation history in selection

## License

This is a demonstration/educational implementation extracted from the OpenAI API adapter.
