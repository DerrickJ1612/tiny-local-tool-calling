"""
Complete Tool Calling Demo

This demonstrates a full tool calling system using embedding-based tool selection.
It includes:
- Tool definitions with parameters
- Embedding-based tool selection
- Argument extraction (simplified for demo)
- Tool execution
"""

from embedding_tool_selector import EmbeddingToolSelector
from typing import Dict, Any, List, Callable, Optional
from dataclasses import dataclass
import json


@dataclass
class ToolDefinition:
    """Represents a tool with its metadata and implementation"""
    name: str
    description: str
    parameters: Dict[str, Any]
    function: Callable


class ToolCallingSystem:
    """
    A complete tool calling system that:
    1. Selects appropriate tools using embeddings
    2. Extracts arguments (simplified)
    3. Executes the tool
    """

    def __init__(self, similarity_threshold: float = 0.4, debug: bool = False):
        self.tools: Dict[str, ToolDefinition] = {}
        self.selector = EmbeddingToolSelector(
            similarity_threshold=similarity_threshold,
            debug=debug
        )
        self.debug = debug

    def register_tool(self, tool: ToolDefinition):
        """Register a new tool in the system"""
        self.tools[tool.name] = tool
        if self.debug:
            print(f"Registered tool: {tool.name}")

    def get_tool_descriptions(self) -> Dict[str, str]:
        """Get a mapping of tool names to descriptions"""
        return {name: tool.description for name, tool in self.tools.items()}

    def select_tool(self, query: str) -> Optional[str]:
        """Select the most appropriate tool for the query"""
        descriptions = self.get_tool_descriptions()
        return self.selector.select_tool(query, descriptions)

    def execute_tool(
        self,
        tool_name: str,
        arguments: Dict[str, Any]
    ) -> Any:
        """Execute a tool with the given arguments"""
        if tool_name not in self.tools:
            raise ValueError(f"Tool '{tool_name}' not found")

        tool = self.tools[tool_name]
        return tool.function(**arguments)

    def process_query(self, query: str, arguments: Dict[str, Any] = None) -> Dict[str, Any]:
        """
        Process a user query end-to-end:
        1. Select appropriate tool
        2. Execute with arguments
        3. Return result
        """
        selected_tool = self.select_tool(query)

        if selected_tool is None:
            return {
                "success": False,
                "message": "No appropriate tool found for this query",
                "query": query
            }

        try:
            result = self.execute_tool(selected_tool, arguments or {})
            return {
                "success": True,
                "tool": selected_tool,
                "query": query,
                "arguments": arguments,
                "result": result
            }
        except Exception as e:
            return {
                "success": False,
                "tool": selected_tool,
                "query": query,
                "error": str(e)
            }


# ============================================================================
# Example Tool Implementations
# ============================================================================

def get_weather(location: str, unit: str = "celsius") -> Dict[str, Any]:
    """Mock weather retrieval"""
    # In real implementation, this would call a weather API
    return {
        "location": location,
        "temperature": 22,
        "unit": unit,
        "condition": "Partly cloudy",
        "humidity": 65
    }


def search_web(query: str, num_results: int = 5) -> List[Dict[str, str]]:
    """Mock web search"""
    # In real implementation, this would call a search API
    return [
        {"title": f"Result {i+1} for {query}", "url": f"https://example.com/{i+1}"}
        for i in range(num_results)
    ]


def calculate(expression: str) -> float:
    """Evaluate a mathematical expression"""
    # Simplified - in production use safe evaluation
    try:
        result = eval(expression)
        return result
    except Exception as e:
        raise ValueError(f"Invalid expression: {e}")


def send_email(to: str, subject: str, body: str) -> Dict[str, Any]:
    """Mock email sending"""
    return {
        "status": "sent",
        "to": to,
        "subject": subject,
        "message_id": "msg_12345"
    }


def set_reminder(task: str, datetime: str) -> Dict[str, Any]:
    """Mock reminder creation"""
    return {
        "status": "created",
        "task": task,
        "datetime": datetime,
        "reminder_id": "rem_67890"
    }


def get_stock_price(ticker: str) -> Dict[str, Any]:
    """Mock stock price retrieval"""
    return {
        "ticker": ticker.upper(),
        "price": 175.50,
        "change": +2.30,
        "change_percent": +1.33
    }


def translate_text(text: str, target_language: str, source_language: str = "auto") -> Dict[str, str]:
    """Mock translation"""
    return {
        "original": text,
        "translated": f"[{target_language}] {text}",
        "source_language": source_language,
        "target_language": target_language
    }


# ============================================================================
# Demo
# ============================================================================

def main():
    print("="*80)
    print("COMPLETE TOOL CALLING SYSTEM DEMO")
    print("="*80)

    # Initialize the system
    system = ToolCallingSystem(similarity_threshold=0.4, debug=True)

    # Register all tools
    tools = [
        ToolDefinition(
            name="get_weather",
            description="Get the current weather for a specific location or city",
            parameters={"location": "string", "unit": "string"},
            function=get_weather
        ),
        ToolDefinition(
            name="search_web",
            description="Search the internet for information on a given topic",
            parameters={"query": "string", "num_results": "integer"},
            function=search_web
        ),
        ToolDefinition(
            name="calculate",
            description="Perform mathematical calculations and solve equations",
            parameters={"expression": "string"},
            function=calculate
        ),
        ToolDefinition(
            name="send_email",
            description="Send an email message to a recipient with a subject and body",
            parameters={"to": "string", "subject": "string", "body": "string"},
            function=send_email
        ),
        ToolDefinition(
            name="set_reminder",
            description="Create a reminder or alarm for a specific date and time",
            parameters={"task": "string", "datetime": "string"},
            function=set_reminder
        ),
        ToolDefinition(
            name="get_stock_price",
            description="Retrieve the current stock price for a given ticker symbol",
            parameters={"ticker": "string"},
            function=get_stock_price
        ),
        ToolDefinition(
            name="translate_text",
            description="Translate text from one language to another",
            parameters={"text": "string", "target_language": "string"},
            function=translate_text
        ),
    ]

    for tool in tools:
        system.register_tool(tool)

    print("\n" + "="*80 + "\n")

    # Test cases with queries and arguments
    test_cases = [
        {
            "query": "What's the temperature in Paris?",
            "arguments": {"location": "Paris", "unit": "celsius"}
        },
        {
            "query": "Find information about machine learning",
            "arguments": {"query": "machine learning", "num_results": 3}
        },
        {
            "query": "What's 156 + 234 * 5?",
            "arguments": {"expression": "156 + 234 * 5"}
        },
        {
            "query": "Remind me to buy groceries tomorrow",
            "arguments": {"task": "buy groceries", "datetime": "2026-01-23 18:00"}
        },
        {
            "query": "How much is Apple stock?",
            "arguments": {"ticker": "AAPL"}
        },
        {
            "query": "Translate 'Good morning' to French",
            "arguments": {"text": "Good morning", "target_language": "French"}
        },
    ]

    for i, test_case in enumerate(test_cases, 1):
        print(f"\n{'='*80}")
        print(f"TEST CASE {i}")
        print(f"{'='*80}")
        print(f"Query: '{test_case['query']}'")
        print(f"{'-'*80}")

        result = system.process_query(
            query=test_case["query"],
            arguments=test_case["arguments"]
        )

        print(f"\n{'Result:':<15} {json.dumps(result, indent=2)}")
        print()


if __name__ == "__main__":
    main()
