"""
Complete Ollama + Embedding Tool Calling Demo

This demonstrates the full integration of:
1. Embedding-based tool selection (using embeddinggemma-300m)
2. Local LLM inference (using Ollama with qwen3:0.6b)
3. Real tool execution
4. Natural language response formatting
5. Streaming support for real-time responses

Prerequisites:
- pip install ollama sentence-transformers numpy
- ollama pull qwen3:0.6b (or qwen2.5:1.5b)
- ollama serve (start the Ollama server)

Run: python ollama_tool_calling_demo.py

Example usage with streaming:
    system = OllamaToolCallingSystem()
    result = system.process_query("What's 5 + 7?", stream=True)
"""

from embedding_tool_selector import EmbeddingToolSelector
from tool_registry import TOOLS
import ollama
import json


# ============================================================================
# Ollama Tool Calling System
# ============================================================================

class OllamaToolCallingSystem:
    """
    Complete tool calling system that combines:
    - Embedding-based tool selection
    - Ollama LLM for argument extraction and response formatting
    - Real tool execution
    """

    def __init__(self, model_name="qwen3:0.6b", threshold=0.4, debug=True):
        """
        Initialize the system.

        Args:
            model_name: Ollama model to use (e.g., 'qwen3:0.6b', 'qwen2.5:1.5b')
            threshold: Similarity threshold for tool selection
            debug: Enable debug output
        """
        self.selector = EmbeddingToolSelector(similarity_threshold=threshold, debug=debug)
        self.model_name = model_name
        self.debug = debug
        self.tools = TOOLS

        # Test Ollama connection
        self._test_ollama()

    def _test_ollama(self):
        """Test if Ollama is running and model is available"""
        try:
            ollama.list()
            if self.debug:
                print(f".... Ollama connected successfully")
                print(f".... Using model: {self.model_name}\n")
        except Exception as e:
            print(f".... Error connecting to Ollama: {e}")
            print(f"Make sure Ollama is running: ollama serve")
            print(f"And the model is pulled: ollama pull {self.model_name}")
            raise

    def get_tool_descriptions(self) -> dict:
        """Extract tool descriptions for embedding matching"""
        return {name: tool["description"] for name, tool in self.tools.items()}

    def extract_arguments_with_llm(self, query: str, tool_name: str) -> dict:
        """
        Use Ollama to extract tool arguments from natural language query.

        Args:
            query: User's natural language query
            tool_name: Selected tool name

        Returns:
            Dictionary of extracted parameters
        """
        tool_params = self.tools[tool_name]["parameters"]

        prompt = f"""
            Extract the parameters for the '{tool_name}' function from this user query.
            The function requires these parameters: {', '.join(tool_params)}

            User query: "{query}"

            Respond ONLY with a JSON object containing the parameter values.
            Example format: {{"param1": "value1", "param2": "value2"}}

            JSON:
        """

        try:
            response = ollama.chat(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                options={"temperature": 0.1},  # Low temperature for structured output
                stream=False
            )

            content = response['message']['content'].strip()

            # Try to extract JSON from response
            if '{' in content:
                json_start = content.find('{')
                json_end = content.rfind('}') + 1
                json_str = content[json_start:json_end]
                return json.loads(json_str)
            return {}
        except Exception as e:
            if self.debug:
                print(f"Warning: Could not extract arguments from LLM: {e}")
            return {}

    def format_response_with_llm(self, query: str, tool_name: str, tool_result: dict, stream: bool = False) -> str:
        """
        Use Ollama to format the tool result into a natural conversational response.

        Args:
            query: Original user query
            tool_name: Tool that was used
            tool_result: Result from tool execution
            stream: If True, stream the response token-by-token

        Returns:
            Natural language response (or prints streaming response and returns full text)
        """
        prompt = f"""
            The user asked: "{query}"

            I used the '{tool_name}' tool and got this result:
            {json.dumps(tool_result, indent=2)}

            Provide a helpful, natural, and conversational response to the user based on this result.
            Be concise but informative. Don't mention the tool name or technical details.
            """

        try:
            response = ollama.chat(
                model=self.model_name,
                messages=[{"role": "user", "content": prompt}],
                options={"temperature": 0.7},  # Higher temperature for natural responses
                stream=stream
            )

            if stream:
                # Handle streaming response
                full_response = ""
                for chunk in response:
                    content = chunk['message']['content']
                    print(content, end='', flush=True)
                    full_response += content
                print()  # New line after streaming
                return full_response
            else:
                # Non-streaming response
                return response['message']['content']
        except Exception as e:
            # Fallback to raw result if LLM fails
            return f"Tool result: {json.dumps(tool_result)}"

    def process_query(self, query: str, manual_args: dict = None, stream: bool = False) -> dict:
        """
        Process a complete user query with tool calling.

        Args:
            query: User's natural language query
            manual_args: Optional manual arguments (for testing)
            stream: If True, stream the final response token-by-token

        Returns:
            Dictionary with results
        """
        print(f"\n{'='*80}")
        print(f"Query: '{query}'")
        print(f"{'='*80}\n")

        # Step 1: Select tool using embeddings
        tool_descriptions = self.get_tool_descriptions()
        selected_tool = self.selector.select_tool(query, tool_descriptions)

        if not selected_tool:
            # No tool needed - just chat with LLM
            print(".... No tool selected - using LLM for direct response\n")
            response = ollama.chat(
                model=self.model_name,
                messages=[{"role": "user", "content": query}],
                stream=stream
            )

            if stream:
                # Handle streaming response
                full_response = ""
                # print("HERE IN STREAM BRANCH")
                for chunk in response:
                    content = chunk['message']['content']
                    print(content, end='', flush=True)
                    full_response += content
                print()  # New line after streaming
                return {
                    "query": query,
                    "tool_used": None,
                    "response": full_response
                }
            else:
                return {
                    "query": query,
                    "tool_used": None,
                    "response": response['message']['content']
                }

        print(f".... Selected Tool: {selected_tool}\n")

        # Step 2: Extract arguments (use manual if provided, otherwise use LLM)
        if manual_args:
            arguments = manual_args
            if self.debug:
                print(f".... Using manual arguments: {arguments}")
        else:
            if self.debug:
                print(".... Extracting arguments with LLM...")
            arguments = self.extract_arguments_with_llm(query, selected_tool)

        print(f"Arguments: {json.dumps(arguments, indent=2)}\n")

        # Step 3: Execute tool
        tool_function = self.tools[selected_tool]["function"]
        try:
            tool_result = tool_function(**arguments)
            print(f".... Tool Result:")
            print(json.dumps(tool_result, indent=2))
            print()
        except Exception as e:
            tool_result = {"success": False, "error": str(e)}
            print(f".... Tool execution failed: {e}\n")

        # Step 4: Format response with LLM
        if self.debug:
            print("Formatting response with LLM...\n")
            
        formatted_response = self.format_response_with_llm(query, selected_tool, tool_result, stream=stream)

        return {
            "query": query,
            "tool_used": selected_tool,
            "arguments": arguments,
            "tool_result": tool_result,
            "response": formatted_response
        }


# ============================================================================
# Demo / Main
# ============================================================================

def main():
    """Run the complete demo"""
    print("="*80)
    print("OLLAMA + EMBEDDING TOOL CALLING SYSTEM DEMO")
    print("="*80)
    print("\nPrerequisites:")
    print("1. Ollama is running (ollama serve)")
    print("2. Model is available (ollama pull qwen3:0.6b)")
    print("="*80 + "\n")

    # Initialize system
    system = OllamaToolCallingSystem(
        model_name="qwen3:0.6b",
        threshold=0.45,
        debug=True
    )

    # Test cases with manual arguments (for demo purposes)
    test_cases = [
        {
            "query": "What's 156 + 234 * 5?",
            "args": {"expression": "156 + 234 * 5"}
        },
        {
            "query": "What's the weather like in Tokyo right now?",
            "args": {"location": "Tokyo"}
        },
        {
            "query": "What time is it?",
            "args": {"timezone": "UTC"}
        },
        {
            "query": "Search for information about quantum computing",
            "args": {"query": "quantum computing"}
        },
        {
            "query": "Calculate 42 divided by 7",
            "args": {"expression": "42 / 7"}
        },
        {
            "query": "Tell me a joke about programming",
            "args": None  # No tool needed - pure LLM response
        },
    ]

    # Set to True to enable streaming responses
    use_streaming = True

    results = []
    for i, test in enumerate(test_cases, 1):
        print(f"\n{'#'*80}")
        print(f"# TEST CASE {i}/{len(test_cases)}")
        print(f"{'#'*80}")

        result = system.process_query(test["query"], test["args"], stream=use_streaming)
        results.append(result)

        # Only print final response if not streaming (streaming already prints)
        if not use_streaming:
            print(f"\n{'─'*80}")
            print(f"FINAL RESPONSE:")
            print(f"{'─'*80}")
            print(result['response'])
            print(f"{'─'*80}\n")

    # Summary
    print(f"\n{'='*80}")
    print("SUMMARY")
    print(f"{'='*80}")
    print(f"Total queries: {len(results)}")
    print(f"Tool calls: {sum(1 for r in results if r['tool_used'])}")
    print(f"Direct LLM: {sum(1 for r in results if not r['tool_used'])}")
    print(f"{'='*80}\n")


if __name__ == "__main__":
    main()
