"""
Minimal example of embedding-based tool calling with automatic argument extraction.

Prerequisites:
- pip install ollama sentence-transformers numpy
- ollama pull qwen3:0.6b
- ollama serve

Run: python minimal_example.py

Example with streaming:
    system = MinimalToolCalling()
    response = system.process_query("What's 5 + 7?", stream=True)
"""

from embedding_tool_selector import EmbeddingToolSelector
from tool_registry import TOOLS
import ollama
import json


class OllamaToolCalling:
    def __init__(self, model_name="qwen3:0.6b", threshold=0.45):
        self.selector = EmbeddingToolSelector(similarity_threshold=threshold, debug=False)
        self.model_name = model_name
        self.tools = TOOLS

        # Precompute tool embeddings for fast inference
        tool_descriptions = {name: tool["description"] for name, tool in self.tools.items()}
        self.selector.precompute_tool_embeddings(tool_descriptions)

    def process_query(self, query: str, stream: bool = False):
        """Process a query - automatically selects tool and extracts arguments"""

        # Step 1: Select tool using precomputed embeddings (fast!)
        selected_tool = self.selector.select_tool(query)

        if not selected_tool:
            # No tool needed - just conversational response
            response = ollama.chat(
                model=self.model_name,
                messages=[{"role": "user", "content": query}],
                stream=stream
            )

            if stream:
                full_response = ""
                for chunk in response:
                    content = chunk['message']['content']
                    print(content, end='', flush=True)
                    full_response += content
                print()  
                return full_response
            else:
                return response['message']['content']

        # Step 2: Extract arguments using LLM (no streaming for structured output)
        tool_params = self.tools[selected_tool]["parameters"]

        # Create example with actual parameter names
        example_params = {param: f"<{param}_value>" for param in tool_params}

        prompt = f"""Extract the parameters for the '{selected_tool}' function from this user query.
                    The function requires these parameters: {', '.join(tool_params)}

                    User query: "{query}"

                    Respond ONLY with a JSON object containing the parameter values.
                    Use these exact parameter names: {json.dumps(example_params)}
                    Replace the <parameter_value> placeholders with actual values from the query.

                    JSON:
                    """

        response = ollama.chat(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": 0.1},
            stream=False
        )

        content = response['message']['content'].strip()
        json_start = content.find('{')
        json_end = content.rfind('}') + 1
        json_str = content[json_start:json_end]
        arguments = json.loads(json_str)

        # Step 3: Execute tool
        tool_function = self.tools[selected_tool]["function"]
        tool_result = tool_function(**arguments)

        # Step 4: Format response using LLM
        prompt = f"""
        The user asked: "{query}"

        I used the '{selected_tool}' tool and got this result:
        {json.dumps(tool_result, indent=2)}

        Provide a helpful, natural, and conversational response to the user based on this result.
        Be concise but informative. Don't mention the tool name or technical details.
        """

        response = ollama.chat(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            options={"temperature": 0.7},
            stream=stream
        )

        if stream:
            full_response = ""
            for chunk in response:
                content = chunk['message']['content']
                print(content, end='', flush=True)
                full_response += content
            print()  
            return full_response
        else:
            return response['message']['content']


if __name__ == "__main__":
    # Initialize system
    system = OllamaToolCalling()

    # Test queries - no manual args needed!
    queries = [
        "What's 156 + 234 * 5?",
        "What's the weather in Tokyo?",
        "Calculate 42 divided by 7",
        "What time is it?",
        "Tell me a joke about programming"
    ]

    # Set to True to enable streaming
    use_streaming = False

    for query in queries:
        print(f"\n.... Query: {query}")
        if use_streaming:
            print(".... Response: ", end='', flush=True)
            system.process_query(query, stream=True)
        else:
            print(f".... Response: {system.process_query(query, stream=False)}")
        print("-" * 80)
