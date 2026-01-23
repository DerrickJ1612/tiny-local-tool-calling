"""
Test the new probability-based tool selection with softmax
"""

import sys
from pathlib import Path

# Add parent directory to path to import modules
sys.path.insert(0, str(Path(__file__).parent.parent))

from embedding_tool_selector import EmbeddingToolSelector

# Initialize selector
selector = EmbeddingToolSelector(
    similarity_threshold=0.4,
    debug=True
)

# Define tools
tools = {
    "get_weather": "Get the current weather for a specific location or city",
    "search_web": "Search the internet for information on a given topic",
    "calculate": "Perform mathematical calculations and solve equations",
    "send_email": "Send an email message to a recipient with a subject and body",
    "set_reminder": "Create a reminder or alarm for a specific date and time",
    "get_stock_price": "Retrieve the current stock price for a given ticker symbol",
    "translate_text": "Translate text from one language to another",
}

# Test queries
test_queries = [
    "What's the temperature in New York?",  # Clear tool match
    "Tell me a joke",  # No tool match (conversational)
    "Calculate 5 plus 7",  # Clear tool match
    "Hello, how are you?",  # No tool match (conversational)
]

print("="*80)
print("PROBABILITY-BASED TOOL SELECTION DEMO")
print("="*80)
print(f"Threshold: {selector.similarity_threshold}")
print(f"Decision: Use tool if score > {selector.similarity_threshold}, else conversational response")
print("="*80)

for query in test_queries:
    print(f"\n{'='*80}")
    print(f"Query: '{query}'")
    print(f"{'='*80}")

    # Get detailed results with probabilities
    result = selector.select_tool_detailed(query, tools, temperature=1.0)

    print(f"\n{'─'*80}")
    print(f"DECISION:")
    print(f"{'─'*80}")
    if result["above_threshold"]:
        print(f"✅ USE TOOL: {result['selected_tool']}")
        print(f"   Confidence: {result['probability']*100:.2f}%")
    else:
        print(f"❌ CONVERSATIONAL RESPONSE (no tool selected)")
        if result['best_score'] > 0:
            print(f"   Best match was '{list(result['all_scores'].keys())[0]}' but score too low")

    print(f"\n{'─'*80}")
    print(f"VERIFICATION:")
    print(f"{'─'*80}")
    print(f"  Probabilities sum: {sum(result['all_probabilities'].values()):.6f} ✓")
    print()
