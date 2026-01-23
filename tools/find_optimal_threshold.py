"""
Find the optimal threshold by testing various queries
"""

import sys
from pathlib import Path

# Add parent directory to path to import modules
sys.path.insert(0, str(Path(__file__).parent.parent))

from embedding_tool_selector import EmbeddingToolSelector

# Test queries with expected behavior
test_cases = [
    # Should USE TOOL
    ("What's the temperature in New York?", "get_weather", True),
    ("Find information about quantum computing", "search_web", True),
    ("What's 25 * 37 + 156?", "calculate", True),
    ("Remind me to call John tomorrow", "set_reminder", True),
    ("How much is Tesla stock?", "get_stock_price", True),
    ("Translate to Spanish: Hello", "translate_text", True),

    # Should be CONVERSATIONAL (no tool)
    ("How do I boil eggs?", None, False),
    ("Tell me a joke", None, False),
    ("Hello, how are you?", None, False),
    ("What's your opinion on AI?", None, False),
    ("Explain quantum mechanics", None, False),
    ("Why is the sky blue?", None, False),
]

tools = {
    "get_weather": "Get the current weather for a specific location or city",
    "search_web": "Search the internet for information on a given topic",
    "calculate": "Perform mathematical calculations and solve equations",
    "send_email": "Send an email message to a recipient with a subject and body",
    "set_reminder": "Create a reminder or alarm for a specific date and time",
    "get_stock_price": "Retrieve the current stock price for a given ticker symbol",
    "translate_text": "Translate text from one language to another",
}

def test_threshold(threshold: float, use_probability: bool = False):
    """Test a specific threshold value"""
    selector = EmbeddingToolSelector(
        similarity_threshold=threshold,
        probability_threshold=threshold,  # Same value for comparison
        debug=False
    )

    correct = 0
    total = len(test_cases)

    print(f"\n{'='*80}")
    print(f"Testing {'PROBABILITY' if use_probability else 'SIMILARITY'} Threshold: {threshold}")
    print(f"{'='*80}")

    for query, expected_tool, should_use_tool in test_cases:
        result = selector.select_tool_detailed(
            query,
            tools,
            temperature=0.5,
            use_probability_threshold=use_probability
        )

        selected = result["selected_tool"]
        score = result["best_score"]
        prob = result["probability"]

        # Check if correct
        if should_use_tool:
            is_correct = (selected == expected_tool)
            status = "✓" if is_correct else "✗"
        else:
            is_correct = (selected is None)
            status = "✓" if is_correct else "✗"

        if is_correct:
            correct += 1

        # Display
        threshold_val = prob if use_probability else score
        print(f"{status} {query[:40]:<40} | ", end="")
        if should_use_tool:
            print(f"Expected: {expected_tool:<20} | Got: {selected or 'CONVERSATIONAL':<20} | Val: {threshold_val:.4f}")
        else:
            print(f"Expected: CONVERSATIONAL        | Got: {selected or 'CONVERSATIONAL':<20} | Val: {threshold_val:.4f}")

    accuracy = (correct / total) * 100
    print(f"\n{'─'*80}")
    print(f"Accuracy: {correct}/{total} ({accuracy:.1f}%)")
    print(f"{'─'*80}")

    return accuracy

# Test different thresholds
print("="*80)
print("FINDING OPTIMAL THRESHOLD")
print("="*80)

print("\n" + "="*80)
print("TESTING SIMILARITY THRESHOLDS")
print("="*80)

similarity_thresholds = [0.35, 0.40, 0.45, 0.50, 0.55, 0.60]
similarity_results = {}

for threshold in similarity_thresholds:
    accuracy = test_threshold(threshold, use_probability=False)
    similarity_results[threshold] = accuracy

print("\n" + "="*80)
print("TESTING PROBABILITY THRESHOLDS")
print("="*80)

probability_thresholds = [0.20, 0.25, 0.30, 0.35, 0.40]
probability_results = {}

for threshold in probability_thresholds:
    accuracy = test_threshold(threshold, use_probability=True)
    probability_results[threshold] = accuracy

# Summary
print("\n" + "="*80)
print("SUMMARY: BEST THRESHOLDS")
print("="*80)

best_sim_threshold = max(similarity_results, key=similarity_results.get)
best_sim_accuracy = similarity_results[best_sim_threshold]

best_prob_threshold = max(probability_results, key=probability_results.get)
best_prob_accuracy = probability_results[best_prob_threshold]

print(f"\nSimilarity-based:")
print(f"  Best Threshold: {best_sim_threshold}")
print(f"  Accuracy: {best_sim_accuracy:.1f}%")

print(f"\nProbability-based:")
print(f"  Best Threshold: {best_prob_threshold}")
print(f"  Accuracy: {best_prob_accuracy:.1f}%")

print("\n" + "="*80)
print("RECOMMENDATION")
print("="*80)

if best_sim_accuracy >= best_prob_accuracy:
    print(f"✓ Use SIMILARITY threshold: {best_sim_threshold}")
    print(f"  selector = EmbeddingToolSelector(similarity_threshold={best_sim_threshold})")
else:
    print(f"✓ Use PROBABILITY threshold: {best_prob_threshold}")
    print(f"  selector = EmbeddingToolSelector(")
    print(f"      similarity_threshold=0.0,  # Disabled")
    print(f"      probability_threshold={best_prob_threshold}")
    print(f"  )")
    print(f"  # Call with: select_tool_detailed(..., use_probability_threshold=True)")

print("\n" + "="*80)
