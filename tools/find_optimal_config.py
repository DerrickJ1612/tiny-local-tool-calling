"""
Find optimal threshold AND temperature combination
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

def test_config(threshold: float, temperature: float, use_probability: bool = False):
    """Test a specific threshold + temperature combination"""
    selector = EmbeddingToolSelector(
        similarity_threshold=threshold,
        probability_threshold=threshold,
        debug=False
    )

    correct = 0
    total = len(test_cases)
    failures = []

    for query, expected_tool, should_use_tool in test_cases:
        result = selector.select_tool_detailed(
            query,
            tools,
            temperature=temperature,
            use_probability_threshold=use_probability
        )

        selected = result["selected_tool"]

        # Check if correct
        if should_use_tool:
            is_correct = (selected == expected_tool)
        else:
            is_correct = (selected is None)

        if is_correct:
            correct += 1
        else:
            failures.append({
                "query": query,
                "expected": expected_tool if should_use_tool else "CONVERSATIONAL",
                "got": selected or "CONVERSATIONAL",
                "score": result["best_score"],
                "prob": result["probability"]
            })

    accuracy = (correct / total) * 100
    return accuracy, failures


def display_failures(failures, threshold, temperature, use_probability):
    """Display failed test cases"""
    if not failures:
        return

    print(f"\n  Failed cases:")
    for f in failures:
        val = f['prob'] if use_probability else f['score']
        print(f"    ✗ '{f['query'][:35]:<35}' | Expected: {f['expected']:<20} | Got: {f['got']:<20} | Val: {val:.4f}")


# Test configurations
print("="*80)
print("FINDING OPTIMAL CONFIGURATION (THRESHOLD + TEMPERATURE)")
print("="*80)

# Test parameters
temperatures = [0.3, 0.5, 0.7, 1.0, 1.5]
similarity_thresholds = [0.35, 0.40, 0.45, 0.50, 0.55, 0.60]
probability_thresholds = [0.20, 0.25, 0.30, 0.35, 0.40, 0.45]

best_overall = {
    "accuracy": 0,
    "threshold": None,
    "temperature": None,
    "use_probability": False
}

print("\n" + "="*80)
print("TESTING SIMILARITY THRESHOLD + TEMPERATURE COMBINATIONS")
print("="*80)

for temp in temperatures:
    print(f"\n{'─'*80}")
    print(f"Temperature: {temp}")
    print(f"{'─'*80}")

    best_for_temp = {"accuracy": 0, "threshold": None}

    for threshold in similarity_thresholds:
        accuracy, failures = test_config(threshold, temp, use_probability=False)

        status = "✓✓✓" if accuracy == 100 else "✓✓" if accuracy >= 90 else "✓" if accuracy >= 75 else "✗"
        print(f"  {status} Threshold {threshold:.2f} | Accuracy: {accuracy:5.1f}% | ", end="")

        if accuracy == 100:
            print("PERFECT!")
        elif failures:
            print(f"{len(failures)} failures")
        else:
            print()

        # Track best
        if accuracy > best_for_temp["accuracy"]:
            best_for_temp["accuracy"] = accuracy
            best_for_temp["threshold"] = threshold
            best_for_temp["failures"] = failures

        if accuracy > best_overall["accuracy"]:
            best_overall["accuracy"] = accuracy
            best_overall["threshold"] = threshold
            best_overall["temperature"] = temp
            best_overall["use_probability"] = False
            best_overall["failures"] = failures

    # Show best for this temperature
    if best_for_temp["accuracy"] == 100:
        print(f"\n  → Best for temp {temp}: threshold={best_for_temp['threshold']} (PERFECT!)")
    else:
        print(f"\n  → Best for temp {temp}: threshold={best_for_temp['threshold']} ({best_for_temp['accuracy']:.1f}%)")
        display_failures(best_for_temp["failures"], best_for_temp["threshold"], temp, False)

print("\n" + "="*80)
print("TESTING PROBABILITY THRESHOLD + TEMPERATURE COMBINATIONS")
print("="*80)

for temp in temperatures:
    print(f"\n{'─'*80}")
    print(f"Temperature: {temp}")
    print(f"{'─'*80}")

    best_for_temp = {"accuracy": 0, "threshold": None}

    for threshold in probability_thresholds:
        accuracy, failures = test_config(threshold, temp, use_probability=True)

        status = "✓✓✓" if accuracy == 100 else "✓✓" if accuracy >= 90 else "✓" if accuracy >= 75 else "✗"
        print(f"  {status} Threshold {threshold:.2f} | Accuracy: {accuracy:5.1f}% | ", end="")

        if accuracy == 100:
            print("PERFECT!")
        elif failures:
            print(f"{len(failures)} failures")
        else:
            print()

        # Track best
        if accuracy > best_for_temp["accuracy"]:
            best_for_temp["accuracy"] = accuracy
            best_for_temp["threshold"] = threshold
            best_for_temp["failures"] = failures

        if accuracy > best_overall["accuracy"]:
            best_overall["accuracy"] = accuracy
            best_overall["threshold"] = threshold
            best_overall["temperature"] = temp
            best_overall["use_probability"] = True
            best_overall["failures"] = failures

    # Show best for this temperature
    if best_for_temp["accuracy"] == 100:
        print(f"\n  → Best for temp {temp}: threshold={best_for_temp['threshold']} (PERFECT!)")
    else:
        print(f"\n  → Best for temp {temp}: threshold={best_for_temp['threshold']} ({best_for_temp['accuracy']:.1f}%)")
        display_failures(best_for_temp["failures"], best_for_temp["threshold"], temp, True)

# Final recommendation
print("\n" + "="*80)
print("🎯 OPTIMAL CONFIGURATION")
print("="*80)

print(f"\nBest Overall:")
print(f"  Accuracy: {best_overall['accuracy']:.1f}%")
print(f"  Temperature: {best_overall['temperature']}")
print(f"  Threshold Type: {'Probability' if best_overall['use_probability'] else 'Similarity'}")
print(f"  Threshold Value: {best_overall['threshold']}")

if best_overall["accuracy"] < 100:
    print(f"\n  Remaining failures:")
    display_failures(best_overall["failures"], best_overall["threshold"], best_overall["temperature"], best_overall["use_probability"])

print("\n" + "="*80)
print("📝 RECOMMENDED CODE")
print("="*80)

if best_overall["use_probability"]:
    print(f"""
selector = EmbeddingToolSelector(
    similarity_threshold=0.0,  # Not used
    probability_threshold={best_overall['threshold']},
    debug=True
)

result = selector.select_tool_detailed(
    query,
    tools,
    temperature={best_overall['temperature']},
    use_probability_threshold=True
)
""")
else:
    print(f"""
selector = EmbeddingToolSelector(
    similarity_threshold={best_overall['threshold']},
    debug=True
)

result = selector.select_tool_detailed(
    query,
    tools,
    temperature={best_overall['temperature']}
)
""")

print("="*80)
