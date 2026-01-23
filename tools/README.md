# Tools Directory

This directory contains utility scripts for testing and optimizing the embedding-based tool calling system.

## Scripts

### 🧪 test_probabilities.py
Quick test to demonstrate probability-based tool selection with softmax.

**Usage:**
```bash
cd tools
python test_probabilities.py
```

**What it does:**
- Tests 4 sample queries (2 tool-based, 2 conversational)
- Shows raw similarity scores AND softmax probabilities
- Verifies probabilities sum to 1.0
- Displays decision logic (tool vs conversational)

### 📊 find_optimal_threshold.py
Find the optimal similarity/probability threshold for tool selection.

**Usage:**
```bash
cd tools
python find_optimal_threshold.py
```

**What it does:**
- Tests multiple threshold values (0.35 - 0.60)
- Evaluates against 12 test cases (6 tool-based, 6 conversational)
- Reports accuracy for each threshold
- Recommends the best threshold value

### 🎯 find_optimal_config.py
Find the optimal combination of threshold AND temperature.

**Usage:**
```bash
cd tools
python find_optimal_config.py
```

**What it does:**
- Tests 60 combinations of threshold + temperature
- Temperatures tested: 0.3, 0.5, 0.7, 1.0, 1.5
- Thresholds tested: 0.35-0.60 (similarity) and 0.20-0.45 (probability)
- Identifies perfect configurations (100% accuracy)
- Provides copy-paste ready configuration code

### ⚡ benchmark_precompute.py
Benchmark precomputed vs on-the-fly tool embeddings.

**Usage:**
```bash
cd tools
python benchmark_precompute.py
```

**What it does:**
- Compares performance of precomputed tool embeddings vs on-the-fly computation
- Runs 50 test queries with both approaches
- Reports speedup and time saved per query
- Calculates break-even point for precomputation overhead

## Running from Root Directory

If you want to run these from the project root:

```bash
# From local_tool/
python -m tools.find_optimal_threshold
python -m tools.find_optimal_config
```

Or:

```bash
python tools/find_optimal_threshold.py
python tools/find_optimal_config.py
```

## Understanding the Output

### Accuracy Indicators
- ✓✓✓ = 100% accuracy (PERFECT!)
- ✓✓ = 90%+ accuracy (Very good)
- ✓ = 75%+ accuracy (Acceptable)
- ✗ = <75% accuracy (Poor)

### Example Output
```
Temperature: 0.5
────────────────────────────────────────────────────────────────────────
  ✓✓✓ Threshold 0.50 | Accuracy: 100.0% | PERFECT!

🎯 OPTIMAL CONFIGURATION
────────────────────────────────────────────────────────────────────────
Best Overall:
  Accuracy: 100.0%
  Temperature: 0.5
  Threshold Type: Similarity
  Threshold Value: 0.50

📝 RECOMMENDED CODE
────────────────────────────────────────────────────────────────────────

selector = EmbeddingToolSelector(
    similarity_threshold=0.50,
    debug=True
)

result = selector.select_tool_detailed(
    query,
    tools,
    temperature=0.5
)
```

## Customizing Test Cases

Edit the `test_cases` list in either script to add your own queries:

```python
test_cases = [
    # Should USE TOOL (query, expected_tool, True)
    ("What's the weather?", "get_weather", True),

    # Should be CONVERSATIONAL (query, None, False)
    ("Tell me a joke", None, False),
]
```

## When to Re-run

- **After changing temperature**: Run `find_optimal_config.py`
- **After adding new tools**: Run both scripts
- **After modifying tool descriptions**: Run both scripts
- **When accuracy drops**: Re-optimize with current test cases
