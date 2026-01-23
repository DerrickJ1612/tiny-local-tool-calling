"""
Benchmark: Precomputed vs On-the-Fly Tool Embedding

Demonstrates the performance improvement from precomputing tool embeddings.

Run: python tools/benchmark_precompute.py
"""

import sys
from pathlib import Path
import time

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from embedding_tool_selector import EmbeddingToolSelector
from tool_registry import TOOLS

# Get tool descriptions
tool_descriptions = {name: tool["description"] for name, tool in TOOLS.items()}

# Test queries
test_queries = [
    "What's the weather in Paris?",
    "Calculate 25 * 17",
    "What time is it?",
    "Search for quantum computing",
    "Send email to john@example.com",
] * 10  # 50 queries total

print("="*80)
print("BENCHMARK: Precomputed vs On-the-Fly Tool Embeddings")
print("="*80)
print(f"Number of tools: {len(tool_descriptions)}")
print(f"Number of queries: {len(test_queries)}")
print("="*80)

# Benchmark 1: Without precomputation (on-the-fly)
print("\n1️⃣  WITHOUT Precomputation (on-the-fly):")
print("-"*80)
selector_slow = EmbeddingToolSelector(debug=False)

start = time.time()
for query in test_queries:
    selected = selector_slow.select_tool(query, tool_descriptions)
end = time.time()

time_slow = end - start
print(f"⏱️  Total time: {time_slow:.4f}s")
print(f"⏱️  Avg per query: {time_slow/len(test_queries)*1000:.2f}ms")

# Benchmark 2: With precomputation
print("\n2️⃣  WITH Precomputation (fast):")
print("-"*80)
selector_fast = EmbeddingToolSelector(debug=False)

# Precompute embeddings once
precompute_start = time.time()
selector_fast.precompute_tool_embeddings(tool_descriptions)
precompute_time = time.time() - precompute_start
print(f"⚙️  Precomputation time: {precompute_time:.4f}s")

# Run queries
start = time.time()
for query in test_queries:
    selected = selector_fast.select_tool(query)
end = time.time()

time_fast = end - start
print(f"⏱️  Total inference time: {time_fast:.4f}s")
print(f"⏱️  Avg per query: {time_fast/len(test_queries)*1000:.2f}ms")

# Summary
print("\n" + "="*80)
print("SUMMARY")
print("="*80)
print(f"Speedup: {time_slow/time_fast:.2f}x faster")
print(f"Time saved per query: {(time_slow - time_fast)/len(test_queries)*1000:.2f}ms")

if time_fast < precompute_time:
    break_even = precompute_time / (time_slow - time_fast) * len(test_queries)
    print(f"\n💡 Break-even point: ~{int(break_even)} queries")
    print(f"   (Precomputation pays off after {int(break_even)} queries)")
else:
    print(f"\n💡 Precomputation overhead amortized over {len(test_queries)} queries")

print("="*80)
