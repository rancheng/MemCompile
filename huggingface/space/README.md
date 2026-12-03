---
title: MemCompile — Lossless Agent Memory Compiler
emoji: 🧠
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 5.12.0
app_file: app.py
pinned: false
license: mit
short_description: Lossless write-time agent memory compiler, Theorem 1 verifier, and archive grep demo
---

# MemCompile Interactive Demo

Explore **MemCompile** from the paper *"When Does Agent Memory Help? Lossless Write-Time Compilation and an Empirical Capacity--Memory Crossover"* (Ran Cheng & Yang Jin, 2026).

### What you can test right here on CPU Basic (zero GPU, zero API key required):
1. **Theorem 1 Bigram-Complete Compilation:** Compile raw browser AXTrees or terminal/pytest traces into deduplicated verbatim memory units and run an independent executable coverage audit (`missing_lines == 0`, `missing_pairs == 0`).
2. **4-Channel Stratified Retrieval:** Inspect balanced retrieval across `observation`, `schema`, `change`, and `procedure` channels.
3. **Exact Archive Grep & Witness Resolution:** Resolve any retrieved citation back to its exact UTF-8 byte slice in the immutable archive, or prove global absence (`ABSENT_IN_ENTIRE_ARCHIVE`).
4. **Optional BYO LLM Grounded Reader:** Supply a session-only OpenAI-compatible or Anthropic API key to compare 1-call answering (`verify=False`) against Prose-Isolated Additive Verify-and-Augment (`verify=True`).
