# MemCompile

**Lossless Write-Time Compilation & Prose-Isolated Verification for Long-Horizon Agent Memory**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![Zero Core Deps](https://img.shields.io/badge/Core%20Dependencies-0%20(stdlib%20only)-brightgreen.svg)](pyproject.toml)
[![Paper](https://img.shields.io/badge/Paper-NeurIPS%202026%20(arXiv%20Ready)-B31B1B.svg)](paper/main.pdf)
[![HF Space](https://img.shields.io/badge/Hugging%20Face-Interactive%20Demo-FFD21E.svg)](huggingface/space/app.py)

> Companion library and reproducibility suite for *"When Does Agent Memory Help? Lossless Write-Time Compilation and an Empirical Capacity--Memory Crossover"* by **Ran Cheng** (McGill University) and **Yang Jin** (Northwestern University).

---

## Why MemCompile?

Most agent memory systems summarize past trajectories into LLM-generated prose notes at write time. Across **4,220 frozen frontier runs** (`gpt-6.2-sol`: `3,020` on `Locked-302` + `1,200` on `Dev-120`) and **7 confirmatory regimes on open-weight `Qwen3-4B-Instruct-2507`** over `LongMemEval-V2` (`Locked-302`), we observed an **Empirical Capacity--Memory Crossover**:

1. **Lossy prose summarization destroys fine-grained evidence.** On a frontier agent, flat prose consolidation *drops* accuracy by **−37.4 pp** (`86.8%` → `49.3%`); on a 4B open-weight model, prose recursive notes score just `26.2%` (`32.9%` DET).
2. **Verifier prose can be causally toxic.** Enabling the free-form verifier loop on the frontier agent *reduced* accuracy by **−5.0 pp** ($p=0.0107$); a $2\times 2$ controlled replay on the $n=5$ Enterprise regression cases isolated verifier prose as the causal culprit (`5/5` raw evidence alone → `2/5` with verifier notes → `0/5` notes alone).
3. **Lossless Write-Time Compilation flips the curve for small models.** By replacing lossy prose writing with a **deterministic Bigram-Complete Compiler (Theorem 1)**, **4-Channel Stratified Retrieval**, **Exact Full-Archive Grep**, and **Prose-Isolated Additive Verify-and-Augment (Proposition 1)**, **`Qwen3-4B-Instruct-2507`** jumps **+24.2 pp** over hybrid reranked RAG (`26.8%` → `51.0%`), **+12.4 pp DET** over strong CoT RAG (`37.6%` → `50.0%`), and **+31.1 pp** over raw multi-turn exploration (`21.2%` → `52.3%`)—cutting prompt tokens by **72.6%** in 1-call mode (`5,269` vs `19,239`) and **47.2%** in 2-call verified mode (`10,151` vs `19,239`). *(Note: `MemCompile` itself has been evaluated on `Qwen3-4B-Instruct-2507`; frontier evaluation of `MemCompile` is left to future work.)*

```text
  Raw Agent Trajectories (Browser AXTrees / Terminal Logs / Structured Events)
                                      │
          ┌───────────────────────────┴───────────────────────────┐
          ▼  WRITE TIME (Deterministic, Zero LLM, Theorem 1)      ▼  IMMUTABLE ARCHIVE
  ┌───────────────────────────────────────────────┐     ┌───────────────────────────────┐
  │  Bigram-Complete Window Compiler (0 loss)     │     │  Raw UTF-8 Observations       │
  │  • obs_unit    (budget-aware verbatim spans)  │◄───►│  • Exact byte-range Witnesses │
  │  • schema_unit (multi-visit state & controls) │     │  • 100% literal grep_archive()│
  │  • diff_unit   (signed add+remove transitions)│     │  • Global absence proofs      │
  │  • proc_unit   (outcome-tagged timelines)     │     └───────────────────────────────┘
  └───────────────────────┬───────────────────────┘
                          │  Optional Axis 1 (derived_prefix) & Axis 2 (Playbooks/SOPs)
                          ▼  READ TIME (Single-File SQLite Store)
  ┌─────────────────────────────────────────────────────────────────────────────────────┐
  │  4-Channel Stratified BM25 (obs/schema/change/proc) + Exact Grep + Sibling Spans    │
  │           │                                                                         │
  │           ▼  [Prose Isolation Boundary — Proposition 1]                             │
  │  Optional Verifier outputs ONLY {priority_ids, tool_calls} -> Verifier prose DROPPED│
  │           │                                                                         │
  │           ▼                                                                         │
  │  Grounded Answerer sees ONLY Verbatim Units + Exact Witnesses + Zero-Empty Refute   │
  └─────────────────────────────────────────────────────────────────────────────────────┘
```

---

## Installation

**Zero required core dependencies** (pure Python 3.10+ stdlib + SQLite):

```bash
pip install -e .
```

Optional ecosystem extras:
```bash
pip install -e '.[hf]'         # Gradio Space demo + Hugging Face Hub publishing
pip install -e '.[langchain]'  # Native langchain-core StructuredTool wrappers
pip install -e '.[mcp]'        # Official MCP SDK (stdlib JSON-RPC 2.0 server works without it!)
```

---

## 60-Second Quickstart (Offline, Zero LLM)

```python
from memcompile import AgentEpisode, AgentStep, MemCompileReader, MemCompileStore, compile_lossless

episodes = [
    AgentEpisode(
        episode_id="ep_01",
        goal="Escalate PO-2026-4418 to Legal",
        outcome="success",
        steps=[
            AgentStep(
                step_id="s1",
                scope="/procurement/po/4418",
                observation={"url": "https://erp.internal/po/4418", "axtree": "[10] button 'Save Draft'\n[11] button 'Escalate to Legal'\n[12] StaticText 'Policy: FIN-POL-8842'"},
                action="click('Escalate to Legal')",
            ),
        ],
    )
]

# 1. Compile deterministically into a single-file SQLite store (0 LLM calls)
compile_lossless(episodes, adapter="browser", path="agent_memory.sqlite", extractive_playbooks=True)
store = MemCompileStore.open("agent_memory.sqlite")

# 2. Independently verify Theorem 1 (0 missing projected lines, 0 missing adjacent pairs)
audit = store.audit_coverage()
assert audit.passed and audit.missing_lines == 0 and audit.missing_pairs == 0

# 3. 4-channel stratified retrieval (offline)
packet = MemCompileReader(store).retrieve("Which policy governs PO-2026-4418?")

# 4. Exact archive grep + verbatim byte-range witness resolution
grep = store.grep_archive("FIN-POL-8842")
assert store.resolve(grep.matches[0].witness) == "FIN-POL-8842"
```

---

## Ecosystem Plug-and-Play Integrations

MemCompile ships **three runnable, self-contained examples** (`<150` lines each, zero API key required):

| Example | Use Case | Run Command |
| :--- | :--- | :--- |
| **[01_quickstart_browser_agent.py](examples/01_quickstart_browser_agent.py)** | Browser/ERP agent with banner shifts, deep fields past char 6,000, Theorem 1 audit, sibling-between, and global absence proof | `python examples/01_quickstart_browser_agent.py` |
| **[02_coding_agent_memory.py](examples/02_coding_agent_memory.py)** | Coding/CI agent with pytest logs, Python indentation preservation, removal-only diffs, and pass/fail SOP extraction (`--llm` optional) | `python examples/02_coding_agent_memory.py` |
| **[03_openai_tools_and_mcp_server.py](examples/03_openai_tools_and_mcp_server.py)** | Plug-and-play **OpenAI Tool Calls**, **MCP JSON-RPC 2.0 stdio server** (`--mcp`), and **LangChain Tools** (`--langchain`) resolving identical witnesses | `python examples/03_openai_tools_and_mcp_server.py` |

### CLI Usage
```bash
memcompile compile episodes.jsonl --out memory.sqlite --adapter browser --extractive-playbooks
memcompile audit memory.sqlite
memcompile search memory.sqlite "Escalate to Legal" -k 6
memcompile grep memory.sqlite "FIN-POL-8842"
memcompile serve-mcp memory.sqlite   # Expose directly to Claude Desktop, Cursor, or any MCP client!
```

---

## Verified Confirmatory Results (`LongMemEval-V2 Locked-302`)

Reproduce every table offline and cryptographically verify all 15 frozen research files:
```bash
python benchmarks/longmemeval_v2/tables.py --all --check
(cd benchmarks/longmemeval_v2/frozen_research_code && sha256sum -c ../FROZEN_CODE_V21.sha256 ../FROZEN_CODE_V5.sha256 ../FROZEN_CODE_V6.sha256)
```

### Open-Weight Backbone (`Qwen/Qwen3-4B-Instruct-2507`, `n=302` Locked, `n=210` Zero-Judge `DET`)
| Regime | Zero-Judge `DET` (`n=210`) | Overall `ALL` (`n=302`) | Avg Prompt Tokens | Calls/Q |
| :--- | :---: | :---: | :---: | :---: |
| `raw_agent_v3_ctrl` (Multi-turn raw agent) | 30.0% (63/210) | 21.2% (64/302) | 19,239 | 2.49 |
| `v2_prose_recursive` (Prose recursive notes) | 32.9% (69/210) | 26.2% (79/302) | 10,097 | 2.99 |
| `hybrid_rerank_raw` (BM25 + Dense + Rerank) | 34.8% (73/210) | 26.8% (81/302) | 13,775 | 1.00 |
| `hybrid_rerank_cot` (Strong CoT RAG) | 37.6% (79/210) | 42.7% (129/302) | 11,930 | 1.00 |
| `MemCompile Atomic` (0 offline LLM, 1 call) | 49.0% (103/210) | 47.0% (142/302) | **5,203** | 1.00 |
| **`MemCompile Full 1-Call`** (Anchor+Playbook) | **50.0% (105/210)** | **51.0% (154/302)** | **5,269** | 1.00 |
| **`MemCompile Full + Verify`** (Prose-Isolated) | 49.5% (104/210) | **52.3% (158/302)** | 10,151 | 2.00 |

### Frontier Backbone (`gpt-6.2-sol`, `3,020` Locked-302 Runs / `4,220` Including Dev)
| Regime | Overall `ALL` (`n=302`) | Finding |
| :--- | :---: | :--- |
| `ram_flat_consolidated` (Flat prose notes) | 49.3% (149/302) | Lossy prose destroys fine-grained details (−37.4 pp) |
| `hybrid_rerank_raw` (Standard RAG) | 55.6% (168/302) | Fixed top-$k$ truncates long traces (−31.1 pp) |
| `ram_recursive_full` (With verifier prose) | 81.1% (245/302) | Verifier prose leakage hurts accuracy (−5.0 pp, $p=0.0107$) |
| `ram_recursive_no_verifier` (No verifier prose) | 86.1% (260/302) | Matches raw agent within 0.7 pp once prose is removed |
| `raw_agent_no_memory` (Direct archive search) | **86.8% (262/302)** | Strong backbones excel via direct archive tools |

---

## One-Command Hugging Face Deployment (Space + Results Dataset)

Deploy the interactive **Gradio CPU Space** (`huggingface/space/`) and **Confirmatory Results Dataset** (`huggingface/dataset/`) directly to Hugging Face Hub:

```bash
# 1. Dry-run: stage self-contained Space + Dataset bundles & SHA-256 manifest locally
python scripts/deploy_hf.py --namespace <your-hf-username> --release v0.1.0 --dry-run

# 2. Publish Dataset first, then interactive Gradio Space
HF_TOKEN=hf_... python scripts/deploy_hf.py --namespace <your-hf-username> --release v0.1.0
```

---

## Paper & Citation

The compiled NeurIPS-formatted PDF (`paper/main.pdf`) and arXiv source bundle (`paper/arxiv_submission.tar.gz`) are included in [`paper/`](paper/).

```bibtex
@article{cheng2026memcompile,
  title   = {When Does Agent Memory Help? Lossless Write-Time Compilation and an Empirical Capacity--Memory Crossover},
  author  = {Cheng, Ran and Jin, Yang},
  year    = {2026},
  note    = {McGill University and Northwestern University}
}
```

## Authors & License
- **Ran Cheng** — McGill University (`ran.cheng2@mail.mcgill.ca`)
- **Yang Jin** — Northwestern University (`y-jin2009@nlaw.northwestern.edu`)
- Released under the [MIT License](LICENSE).
