# Post hoc analyses

Everything in this directory was run **after** the frozen held-out results were known. None of it
changes the system or any frozen number; the paper marks each use as post hoc.

| File | What it does | Needs |
|---|---|---|
| `archive_stats.py` | State-length distribution, denoising accounting, window → exact dedup → bigram gate counts per trajectory, measured line/pair coverage of the stored units, gold-string visibility | LongMemEval-V2 download, compiled stores; CPU only |
| `run_v6_posthoc.py` | `--mode qa`: store-ablation arms read by the frozen one-call reader. `--mode packets`: retrieval-only replay that saves each arm's evidence packet | research repo, GPU for the retrieval models, a served reader for `qa` |
| `packet_recall.py` | Answer-string recall of saved packets, joined with correctness | outputs of the script above |
| `export_per_item.py` | One row per (reader, arm, question) → `../per_item/locked302_per_item.csv` | research repo outputs |
| `../PREREGISTRATION_V6_FRONTIER.json` | Hypotheses and falsifiers for the frontier-reader run on compiled packets, written before that run | — |

`paper/figures/build_figure_data.py` consumes only the files in `../per_item/` and regenerates every
data figure and `paper/figures/data/numbers.json`, the scalars quoted in the paper.

The frontier-reader run used the frozen runner unchanged:

    python -m ram_vnext.run_v6_memcompile --domain {web,enterprise} --split <locked split> \
        --backend codex --model gpt-6.2-sol --effort low --tag locked_v6 --arms v6_atomic_1call
