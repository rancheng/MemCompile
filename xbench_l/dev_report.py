"""Recompute a point-in-time development report without any model calls."""

import re
from collections import Counter
from datetime import datetime, timezone
from math import ceil, comb, sqrt
from pathlib import Path

import numpy as np

from xbench_l.dev_common import digest, lines
from xbench_l.dev_prepare import BATCH
from xbench_l.dev_sources import D, read, write
from xbench_l.dev_status import entries

REPORT = Path("experiments/ram_vnext/g20261214/WS_DEV_BUILD.md")


def when(t):
    return datetime.fromisoformat(t["time"]).timestamp()


def wilson(k, n):
    z = 1.96
    center = (k + z * z / 2) / (n + z * z)
    half = z * sqrt(k * (1 - k / n) + z * z / 4) / (n + z * z)
    return (max(0, center - half) if k else 0), min(1, center + half)


def interval(k, n):
    if not n:
        return "pending"
    lo, hi = wilson(k, n)
    return f"{k}/{n} ({k / n:.1%}, {lo:.1%}–{hi:.1%})"


def quant(ns):
    return (
        " / ".join(f"{v:,.0f}" for v in np.percentile(ns, [0, 10, 50, 90, 100]))
        if ns
        else "pending"
    )


def ratio_ci(rows, a, b):
    if not rows or sum(r[b] for r in rows) == 0:
        return "pending"
    ab = np.array([[r[a], r[b]] for r in rows])
    rng = np.random.default_rng(20261214)
    xx = ab[rng.integers(len(ab), size=(10000, len(ab)))].sum(axis=1)
    ok = xx[:, 1] > 0
    lo, hi = np.percentile(xx[ok, 0] / xx[ok, 1], [2.5, 97.5])
    return f"{ab[:, 0].sum() / ab[:, 1].sum():.3f} [{lo:.3f}, {hi:.3f}]"


def first_model(k, p):
    return sum(
        w * sum(comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k, n + 1))
        for w, n in [(1 / 6, 6), (5 / 6, 10)]
    )


def report():
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    raw = list(lines(D / "corpus.jsonl"))
    cores = read(D / "cores.json")
    done = set(read(D / "split.json")["fully_processed"])
    supply = read(D / "supply.json")
    audit = read(D / "audit.json")
    assert audit["corpus_sha256"] == digest((D / "corpus.jsonl").read_text())
    checked = [read(f) for f in BATCH.glob("*/checks/*.json")]
    rejected = [q for f in BATCH.glob("*/pre_x5.jsonl.rejects.jsonl") for q in lines(f)]
    bench = list(lines(D / "bench.jsonl"))
    graded = list(lines(D / "scores.jsonl"))
    pairs = [q for f in BATCH.glob("*/pre_x5.jsonl.pairs.jsonl") for q in lines(f)]
    pre = [q for f in BATCH.glob("*/pre_x5.jsonl") for q in lines(f)]
    res = {r["id"]: r for r in entries(D / "responses.jsonl")}
    calls = list(entries(D / "calls.jsonl"))
    charges = Counter()
    for c in calls:
        n = max(1, res.get(c["id"], {}).get("turns") or 1)
        match = re.search(r"DEV(?:DC|SE)\d\d", c["job"])
        charges[match[0] if match else "grading"] += n
    cost = sum(charges.values())
    wall = max(map(when, res.values())) - min(map(when, calls))
    rows = []
    for env in raw:
        e = env["env_id"]
        docs = env["meta"]["docs"]
        qs = [q for q in bench if q["conv"] == e]
        envpairs = [q for q in pairs if q["conv"] == e]
        survivors = {q["qid"] for q in pre if q["conv"] == e}
        final = {q["qid"]: q for q in checked if q["conv"] == e}
        certified = (
            len(envpairs) == comb(len(cores[e]), 2)
            # v3 n_admitted omits rows checkpointed before a restart.
            and all(
                tuple(q["pair"]) in {tuple(p["pair"]) for p in envpairs}
                for q in pre
                if q["conv"] == e
            )
            and final.keys() == survivors
            and {q["qid"] for q in qs}
            == {k for k, q in final.items() if not q.get("rejected")}
        )
        assert certified or e not in done
        marks = [g for g in graded if g["qid"] in {q["qid"] for q in qs}]
        scores = {
            m: [g["grade"] for g in marks if g["mode"] == m] for m in ("floor", "gold")
        }
        checks = [
            q
            for q in checked
            if q["conv"] == e and q["certification"].get("independence")
        ]

        def loss(q, core):
            return any(
                (d in cores[e]) == core and v != "NO"
                for d, (v, _) in q["certification"]["independence"]["checks"].items()
            )

        valid = [
            q
            for q in checks
            if len(q["certification"]["independence"]["checks"]) == len(docs) - 2
        ]
        rows.append(
            dict(
                env=e,
                source=docs[0]["host"],
                family=e[3:5],
                topic=docs[0]["topic"],
                tokens=env["meta"]["tokens"],
                core_tokens=env["meta"]["core_tokens"],
                cores=len(cores[e]),
                threads=len(docs),
                tried=len(envpairs),
                complete=certified,
                validated=e in done,
                floor=sum(scores["floor"]),
                n_floor=len(scores["floor"]),
                gold=sum(scores["gold"]),
                n_gold=len(scores["gold"]),
                cert=len(qs),
                unique=len({tuple(q["pair"]) for q in qs}),
                calls=charges[e],
                checked=len(checks),
                valid=len(valid),
                filler_checks=len(valid) * (len(docs) - len(cores[e])),
                filler_flags=sum(
                    v != "NO"
                    for q in valid
                    for d, (v, _) in q["certification"]["independence"][
                        "checks"
                    ].items()
                    if d not in cores[e]
                ),
                filler_loss=sum(loss(q, False) for q in valid),
                core_loss=sum(loss(q, True) for q in valid),
            )
        )
    complete = len(done) == 60
    # Partial cohorts overrepresent fast-to-finish, low-proposal hosts.
    cohort = set()
    for path in BATCH.glob("*/plan.json"):
        members = set(read(path)["cores"])
        if members <= {r["env"] for r in rows if r["complete"]}:
            cohort.update(members)
    for r in rows:
        r["complete"] = r["env"] in cohort
    write(
        D / "measurements.json",
        dict(time=now, charges=charges, elapsed=wall, by_env=rows),
    )
    status = "All 60 environments processed" if complete else "Build in progress"
    md = [
        f"""# G-2026-12-14 · XBench-L development build

**{status} · {now}.** Development only. Nothing in this collection may enter test, including failed candidates, reserves, extra questions or exposed forum listings. The prior 12-environment, 29-question pilot remains a separate development stratum, excluded from recipe estimates. Nothing is sealed. This is a diagnostic for Stage A sizing. It does not certify a test gate or constitute a preregistration.

{len(raw)}/60 environments staged across {len(set(r["source"] for r in rows))} sites with {sum(r["tokens"] for r in rows):,} tokens. {len(cohort)} environments have finished certification and {len(done)} have finished reader validation. {len(pairs)}/560 pairs complete through X4, {len(pre)} pre-X5 survivors, {len(checked)} with final checks recorded. The exported checkpoint has **{len(bench)} certified questions** including {sum(q["extra"] for q in bench)} flagged extras. Current charges **{cost:,}/9,000** including {charges["grading"]} blind grading calls. {len(calls) - len(res)} requests lack a recorded outcome at this snapshot. The live ledgers can advance between report checkpoints. See `xbench_l/RUNBOOK.md`.

## Observed environments

| Family | Envs | Sites | Cores | Fillers | Root dates UTC | Total tokens, min / p10 / median / p90 / max | Core tokens, same quantiles |
|---|---:|---:|---:|---:|---|---|---|"""
    ]
    both = {}
    for fam in ("SE", "DC", "All"):
        rs = [r for r in rows if fam in (r["family"], "All")]
        dates = [
            d["published"]
            for e in raw
            if fam in (e["env_id"][3:5], "All")
            for d in e["meta"]["docs"]
        ]
        both[fam] = rs
        md.append(
            f"| {fam} | {len(rs)} | {len(set(r['source'] for r in rs))} | {sum(r['cores'] for r in rs)} | {sum(r['threads'] - r['cores'] for r in rs)} | {min(dates)} to {max(dates)} | {quant([r['tokens'] for r in rs])} | {quant([r['core_tokens'] for r in rs])} |"
        )
    md.append("""
The token counter sums independent Qwen3.5-9B tokenizer encodings of `[turn_id] text\\n` without specials, using the v2.1 tokenizer digest. Within each family every sixth slot uses four cores and the rest use five. This gives 560 pairs, leaving room for complement checks and grading under the call limit. Prefer newer candidates, anchor the core on common title words, secondary tags and speakers, add whole same-tag or same-category threads, then shuffle deterministically by environment and document digest. Recount after environment-wide pseudonymisation and extend until ≥100K. No core flags are in the reader-facing questions or turns.

## Yield and uncertainty

| Family | All pairs through certification | ≥3 pairs, Wilson 95% | ≥5 pairs, Wilson 95% | Build calls / certified, cluster 95% | Filler losses / valid screens, cluster 95% |
|---|---:|---|---|---|---|""")
    for fam, rs in both.items():
        rr = [r for r in rs if r["complete"]]

        def share(k):
            return interval(sum(r["unique"] >= k for r in rr), len(rr))

        md.append(
            f"| {fam} | {len(rr)} | {share(3)} | {share(5)} | {ratio_ci(rr, 'calls', 'cert')} | {ratio_ci(rr, 'filler_loss', 'valid')} |"
        )
    valid = sum(r["valid"] for r in rows)
    counts4 = Counter(r["cores"] for r in rows if r["complete"])
    countdetail = " ".join(
        f"{n}-core hosts reached three on {sum(r['unique'] >= 3 for r in rows if r['complete'] and r['cores'] == n)}/{counts4[n]} attempts."
        for n in sorted(counts4)
    )
    if countdetail:
        md.append("\n" + countdetail)
    filler = sum(r["filler_loss"] for r in rows)
    lost = Counter(q["rejected"].split(" ")[0] for q in rejected)
    lost.update(q["rejected"] for q in checked if q.get("rejected"))
    counts = ", ".join(f"{k} {v}" for k, v in sorted(lost.items()))
    md.append(f"""
The yield table includes whole batches only. It requires a disposition on every planned pair and an exported result for every X4 survivor. Reader validation can finish later. Two resumed pairs (SE01 plan indices 16 and 24) had already saved one admission each. Raw v3 n_admitted counts only admissions since restart. Use the complete pre-X5 question IDs for cumulative yield. The numerator counts distinct successful pairs, so two questions from one pair count once. The first question on each of the first three successful pairs in the seeded plan is primary. Retain and validate all others. Ratios use a 10,000-draw environment bootstrap with seed 20261214, dropping draws with zero denominator. Build calls include failed hosts, retries, X5 and independence, excluding blind validation. Intervals describe this convenience sample and ignore between-site dependence and selection effects. A bootstrap with no observed failures collapses to zero and cannot establish a zero population rate.

Across available checkpoints, {len(rejected) + len(pre)} proposals have an X0–X4 disposition. Rejections by first failing gate include {counts}. Among {valid} complete independence screens after X5, {filler} flagged a filler as sufficient or uncertain ({interval(filler, valid)} Wilson, ignoring clustering), {sum(r["core_loss"] for r in rows)} flagged another core and {sum(r["checked"] - r["valid"] for r in rows)} additional screens were unusable. X5 additions or contradictions are separate and may already remove problematic fillers. No rule was tuned on reader outcomes.

At thread level, {sum(r["filler_flags"] for r in rows):,} of {sum(r["filler_checks"] for r in rows):,} filler-question checks in complete screens returned YES or UNCERTAIN. Including unusable screens, the share lost at the extra gate was {interval(sum(r["checked"] for r in rows) - sum(not q.get("rejected") for q in checked), sum(r["checked"] for r in rows))} (Wilson 95%). Repeated omissions of interior threads occurred on both attempts in the same partition (e.g. calls 305 and 310, 1248 and 1257). Calls 1251 and 1280 substituted turn IDs for thread IDs. These responses fail closed. The X5 addition in `x3-DEVSE09-p16-0` concerned missing scope in an FFT answer. This distinction matters when estimating how much new material is needed.

## Qwen validation

| Family | No context | Gold 101 | Gold 202 | Gold 303 | Gold pooled |""")
    md.append("|---|---|---|---|---|---|")
    for fam in both:

        def result(mode, seed=None):
            a = [
                r["grade"]
                for r in graded
                if r["mode"] == mode
                and (seed is None or r["seed"] == seed)
                and (fam == "All" or "DEV" + fam in r["qid"])
            ]
            return f"{sum(a)}/{len(a)} ({sum(a) / len(a):.1%})" if a else "pending"

        md.append(
            "| "
            + fam
            + " | "
            + " | ".join(
                [result("floor")] + [result("gold", s) for s in (101, 202, 303, None)]
            )
            + " |"
        )
    gold = [r["grade"] for r in graded if r["mode"] == "gold"]
    sampled = [r for r in rows if r["n_floor"]]
    primary = {q["qid"] for q in bench if not q["extra"]}
    md.append("""
| Proposed kind | Certified incl. extras | Floor correct / scored | Gold correct / scored | Gold misses on all seeds |
|---|---:|---:|---:|---:|""")
    for kind in sorted({q["kind"] for q in bench}):
        identifiers = {q["qid"] for q in bench if q["kind"] == kind}
        marks = [g for g in graded if g["qid"] in identifiers]
        floor = [g["grade"] for g in marks if g["mode"] == "floor"]
        oracle = [g for g in marks if g["mode"] == "gold"]
        misses = Counter(g["qid"] for g in oracle if not g["grade"])
        md.append(
            f"| {kind} | {len(identifiers)} | {sum(floor)}/{len(floor)} | {sum(g['grade'] for g in oracle)}/{len(oracle)} | {sum(v == 3 for v in misses.values())} |"
        )
    if gold:
        clipped = sum(
            g["grade"] for g in graded if g["mode"] == "gold" and not g["over_draft"]
        )
        over = {g["qid"] for g in graded if g["mode"] == "gold" and g["over_draft"]}
        lengths = Counter(g["mode"] for g in graded if g["finish"] == "length")
        md.append(f"""
The number of questions with gold inputs above 3,328 tokens was {len(over)}. Counting every oversize input as a miss would give {clipped}/{len(gold)} ({clipped / len(gold):.1%}) without changing any scores. The length limit affected {lengths["floor"]} floor outputs and {lengths["gold"]} gold outputs. The judge saw each response as returned.""")
    md.append(f"""
Across {len(sampled)} environments with blind grades, the pooled environment-bootstrap 95% intervals are {ratio_ci(sampled, "floor", "n_floor")} for floor and {ratio_ci(sampled, "gold", "n_gold")} for gold. Floor counts once per question. Gold counts three times per question. Among primary items alone, the corresponding counts (Wilson 95%, ignoring repeated measures) are {" and ".join(interval(sum(a), len(a)) for a in ([g["grade"] for g in graded if g["qid"] in primary and g["mode"] == m] for m in ("floor", "gold")))}.""")
    decision = (
        ("meets" if sum(gold) >= 0.8 * len(gold) else "misses")
        if complete
        else "has not yet been evaluated on the full set against"
    )
    if not complete and gold:
        md.append(
            f"\nThe partial gold result is {abs(sum(gold) / len(gold) - 0.8) * 100:.1f} percentage points {'below' if sum(gold) < 0.8 * len(gold) else 'at or above'} A4. Wait for both families before interpreting it."
        )
    se, dc = supply["SE"], supply["DC"]
    md.append(f"""
Gold accuracy {decision} the 80% A4 threshold. The denominator is question-seed outputs, with correlated repeats. Among {len(graded)} scored outputs, {sum(r["finish"] == "length" for r in graded)} stopped at the length limit and {sum(r["over_draft"] for r in graded)} had inputs above the draft 3,328-token limit. All support turns are retained even for longer inputs, which makes these diagnostics unsuitable for claiming a strict 4K contract. No-context is one forced best guess at temperature zero, seed 101. Gold uses the draft settings of temperature 0.1, top-p 0.95, seeds 101/202/303, the frozen reader instruction and exactly the designated full turns in document and turn order. Qwen/Qwen3.5-9B at port 8023, thinking off, 768 output tokens throughout. Blind claude-opus-5-5 sees shuffled batches of up to eight question/reference/candidate triples, using the hash-verified v2.1 rubric and strict parser. No judge-model floor or A2 human audit. The A3 5% reference is descriptive here.

## Supply after exclusions

SE uses the [publisher dump](https://archive.org/details/stackexchange) from April 2024, verified against the pilot archive index SHA-1 values. No live SE URLs were requested. Among {se["raw"]:,} open answered roots from January 2023 onward at {se["sites"]} sites, {se["before"]["threads"]:,} passed screening across {se["groups"]:,} exclusive tag groups. Assign each thread once to its highest-frequency eligible tag, ties by source order. Exclude all {se["projected"]:,} raw dev projections for future work, even unused ones. Only anonymous sizes and aggregates survive for inventory-only material. Bulk archives were removed after processing.

| SE frame | Threads | 4-core groups | 5-core groups | 85K filler equivalents | Joint 100K ceiling | Greedy packs |
|---|---:|---:|---:|---:|---:|---:|""")
    for k in ("before", "after"):
        s = se[k]
        md.append(
            "| "
            + k
            + " | "
            + " | ".join(
                f"{s[a]:,}"
                for a in (
                    "threads",
                    "cores4",
                    "cores5",
                    "filler85",
                    "ceiling",
                    "packed",
                )
            )
            + " |"
        )
    md.append(f"""
DC covers {dc["sites"]} accessible forums and {dc["groups"]:,} public categories. WS_L §4.2 excludes LLVM and four flagged template operators. KiCad was skipped after the robots content signal. Terms and robots were cached, redirects constrained and requests spaced at least two seconds per origin. Preferred quarterly and annual top listings with category supplements, June 2026 onward, 5–80 listed posts. Of {dc["fetched"]:,} inspected DC threads, {dc["threads"]:,} passed, enough for {dc["cores5"]} five-core groups or {dc["filler85"]} 85K filler equivalents and up to {dc["ceiling"]} joint packs in the downloaded material. **Zero downloaded DC threads remain eligible for test.** Independent future supply requires new collection.

For both families, require complete replies, ≥5 visible posts, ≥2 identified authors, valid parents, date/licence and rights filters, no known source or normalized body overlap and 500–22,000 stand-alone rendered tokens. Core and filler columns spend the same pool separately. For inventory sizing only, use 85K filler as a round 15K-core scenario. The joint ceiling sums the smaller of whole 100K token equivalents and six-thread groups within each bin, assuming five cores plus at least one filler. Greedy packs stop at the first complete bin. These are planning proxies because shared aliases, later exclusions and alternative tag assignments change capacity.

### Fresh forum extrapolation

The all-time category inventory has {dc["topics"]:,} topics. {dc["listed"]:,} distinct public topic listings were reserved across the frame, including {dc["only_suggested"]:,} seen only in embedded suggestions or related-topic lists. The annual model covers {dc["annual"]["categories"]} leaf categories with annual counts. Four categories without annual counts contribute no annual supply. The direct rows also include residual parent volume after subtracting the reported annual counts of immediate children, floored at zero. The annual_all sensitivity includes parents after exclusions without this deduction and can double-count subcategory totals. This annual window permits older roots than the June dev cutoff, subject to fresh screening. The separate activity sample across {dc["survey_sites"]} sites uses pages 1–5 ordered by creation date, with {dc["qualified"]:,}/{dc["sample"]:,} visible non-pinned regular topics meeting date and length criteria. Multiply the qualifying share by accepted threads or screened tokens per fetched candidate (including zeros), floor within each category. Subtract every listed ID, even older ones, in the remaining scenario. Totals are estimates, with no assertion that unsampled posts pass licensing, overlap or independence checks. The sample gives small sites similar weight to large sites, very recent threads have fewer replies, and the top-ranked threads used for estimating token mass may be unusually long. The all-time stock includes ineligible ages and serves only as a gross upper scenario.

| Frame | Topics | 5-core raw maximum | Modeled 5-core | Modeled 85K filler | Modeled joint | Half conversion | Quarter conversion |
|---|---:|---:|---:|---:|---:|---:|---:|""")
    for src, fields in (
        ("annual", ["year", "year_left"]),
        ("residual", ["direct", "direct_left"]),
        ("annual_all", ["year_left"]),
        ("stock", ["topics", "gross_left"]),
    ):
        for field in fields:
            s = dc[src][field]
            m = s.get("1", {})
            md.append(
                f"| {src if src == 'annual_all' else field} | {s['topics']:,} | {s['core5']:,} | {m.get('core5', 'pending')} | {m.get('filler85', 'pending')} | {m.get('joint', 'pending')} | {s.get('0.5', {}).get('joint', 'pending')} | {s.get('0.25', {}).get('joint', 'pending')} |"
            )
    md.append("""
The separate forum model estimates qualification within each site and uses its observed token and acceptance rates when available. Five sites without post samples use the pooled second-stage rates. `forum_capacity.jsonl` contains the breakdown. Sites with many low-volume topics can change the estimate materially.

| Per-forum conversion | 5-core groups | 85K filler equivalents | Joint packs |
|---|---:|---:|---:|""")
    for label, obj in dc["site_weighted"].items():
        md.append(
            f"| {label} | {obj['core5']:,} | {obj['filler85']:,} | {obj['joint']:,} |"
        )
    md.append(f"""
Under these site-specific rates, {dc["site_weighted"]["year_left"]["joint"]} annual leaf packs remain, or {dc["site_weighted"]["direct_left"]["joint"]} including residual parent activity. The pooled model below is a planning scenario. The two estimates share discovery bias.
""")
    projection(md, both, se, dc, wall, cost, graded, charges)
    md.append(f"""
## Audit and limitations

* The local audit resolved {audit["threads"]:,} distinct threads, {audit["turns"]:,} turns and their aliases. Zero intersections against `conv_corpus_v5_spk.jsonl` and the pilot in URLs, IDs, exact and normalized stored turns, speaker/reply-stripped bodies, full threads and environments. Normalize by NFKC, case folding and whitespace collapse. The pilot check also covers all pilot inventory URLs and exact and normalized benchmark questions and joined evidence bodies. Hashes cannot rule out paraphrases, quoted fragments, unrecognized mirrors or memorization.
* Private maps are keyed by environment and source user ID, with licences, dates and links per post. Name/handle replacement applies before generation. The automated scan counted {audit["privacy"]["body_lexical_name_hits"]} author-name string matches, {audit["privacy"]["body_emails"]} email matches and {audit["privacy"]["body_mentions"]} @ matches in corpus bodies. It found {audit["privacy"]["generated_lexical_name_hits"]} author-name string matches in generated fields, which may also include ordinary words. The first match, in `x3-DEVSE11-p88-0`, was a subject adjective in “quantum-computing discussions”. Code syntax can resemble handles. In DEVSE14 and DEVSE19 the residual @ matches were Mathematica and TeX syntax and some nearby code was damaged by mention substitution. Alias collisions with ordinary words, outside names and searchable text remain risks. This is internal pseudonymised material, with no release clearance or unified licence.
* The first check of nine X4 survivors saw two X5 additions and one independence response repeatedly omit a required thread. In the first 12 SE environments, all three gold outputs missed on six questions. In seed 101 the DSP list in `x3-DEVSE09-p16-1` omitted two of the four titles in the first part. The response to `x3-DEVSE08-p59-0` described moving the front derailleur cage where the reference specifies the cable-fixing assembly. The BFS counterexample item `x3-DEVSE10-p8-1` also failed all three times. These are reader/reference disagreements, and attributing them to defective items requires review. Such misses remain in the denominator. Actor similarity, superficial paired lookups, ambiguous scope, code cleanup and missing intermediate supports merit human review.
* See `data/xbench_l_dev/` for corpus, questions, scores, pair ledgers, measurements, audit, supply, tag and category breakdowns and private exclusions. Per-attempt `calls.jsonl` joins `responses.jsonl` by ID. Count at least one per invocation plus additional reported CLI turns, including failures. {sum(not r["valid"] for r in res.values())} unusable replies so far. The CLI requests one turn with no tools. Provider-internal retries and billing cannot be independently observed. Local attempts and responses are separate. No scoring used substring matching.
""")
    md[4] = md[4].replace(
        "## Yield and uncertainty", METHOD + "\n## Yield and uncertainty"
    )
    tmp = REPORT.with_suffix(".md.tmp")
    tmp.write_text("\n".join(md))
    tmp.replace(REPORT)
    print(
        status,
        now,
        len(raw),
        "envs",
        len(done),
        "finished",
        len(pairs),
        "pairs",
        len(bench),
        "certified",
        cost,
        "charged",
    )


METHOD = """
### Certification and independence

The unchanged v3 pair builder proposes up to two carry-over, collection or divergence questions per unordered core pair. Seed 20260920 within each development batch. Claude Sonnet 5 generates. After X1 and X0 structural checks, Claude Opus 5 runs X2 single and joint probes, the X3 guess, binary judging and the X4 necessity audit. The v2 same-host dedup index is loaded. As in the pilot, the oracle also judges its own probes, a limitation for necessity claims. Use the original X5 prompt, thread rendering, model, effort and acceptance rule against **all** non-pair threads at once. Verify actual support IDs in addition to v3 prefix checks.

Then present two token-balanced batches of complete outside threads to Opus 5 with the question and reference. Require a separate single-thread sufficiency verdict and a resolving passage ID for every thread in order. Reject YES, UNCERTAIN, missing, unusable or malformed coverage, retry malformed coverage once. No lexical shortlist or clipping. Compare response input usage including caches against 55% of Qwen turn tokens as a gross truncation alarm. The checks and partition are saved per question. This is a batched gold-aware X5-style semantic screen, not isolated X2 answer-and-grade calls on each filler. The model can overlook evidence in long contexts, miss implicit deductions, copy NO labels or mix sources. An ID proves coverage of the response schema only. No labelled sensitivity study was performed. The false-negative rate is unknown and an observed zero conflict rate cannot bound it.
"""


def projection(md, both, se, dc, wall, cost, graded, charges):
    md.append("""
## Scale decision and projections

Use the post-reservation greedy SE packs and modeled annual leaf DC capacity. For each family below, compare the implied **starting** environments with the available inventory, allowing attrition. Neither a favorable volume estimate nor a point yield is an assurance of feasibility.

| Family | Source of yield | Start capacity | P(≥3) | Starts for 360 × 3 | P(≥5) | Starts for 320 × 5 |
|---|---|---:|---:|---|---:|---|""")
    params = {}
    capacities = {}
    for fam, rate, build_rate in [("SE", 11 / 25, 269 / 25), ("DC", 13 / 25, 316 / 25)]:
        rs = both[fam]
        rr = [r for r in rs if r["complete"]]
        cap = (
            se["after"]["packed"]
            if fam == "SE"
            else dc["annual"]["year_left"].get("1", {}).get("joint")
        )
        capacities[fam] = cap
        # For an unfinished family show the previous pilot after an explicit stress discount.
        if rr:
            y = {k: sum(r["unique"] >= k for r in rr) / len(rr) for k in (3, 5)}
            basis = f"{len(rr)} finished hosts"
            c = sum(r["calls"] for r in rr) / len(rr)
            blind = (
                charges["grading"]
                / max(1, len(graded) / 4)
                * (sum(r["cert"] for r in rr) / len(rr))
            )
        else:
            y = {k: first_model(k, rate * 0.75) for k in (3, 5)}
            basis = "pilot scenario"
            c = (560 / 60) * (build_rate + 2 * 0.65)
            blind = (560 / 60) * 0.65 * 4 / 8

        def assess(target, k):
            if not y[k]:
                return "unbounded"
            n = ceil(target / y[k])
            if cap is None:
                return f"{n}, pending"
            return f"{n}, " + ("fits" if n <= cap else "short")

        md.append(
            f"| {fam} | {basis} | {cap if cap is not None else 'pending'} | {y[3]:.1%} | {assess(360, 3)} | {y[5]:.1%} | {assess(320, 5)} |"
        )
        params[fam] = dict(
            y=y,
            c=c,
            blind=blind,
            t=np.mean([r["threads"] for r in rs]),
            m=np.mean([r["cores"] for r in rs]),
        )
    for fam in params:
        rs = [r for r in both[fam] if r["complete"]]
        if not rs:
            continue
        lower = {
            k: wilson(sum(r["unique"] >= k for r in rs), len(rs))[0] for k in (3, 5)
        }
        retained = [int(capacities[fam] * lower[k]) for k in (3, 5)]
        md.append(
            f"\nApplying the lower Wilson endpoints to {fam} alone gives {retained[0]} qualifying environments at three questions or {retained[1]} at five. This is a sensitivity calculation at fixed supply, with no adjustment for dependence across sites."
        )
    if all(capacities.values()):
        need = []
        for k, target in ((3, 360), (5, 320)):
            goals = [f"{fam} {target / cap:.1%}" for fam, cap in capacities.items()]
            per = [f"{fam} {target / 2 / cap:.1%}" for fam, cap in capacities.items()]
            need.append(
                f"For {target} × {k}, a single family must qualify "
                + ", ".join(goals)
                + ". An even split requires "
                + ", ".join(per)
                + "."
            )
        md.append(
            "\n"
            + " ".join(need)
            + " A requirement above 100% exceeds the frame even before certification. The thresholds refer to supply alone. They do not establish power. Even 1,000 questions at three per host would need 167 qualifying Discourse environments in a balanced split, beyond the annual leaf estimate.\n"
        )
    residual = dc["residual"]["direct_left"].get("1", {}).get("joint")
    if residual:
        joint = [
            sum(
                n * params[f]["y"][k]
                for n, f in [(capacities["SE"], "SE"), (residual, "DC")]
            )
            for k in (3, 5)
        ]
        md.append(
            f"With residual parent contributions the forum estimate rises to {residual} starts. An even 360 × 3 would then need {180 / residual:.1%} DC yield and an even 320 × 5 would need {160 / residual:.1%}. If a future design allows an uneven mix, the point model with this extra supply gives about {joint[0]:.0f} hosts at three pairs or {joint[1]:.0f} at five. Treat this as sensitivity to the category model, pending independent collection."
        )
    weighted = dc["site_weighted"]["direct_left"]["joint"]
    if weighted:
        md.append(
            f"\nUsing the site-specific residual estimate of {weighted}, the balanced designs would require {180 / weighted:.1%} and {160 / weighted:.1%} DC success respectively. The modeled annual leaf frame alone is short even with perfect DC success."
        )
    if all(r["complete"] for r in both["All"]):
        for k, target in ((3, 360), (5, 320)):
            outcomes = []
            for fam, cap in (("SE", capacities["SE"]), ("DC", weighted)):
                rr = both[fam]
                lower = wilson(sum(r["unique"] >= k for r in rr), len(rr))[0]
                mid = int(params[fam]["y"][k] * cap)
                low = int(lower * cap)
                conclusion = (
                    "fits at the lower endpoint"
                    if low >= target // 2
                    else "fits at the point estimate only"
                    if mid >= target // 2
                    else "falls short at the point estimate"
                )
                outcomes.append(
                    f"{fam} supplies about {mid} qualifying environments ({low} at the lower yield endpoint) and {conclusion}"
                )
            md.append(
                f"\nFor an even {target} × {k} using the larger forum frame, "
                + ". ".join(outcomes)
                + "."
            )
    md.append("""
| Questions | Target per host | Retained hosts | Starts SE + DC | Core + filler threads | Paid build + grading calls | Model workflow hours |
|---:|---:|---:|---:|---:|---:|---:|""")
    for count, k in ((1000, 3), (1600, 3), (1600, 5)):
        target = ceil(count / k)
        if not all(p["y"][k] for p in params.values()):
            md.append(
                f"| {count} | {k} | {target} | No finite estimate at observed yield | — | — | — |"
            )
            continue
        n = [
            ceil(t / p["y"][k])
            for t, p in zip((ceil(target / 2), target // 2), params.values())
        ]

        def total(key):
            return ceil(sum(a * p[key] for a, p in zip(n, params.values())))

        calls = total("c") + total("blind")
        md.append(
            f"| {count} | {k} | {target} | {n[0]} + {n[1]} | {total('m'):,} + {total('t') - total('m'):,} | {total('c'):,} + {total('blind'):,} | {calls * wall / cost / 3600:,.1f} |"
        )
    md.append(f"""
Balanced families with whole hosts, expected starts rounded up separately. Thread totals count selected cores and fillers on all starts, before possible source attrition. Charge all pairs and validate extras. At {cost:,} charges over {wall / 3600:.2f} h, including pauses and local validation so far, use {wall / cost:.2f} elapsed seconds per charge. Up to 12 concurrent generation/gate workers, 8 complement and 4 local or blind workers. Discovery, source review, separate judge panel, human audit, sealing and contingency are excluded. Model-only time assumes unchanged throughput and workload mix.

Until a family has finished hosts, its rows are explicitly hypothetical. Take pilot productive pairs (SE 11/25, DC 13/25), multiply by 0.75 as a stress assumption for fillers, use independent binomial tails for six or ten pairs with weights 1/6 and 5/6, and charge pilot calls per pair plus two extra screens per survivor and half a grading call per survivor, assuming 0.65 survivors per pair. These scenarios do not estimate observed yield. As each family finishes, replace with empirical host shares and average calls per start. Sparse strata and shared cores limit transport. Do not lock a size from partial rows. Compare the lower Wilson endpoint with required starts before committing to a design.
""")


if __name__ == "__main__":
    report()
