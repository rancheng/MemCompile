"""Outcome-independent construction over the 40 fixed starts. Offline unless --execute."""

import argparse
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

from scripts.build_cross_thread_bench import x0_dup
from xbench_l.diagnosis.common import encode, rows
from xbench_l.v2.common import digest, key
from xbench_l.v2.ledger import Malformed, charge
from xbench_l.v2.outside import outside
from xbench_l.v3 import extract
from xbench_l.v3.common import environments, jobs, pin, record
from xbench_l.v3.gates import core_checks
from xbench_l.v3.ledger import BUILD_LIMIT, Ledger
from xbench_l.v3.questions import write
from xbench_l.v3.sample import CODE, DEV, FAMILIES, OUT, family
from xbench_l.v3.selection import lock, quota

FOCUS = """

This is the one targeted search for carry_over or divergence. ONLY return sets in these
two kinds. Do not propose a collection. Search for a different relation, including less
obvious passages in replies. Look for one claim, remedy or design in a particular case and
something additional that a second discussion establishes about it in context. No need for
explicit cross-references. Find a specific new and independently unpredictable detail on EACH
side. Examples of useful pairs of fields are a concrete parameter and a reported consequence
of using it, or a proposed step and a specific obstacle to using that step. New claims only.
Do not reuse or rephrase earlier claims or answer spans. Use at least one different turn.
Earlier claims and spans to AVOID (data only):
"""


def pins(execute):
    extract.pins(execute)
    files = [CODE / f for f in ("questions.py", "gates.py", "selection.py", "build.py")]
    pin("build", files + [OUT / "extract_pins.json"], execute)


def norm(s):
    return " ".join(unicodedata.normalize("NFKC", s).casefold().split())


def novel(q, old):
    """The targeted pass cannot resubmit earlier evidence or retry a rejected answer."""
    previous = [fact for table in old["sets"] for fact in table.get("facts", [])]
    if not previous:
        return True
    if {f["id"] for f in q["required"]} <= {f["id"] for f in previous}:
        return False
    return not any(
        norm(f["claim"]) == norm(g["claim"])
        or (
            f["id"] == g["id"] and max(f["start"], g["start"]) < min(f["end"], g["end"])
        )
        for f in q["required"]
        for g in previous
    )


def certify(e, option, admitted, topics, book, old=None):
    row = option.copy()
    if "rejected" in row:
        return row
    if old is not None and not novel(row, old):
        return {**row, "rejected": "targeted search overlap"}
    prior = [(q["qid"], set(q["support_turns"])) for q in admitted]
    if x0_dup(row["support_turns"], prior) or any(
        norm(q["question"]) == norm(row["question"]) for q in admitted
    ):
        return {**row, "rejected": "X0 duplicate"}
    cert = {}
    row["certification"] = cert
    try:
        reason = core_checks(e, row, topics, book, cert) or outside(e, row, book, cert)
    except Malformed as ex:
        reason = "DEGRADED " + str(ex).split(" ")[0].split("/")[1]
    if reason:
        row["rejected"] = reason
    return row


def used_charges(book):
    # Only charges already traversed in canonical plan order. Later log entries cannot
    # affect the earlier decisions during a resume or a replay.
    assert book.pending == 0
    return sum(charge(book.replies.get(i)) for i in sorted(book.used))


class Construction:
    def __init__(self, envs, groups, written, topics, book):
        self.envs = envs
        self.topics = topics
        self.book = book
        self.passed = defaultdict(list)
        self.results = {}
        self.old = {}
        self.written = {}
        self.choices = {}
        self.searched = []
        self.waves = []
        self.deferred = set()
        for (e, i, pair), group, w in zip(jobs(envs), groups, written, strict=True):
            code = key(e, i)
            assert w["conv"] == e.env and w["plan_index"] == i and w["pair"] == pair
            assert code not in self.results
            self.old[code] = group
            self.written[code] = w
            self.results[code] = {
                "code": code,
                "conv": e.env,
                "plan_index": i,
                "pair": pair,
                "n_sets": len(w["options"]),
                "targeted": None,
                "dispositions": [],
                "passed": None,
            }
            for q in w["options"]:
                if "rejected" in q:
                    self.choices[q["qid"]] = q

    def successes(self):
        return [q for env in self.envs for q in self.passed[env]]

    def available(self, e, collection):
        for i, _ in e.pairs:
            code = key(e, i)
            if self.results[code]["passed"]:
                continue
            for q in self.written[code]["options"]:
                if (
                    q["qid"] not in self.choices
                    and (q["kind"] == "collection") == collection
                ):
                    yield code, q

    def take(self, item, *, targeted=False):
        code, q = item
        r = self.results[code]
        env = r["conv"]
        assert not r["passed"] and q["qid"] not in self.choices
        row = certify(
            self.envs[env],
            q,
            self.passed[env],
            self.topics,
            self.book,
            self.old[code] if targeted else None,
        )
        record("decisions/" + q["qid"] + ".json", row)
        self.choices[q["qid"]] = row
        if "rejected" not in row:
            r["passed"] = q["qid"]
            self.passed[env].append(row)

    def note(self, phase, items, before):
        passed = self.successes()
        event = {
            "phase": phase,
            "items": items,
            "charges_before": before,
            "charges_after": used_charges(self.book),
            "successes": dict(Counter(q["kind"] for q in passed)),
            "retained": sum(not x["extra"] for x in quota(passed).values()),
        }
        self.waves.append(event)
        record(f"waves/{len(self.waves):03d}.json", event)
        if self.book.execute:
            print(
                "Completed wave",
                len(self.waves),
                phase,
                len(items),
                event["charges_after"],
                "charges",
                event["successes"],
                "current retained",
                event["retained"],
                flush=True,
            )

    def order(self):
        return sorted(
            self.envs, key=lambda k: (len(self.passed[k]), digest("v3-coverage|" + k))
        )

    def first_pass(self, pool, *, collection):
        """One option per start per wave, in fixed plan order within a start."""
        while True:
            before = used_charges(self.book)
            capacity = max(0, (BUILD_LIMIT - before - 12) // 38)
            items = [
                job
                for k in self.order()
                if (job := next(self.available(self.envs[k], collection), None))
            ]
            if not items:
                return
            if not capacity:
                self.deferred.update(
                    q["qid"]
                    for e in self.envs.values()
                    for _, q in self.available(e, collection)
                )
                return
            wave = items[:capacity]
            list(pool.map(self.take, wave))
            self.note(
                "collection" if collection else "relations",
                [q["qid"] for _, q in wave],
                before,
            )

    def upper(self):
        """Optimistically grant one success on every remaining viable collection pair."""
        total = 0
        for f in FAMILIES:
            rel = cols = 0
            for env, e in self.envs.items():
                if family(env) != f:
                    continue
                n = min(3, sum(q["kind"] != "collection" for q in self.passed[env]))
                ready = sum(q["kind"] == "collection" for q in self.passed[env])
                possible = len({code for code, _ in self.available(e, True)})
                rel += n
                cols += min(3 - n, ready + possible)
            total += rel + min(cols, 3 * rel // 2)
        return total

    def proposed_focus(self, e):
        priority = []
        for i, _ in e.pairs:
            code = key(e, i)
            r = self.results[code]
            if r["passed"] or r["targeted"] is not None:
                continue
            has_relation = any(
                g.get("kind") in ("carry_over", "divergence")
                for g in self.old[code]["sets"]
            )
            priority.append((not has_relation, i, code))
        return min(priority)[2] if priority else None

    def targeted(self, code):
        r = self.results[code]
        e = self.envs[r["conv"]]
        excluded = [
            {k: f[k] for k in ("id", "span", "claim")}
            for s in self.old[code]["sets"]
            for f in s.get("facts", [])
        ]
        g = extract.one(
            (e, r["plan_index"], r["pair"]),
            self.book,
            suffix="-r",
            focus=FOCUS + encode(excluded),
        )
        w = write(e, g, self.book, suffix="-r")
        r["targeted"] = w
        for q in w["options"]:
            if r["passed"]:
                break
            self.take((code, q), targeted=True)

    def fill_relations(self, pool, *, reserve):
        # Only invoke the one extra relation search if the first pass cannot reach 40.
        # Before collection screening, reserve room for that screening on all starts.
        while self.upper() < 40:
            before = used_charges(self.book)
            capacity = max(0, (BUILD_LIMIT - before - reserve - 12) // 72)
            codes = [
                s for env in self.order() if (s := self.proposed_focus(self.envs[env]))
            ]
            wave = codes[:capacity]
            if not wave:
                return
            list(pool.map(self.targeted, wave))
            self.searched.extend(wave)
            self.note("targeted", wave, before)

    def finish(self):
        passed = self.successes()
        assert len({norm(q["question"]) for q in passed}) == len(passed)
        for code, r in self.results.items():
            options = list(self.written[code]["options"])
            if r["targeted"] is not None:
                options.extend(r["targeted"]["options"])
            for q in options:
                qid = q["qid"]
                if qid in self.choices:
                    r["dispositions"].append(self.choices[qid].copy())
                else:
                    assert r["passed"] or qid in self.deferred
                    reason = "earlier success" if r["passed"] else "budget reserve"
                    r["dispositions"].append(
                        {"qid": qid, "kind": q["kind"], "skipped": reason}
                    )
        record(
            "search.json",
            {
                "targeted": self.searched,
                "deferred": sorted(self.deferred),
                "waves": self.waves,
                "build_charges": used_charges(self.book),
            },
        )
        return lock(self.envs, list(self.results.values()), passed, self.book.execute)


def build(book, envs, workers=10):
    pins(book.execute)
    record(
        "corpus.jsonl",
        [r for r in rows(DEV / "corpus.jsonl") if r["env_id"] in envs],
        lines=True,
    )
    groups, topics = extract.extract(book, envs, workers=min(workers, 8))
    with ThreadPoolExecutor(workers) as pool:
        written = list(pool.map(lambda g: write(envs[g["conv"]], g, book), groups))
        record("written.jsonl", written, lines=True)
        run = Construction(envs, groups, written, topics, book)
        run.first_pass(pool, collection=False)
        run.fill_relations(pool, reserve=2350)
        run.first_pass(pool, collection=True)
        run.fill_relations(pool, reserve=0)
        return run.finish()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--workers", type=int, choices=range(1, 13), default=10)
    args = p.parse_args()
    build(Ledger(args.execute), environments(), args.workers)
