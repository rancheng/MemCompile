"""Offline A2 comparison data from the pinned Stage 2 physical judge panels."""
import json
from pathlib import Path
import sys

from scripts import audit_stage2_test as audit
from scripts import run_stage2_test as stage
from development import checked, FIX, inputs

HISTORICAL = "outputs/xbench_v2_1/stage2_formal"
PINS = json.loads((FIX / "manifest.json").read_bytes())


def verify_instrument():
    assert stage.s.INST.uid == PINS["instrument"]
    assert stage.s.digest(json.loads((stage.s.V21_DIR / "contract.json").read_bytes())) == PINS["instrument"]
    assert stage.JUDGE["model"] == "claude-opus-5-5"
    assert stage.JUDGE["base_url"] == "http://127.0.0.1:8032/v1"
    assert stage.JUDGE["batch_size"] == 8 and stage.JUDGE["shuffle_seed"] == 20261213
    assert stage.SEEDS == (101, 202, 303)
    checked(stage.s.V21_DIR / "judge_rubric.txt", stage.JUDGE["rubric_sha256"])


def recorded(root, questions):
    verify_instrument()
    manifest = json.loads(checked(root / HISTORICAL / "complete.json", PINS["complete"]))

    def get(part):
        key = f"{HISTORICAL}/{part}"
        return checked(root / key, manifest[key])

    info = json.loads(get("d1.json"))
    assert info["d1"] == PINS["d1"] and info["instrument"] == PINS["instrument"]
    rows, arms = {}, list(stage.CAPS)
    for arm in arms:
        data = list(map(json.loads, get(f"{arm}/predictions.jsonl").splitlines()))
        rows[arm] = {(r["qid"], r["seed"]): dict(calls=[r["calls"][-1]]) for r in data}
        assert len(rows[arm]) == len(data) == 321 and all(r["arm"] == arm for r in data)
    batches = stage.batches(questions, rows)
    assert len(batches) == 442
    verdicts, attempts = {}, 0
    for i, batch in enumerate(batches):
        path = f"batches/{i:04}.jsonl"
        get(path)
        values, n, _, _ = audit.attempts(root / HISTORICAL / path, [x for _, x in batch], info["epoch"])
        attempts += n
        for ((arm, qid, seed), _), value in zip(batch, values, strict=True):
            if arm == "A2_OneShot":
                assert (qid, seed) not in verdicts
                verdicts[qid, seed] = value
    assert len(verdicts) == 321 and sum(verdicts.values()) == 196 and attempts == 455
    return verdicts


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    root = Path(sys.argv[1])
    qs, _ = inputs(root)
    data = recorded(root, qs)
    print("Stage 2 recorded A2", sum(data.values()), "/", len(data),
          "by seed", [sum(v for (_, z), v in data.items() if z == seed) for seed in stage.SEEDS])
