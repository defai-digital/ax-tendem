"""Screen a second learned token on the hypothetical, unverified first proposal."""

import argparse
from collections import Counter
import json
from pathlib import Path

from suffix_precedence import RECEIPTS, SUFFIX
from suffix_student import WIDTH, digest, lookup, prepare, replay, write


def candidates(history, copy, table, second_table):
    first = copy if copy is not None else lookup(history, table)
    if first is None or not second_table:
        return first, None
    return first, lookup((*history, first), second_table)


def measure(requests, table, width):
    second_table = {k: v for k, v in table.items() if width and len(k) >= width}
    counts = Counter(
        rounds=0, proposed=0, accepted=0, copied=0, second=0, first_miss=0, second_hit=0
    )
    for cap, steps in requests:
        pos = 0
        while pos < len(steps):
            history, copy, gold = steps[pos]
            first, second = candidates(history, copy, table, second_table)
            hit = pos + 2 < cap and first is not None and first == gold
            proposed = pos + 3 < cap and second is not None
            next_hit = (
                proposed
                and hit
                and pos + 1 < len(steps)
                and second == steps[pos + 1][2]
            )
            counts.update(
                rounds=1,
                proposed=int(pos + 2 < cap and first is not None) + int(proposed),
                accepted=int(hit) + int(next_hit),
                copied=int(pos + 2 < cap and copy is not None),
                second=int(proposed),
                first_miss=int(proposed and not hit),
                second_hit=int(next_hit),
            )
            pos += 1 + int(hit) + int(next_hit)
    return dict(counts)


def precise(counts):
    eligible = counts["second"] - counts["first_miss"]
    return eligible > 0 and counts["second_hit"] * 10 >= eligible * 9


def run(model, output):
    if digest(model / "suffix.json") != SUFFIX:
        raise ValueError("expected v0.3.40 tool table")
    table = {
        tuple(k): v
        for k, v in json.loads((model / "suffix.json").read_bytes())["entries"]
    }
    selected = 0
    panels = {}
    for split, sha in RECEIPTS.items():
        path = model / (split + ".json")
        if digest(path) != sha:
            raise ValueError(f"unexpected {split} receipt")
        rec = json.loads(path.read_bytes())
        steps = prepare(zip(rec["requests"], rec["output_ids"], strict=True))
        widths = range(WIDTH + 1) if split == "validation" else sorted({0, selected})
        rows = {w: measure(steps, table, w) for w in widths}
        if rows[0]["rounds"] != replay(steps, table)["rounds"]:
            raise ValueError("one-child control differs from released replay")
        if split == "validation":
            selected = min(
                (w for w in rows if w == 0 or precise(rows[w])),
                key=lambda w: (
                    rows[w]["rounds"],
                    rows[w]["second"] - rows[w]["second_hit"],
                    -w,
                ),
            )
        panels[split] = rows
    passed = all(
        precise(panels[s][selected])
        and 100 * panels[s][selected]["rounds"] <= 96 * panels[s][0]["rounds"]
        for s in ("test", "confirmation")
    )
    write(output, {"selected_width": selected, "passed": passed, "panels": panels})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("model", "output"):
        parser.add_argument("--" + k, type=Path, required=True)
    run(**vars(parser.parse_args()))
