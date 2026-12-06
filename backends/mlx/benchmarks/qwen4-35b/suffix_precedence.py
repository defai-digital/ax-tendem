"""Test whether a trained suffix should take precedence over a conflicting local copy."""

import argparse
import json
from pathlib import Path

from suffix_student import WIDTH, digest, prepare, replay, write

SUFFIX = "b7ced2a863e194f4805a9694f8daf97f5833e837bea1c7e447ad24500484d26d"


RECEIPTS = {
    "validation": "efa7a518b56d4e4222aad815a1691070b94e300ece259cab267bba5a7c35a2da",
    "test": "c53c6fc5201a8acf6ff5285575bdf2c78ad62279bbff0efb40441a1b05b830a1",
    "confirmation": "da0e47f382021a0c7f79407b97b8a56a11a0b1ba5796d03bc2c6abfafb475ffe",
}


def metrics(steps, table, width):
    preferred = {key: token for key, token in table.items() if len(key) >= width}
    counts = replay(steps, table, preferred=preferred)
    return {
        "rounds": counts["rounds"],
        "rejected": counts["proposed"] - counts["accepted"],
        "accepted": counts["accepted"],
        "proposed": counts["proposed"],
    }


def run(model, output):
    if digest(model / "suffix.json") != SUFFIX:
        raise ValueError("expected the v0.3.40 table")
    entries = json.loads((model / "suffix.json").read_bytes())["entries"]
    table = {tuple(k): v for k, v in entries}
    data = {}
    for split in ("validation", "test", "confirmation"):
        path = model / (split + ".json")
        if digest(path) != RECEIPTS[split]:
            raise ValueError(f"expected the v0.3.40 {split} receipt")
        rec = json.loads(path.read_bytes())
        steps = prepare(zip(rec["requests"], rec["output_ids"], strict=True))
        current = metrics(steps, table, WIDTH + 1)
        if split == "validation":
            grid = {w: metrics(steps, table, w) for w in range(1, WIDTH + 2)}
            selected = min(
                grid, key=lambda w: (grid[w]["rounds"], grid[w]["rejected"], -w)
            )
        data[split] = {
            "current": current,
            "candidate": metrics(steps, table, selected),
            "source_sha256": digest(model / (split + ".json")),
        }
    passed = all(
        data[s]["candidate"]["rounds"] < data[s]["current"]["rounds"]
        and data[s]["candidate"]["rejected"] <= data[s]["current"]["rejected"]
        for s in ("test", "confirmation")
    )
    write(
        output,
        {
            "validation_grid": grid,
            "min_override_width": selected,
            "panels": data,
            "passed": passed,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    run(**vars(p.parse_args()))
