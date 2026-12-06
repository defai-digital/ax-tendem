"""Reconcile width-four/eight target timings at the same prefix and candidate IDs."""

import argparse
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import panel

STAGES = (
    "draft_setup",
    "draft_forward",
    "verify_setup",
    "target_forward",
    "commit_and_update",
)


def reconcile(response, events, width):
    n = response["rounds"]
    output = response["output"]
    if n < 1 or len(output) != 64 or len(events) not in (n, n + 1):
        raise ValueError("incomplete stage clock capture")
    history = [events[0]["draft"][0]]
    hist = Counter()
    seen = {}
    for event in events[:n]:
        draft, accepted, bonus, ms = (
            event[k] for k in ("draft", "accepted", "bonus", "ms")
        )
        if (
            len(draft) != width
            or not 0 <= accepted < width
            or history[-1] != draft[0]
            or event["rid"] != response["rid"]
            or len(history) >= len(output)
            or any(type(t) is not int or not 0 <= t < 248320 for t in [*draft, bonus])
            or len(ms) != len(STAGES)
            or not all(math.isfinite(x) and x >= 0 for x in ms)
            or min(ms[1], ms[3]) <= 0
        ):
            raise ValueError("invalid draft or stage time")
        if accepted + 1 < width and draft[accepted + 1] == bonus:
            raise ValueError("rejected prediction equals the verifier bonus")
        key = (response["rid"], tuple(history), tuple(draft[:4]))
        seen[key] = ms
        hist[accepted] += 1
        history.extend([*draft[1 : accepted + 1], bonus])
    if (
        history[: len(output)] != output
        or hist != Counter({k: v for k, v in enumerate(response["histogram"]) if v})
        or (len(events) > n and history[-1] != events[n]["draft"][0])
    ):
        raise ValueError("stage clock capture cannot reproduce the response")
    return seen


def summary(values):
    rows = list(values)
    if not rows:
        raise ValueError("no measurements on matched prefixes")
    summed = [sum(col) for col in zip(*rows, strict=True)]
    return {
        "rounds": len(rows),
        "mean_ms": dict(zip(STAGES, [v / len(rows) for v in summed], strict=True)),
        "target_forward_fraction": summed[3] / sum(summed),
    }


def analyze(folder):
    runs = defaultdict(list)
    hashes = {}
    requests = None
    for i, width in enumerate((4, 8, 8, 4)):
        src = folder / f"ranked-{i}-w{width}.json"
        path = src.with_suffix(".log")
        hashes[src.name] = panel.digest(src)
        hashes[path.name] = panel.digest(path)
        records = defaultdict(list)
        for line in path.read_text().splitlines():
            if "AX_VERIFY_CLOCK {" in line:
                event = json.loads(line.split("AX_VERIFY_CLOCK ", 1)[1])
                records[event["rid"]].append(event)
        responses = json.loads(src.read_bytes())
        ids = {r["rid"] for r in responses}
        if (
            len(responses) != 8
            or len(ids) != 8
            or (requests is not None and ids != requests)
            or ids != records.keys()
        ):
            raise ValueError("mismatched clock prompts")
        requests = ids
        rows = {}
        for r in responses:
            rows.update(reconcile(r, records[r["rid"]], width))
        runs[width].append(rows)
    common = set.intersection(*(set(r) for pair in runs.values() for r in pair))
    result = {}
    for width, pair in runs.items():
        result[str(width)] = {
            "all_per_launch": [summary(r.values()) for r in pair],
            "matched_per_launch": [summary(r[k] for k in sorted(common)) for r in pair],
        }
    return {
        "matched_requests": len({k[0] for k in common}),
        "matched_round_prefixes": len(common),
        "widths": result,
        "sha256": hashes,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    print(json.dumps(analyze(p.parse_args().directory), indent=2))
