"""Compare paired precision ablations on one GPU; resample prompts within domains."""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import panel
from paired.analyze import estimate


def analyze(directory, study):
    if study == "activations":
        order = ("w4a4", "public", "w4a16", "w4a16", "public", "w4a4")
        comparisons = (("w4a4", "public"), ("w4a4", "w4a16"), ("w4a16", "public"))
        expected_modes = {"natural": 8}
    else:
        order = ("rtn", "refined", "refined", "rtn")
        comparisons = (("refined", "rtn"),)
        expected_modes = {"natural": 24, "fixed64": 24}
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    hashes = {}
    for i, arm in enumerate(order):
        lane = "stock" if arm == "public" else "ranked"
        path = directory / f"{lane}-{i}-{arm}.json"
        hashes[path.name] = panel.digest(path)
        seen = set()
        for r in json.loads(path.read_bytes()):
            key = (r["domain"], r["id"])
            mode = r.get("mode", "natural")
            if (
                (mode, key) in seen
                or r["ns"] <= 0
                or r["meta"]["spec_verify_ct"] <= 0
                or len(r["token_ids"]) != r["meta"]["completion_tokens"]
                or not r["token_ids"]
                or (mode == "fixed64" and len(r["token_ids"]) != 64)
            ):
                raise ValueError(f"inconsistent request in {path}")
            seen.add((mode, key))
            groups[mode][key][arm].append(r)
        if any(
            sum(m == mode for m, _ in seen) != n for mode, n in expected_modes.items()
        ) or len(seen) != sum(expected_modes.values()):
            raise ValueError(f"incomplete measurement in {path}")
    result = {}
    for mode, cases in groups.items():
        if len(cases) != expected_modes[mode] or not all(
            set(rows) == set(order) and all(len(reps) == 2 for reps in rows.values())
            for rows in cases.values()
        ):
            raise ValueError("mismatched requests or repeats")
        arms = {}
        for arm in dict.fromkeys(order):
            rows = [r for pair in cases.values() for r in pair[arm]]
            tokens = sum(len(r["token_ids"]) for r in rows)
            arms[arm] = {
                "tokens": tokens,
                "rounds": sum(r["meta"]["spec_verify_ct"] for r in rows),
                "tokens_per_second": tokens * 1e9 / sum(r["ns"] for r in rows),
                "repeat_matches": sum(
                    pair[arm][0]["token_ids"] == pair[arm][1]["token_ids"]
                    for pair in cases.values()
                ),
            }
        diffs = {}
        for ax, ref in comparisons:
            stats = estimate(cases, ax, ref, 42)
            stats["same_stream_per_repeat"] = [
                sum(
                    pair[ax][j]["token_ids"] == pair[ref][j]["token_ids"]
                    for pair in cases.values()
                )
                for j in (0, 1)
            ]
            diffs[f"{ax}_vs_{ref}"] = stats
        result[mode] = {"arms": arms, "comparisons": diffs}
    return {"measurements": result, "capture_sha256": hashes}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--study", choices=("activations", "scales"), required=True)
    args = p.parse_args()
    print(json.dumps(analyze(args.directory, args.study), indent=2))
