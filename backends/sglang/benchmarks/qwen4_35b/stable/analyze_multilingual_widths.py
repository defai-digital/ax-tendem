"""Summarize mirrored physical verification widths for the 12 multilingual requests."""

import argparse
import json
import sys
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import panel
from paired.analyze import estimate, totals
from stable.multilingual_widths import ORDER


def analyze(folder):
    groups = {("multilingual", str(i)): {} for i in range(12)}
    files = {}
    for i, (lane, width) in enumerate((*ORDER, *reversed(ORDER))):
        label = f"{lane}-{i}-w{width}"
        path = folder / (label + ".json")
        rows = json.loads(path.read_bytes())
        if len(rows) != len(groups) or {(r["domain"], r["id"]) for r in rows} != set(
            groups
        ):
            raise ValueError(f"{label} has missing or duplicate requests")
        for row in rows:
            hist = row["meta"]["spec_correct_drafts_histogram"]
            rounds = row["meta"]["spec_verify_ct"]
            if (
                rounds <= 0
                or sum(hist) != rounds
                or any(hist[width:])
                or row["ns"] <= 0
                or not row["token_ids"]
                or len(row["token_ids"]) != row["meta"]["completion_tokens"]
            ):
                raise ValueError(f"{label} has an invalid response or acceptance count")
            groups[(row["domain"], row["id"])].setdefault(
                f"{lane}-w{width}", []
            ).append(row)
        files[path.name] = panel.digest(path)
    arms = {}
    for lane, width in ORDER:
        key = f"{lane}-w{width}"
        tokens, ns, rounds = totals([r for g in groups.values() for r in g[key]])
        arms[key] = {
            "tokens_per_second": tokens * 1e9 / ns,
            "output_tokens": tokens,
            "rounds": rounds,
            "repeat_exact": sum(
                g[key][0]["token_ids"] == g[key][1]["token_ids"]
                for g in groups.values()
            ),
        }
    comparisons = {}
    for new, old in (
        ("ranked-w4", "ranked-w8"),
        ("stock-w4", "stock-w8"),
        ("ranked-w8", "stock-w8"),
        ("ranked-w4", "stock-w8"),
        ("ranked-w4", "stock-w4"),
    ):
        prefix_lengths = []
        for rep in (0, 1):
            lengths = {}
            for (_, idx), pair in groups.items():
                a, b = (pair[arm][rep]["token_ids"] for arm in (new, old))
                lengths[idx] = next(
                    (i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y),
                    min(len(a), len(b)),
                )
            prefix_lengths.append(lengths)
        comparisons[f"{new}_vs_{old}"] = {
            "common_prefix_tokens_by_request": prefix_lengths,
            "median_common_prefix_per_pass": [
                median(rows.values()) for rows in prefix_lengths
            ],
            **estimate(groups, new, old, 42),
            "exact_per_pass": [
                sum(
                    g[new][rep]["token_ids"] == g[old][rep]["token_ids"]
                    for g in groups.values()
                )
                for rep in (0, 1)
            ],
        }
    return {"arms": arms, "paired_comparisons": comparisons, "capture_sha256": files}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(analyze(parser.parse_args().folder), indent=2))
