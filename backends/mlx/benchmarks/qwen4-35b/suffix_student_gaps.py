"""Measure which copy abstentions the frozen suffix and feature students can predict."""

import argparse
import json
from collections import Counter
from pathlib import Path

from compact_mtp import HERE
from compact_prepacked_study import archived
from direct_features import prompts, read
from feature_basis import extra_plans
from native_pair import write
from suffix_student import captures, lookup, prepare


def matched(steps, cap, feature, table):
    if len(steps) != len(feature):
        raise ValueError("incomplete frozen feature nominations")
    all_abstentions, visited = Counter(), Counter()
    next_round = 0
    for pos, ((history, copy, gold), pred) in enumerate(
        zip(steps, feature, strict=True)
    ):
        reached = pos == next_round
        guess = copy if copy is not None else lookup(history, table)
        eligible = pos + 2 < cap
        if reached:
            next_round += 1 + int(eligible and guess is not None and guess == gold)
        if not eligible or gold is None or copy is not None:
            continue
        for counts in (all_abstentions, visited) if reached else (all_abstentions,):
            counts["positions"] += 1
            counts["feature_correct"] += int(pred == gold)
            if guess is not None:
                counts["nominated"] += 1
                counts["suffix_correct"] += int(guess == gold)
                counts["both_correct"] += int(guess == gold and pred == gold)
                counts["suffix_only"] += int(guess == gold and pred != gold)
    return all_abstentions, visited


def run(original, extra, prior_models, models, output):
    evidence = json.loads((HERE / "recurrent-student-results.json").read_bytes())[
        "evidence_sha256"
    ]
    fit = json.loads((models / "fit.json").read_bytes())
    tables = {
        name: {
            tuple(k): v
            for k, v in archived(models / (name + ".json"), fit[key])["entries"]
        }
        for name, key in (
            ("suffix", "base_sha256"),
            ("suffix-edits", "augmented_sha256"),
        )
    }
    result = {}
    for split in (
        "validation",
        "confirmation",
        "evolution-panel",
        "ranked-head-holdout",
    ):
        requests = (
            extra_plans()["confirmation"] if split == "confirmation" else prompts(split)
        )
        root = extra if split == "confirmation" else original
        if split in ("evolution-panel", "ranked-head-holdout"):
            read(root, split, requests)
        rows = prepare(captures(root, split, requests))
        file = split + ".json"
        predictions = archived(prior_models / file, evidence["models/" + file])[
            "parent"
        ]["predictions"]
        panel = {}
        for name, table in tables.items():
            all_counts, visited_counts = Counter(), Counter()
            for (cap, steps), ids in zip(rows, predictions, strict=True):
                all_, actual = matched(steps, cap, ids, table)
                all_counts.update(all_)
                visited_counts.update(actual)
            panel[name] = {
                "all_abstentions": dict(all_counts),
                "visited_abstentions": dict(visited_counts),
            }
        result[split] = panel
    write(output, result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("original", "extra", "prior-models", "models", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    run(**vars(p.parse_args()))
