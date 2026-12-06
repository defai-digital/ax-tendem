"""Estimate width-four verify headroom on logged width-eight decisions before rollout."""

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import panel
from stable.fit_verify_norm import load_positions


def measured_costs(clocks):
    def mean(width, stage=None):
        rows = clocks["widths"][str(width)]["matched_per_launch"]
        return float(
            np.mean(
                [
                    r["mean_ms"][stage] if stage else sum(r["mean_ms"].values())
                    for r in rows
                ]
            )
        )

    wide = mean(8)
    short = wide - mean(8, "target_forward") + mean(4, "target_forward")
    if not 0 < short < wide:
        raise ValueError("shorter verification offers no measured saving")
    return short, wide


def collect(capture):
    # Verify every trajectory, acceptance label, histogram and returned length.
    load_positions(capture, "cpu")
    accepted = defaultdict(list)
    for p in sorted((capture / "rounds").glob("*.safetensors")):
        with safe_open(p, framework="pt") as f:
            accepted[f.metadata()["rid"]].append(int(f.get_tensor("accepted").item()))
    splits = defaultdict(list)
    for response in json.loads((capture / "ranked.json").read_bytes()):
        rid = response["rid"]
        offset, previous = 1, -1
        for n in accepted[rid][: response["rounds"]]:
            received = min(1 + n, len(response["output"]) - offset)
            if received < 1:
                raise ValueError("empty verification round")
            splits[rid.split("-")[1]].append((previous, received))
            previous = n
            offset += received
    return {key: np.asarray(rows) for key, rows in splits.items()}


def score(rows, take_short, short, wide):
    received = rows[:, 1]
    kept = np.where(take_short, np.minimum(received, 4), received)
    cost = np.where(take_short, short, wide)
    return {
        "rounds": len(rows),
        "short_rounds": int(np.count_nonzero(take_short)),
        "logged_commits": int(received.sum()),
        "retained_commits": int(kept.sum()),
        "modeled_gain_percent": float(
            100 * ((kept.sum() / cost.sum()) / (received.mean() / wide) - 1)
        ),
    }


def best_threshold(rows, values, short, wide):
    # Include both constant policies. Prefer fewer shortened rounds on ties.
    thresholds = [-np.inf, *np.unique(values).tolist()]
    return max(
        thresholds,
        key=lambda t: score(rows, values <= t, short, wide)["modeled_gain_percent"],
    )


def analyze(capture, clocks):
    short, wide = measured_costs(clocks)
    splits = collect(capture)
    train = splits["train"]
    threshold = best_threshold(train, train[:, 0], short, wide)
    result = {}
    for split, rows in splits.items():
        loss = np.maximum(rows[:, 1] - 4, 0)
        # At identical per-round savings, the hindsight upper envelope of
        # these frozen rows shortens the rounds with the smallest token loss.
        oracle = best_threshold(rows, loss, short, wide)
        result[split] = {
            name: score(rows, mask, short, wide)
            for name, mask in {
                "always_four": np.ones(len(rows), dtype=bool),
                "always_eight": np.zeros(len(rows), dtype=bool),
                "previous_acceptance": rows[:, 0] <= threshold,
                "hindsight": loss <= oracle,
            }.items()
        }
    return {
        "target": json.loads((capture / "provenance.json").read_bytes())["target"],
        "capture_sha256": panel.digest(capture / "ranked.json"),
        "width4_verify_modeled_round_ms": short,
        "width8_measured_round_ms": wide,
        "previous_acceptance_threshold": None
        if not np.isfinite(threshold)
        else int(threshold),
        "splits": result,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--capture", type=Path, required=True)
    p.add_argument("--clocks", type=Path, required=True)
    args = p.parse_args()
    report = analyze(args.capture, json.loads(args.clocks.read_bytes()))
    report["clock_sha256"] = panel.digest(args.clocks)
    print(json.dumps(report, indent=2))
