"""Calibrate a minimum logit margin using verified trajectories and measured M2 target costs."""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch
from code_student import requests
from compact_mtp import digest
from direct_features import EOS, prompts, read
from feature_basis import extra_plans
from feature_prefix_copy import copy_candidate
from feature_student import features, pairs
from folded_comparators import CODE_ENCODER, SHORT_IDS, SHORT_ROWS
from native_pair import write
from safetensors.torch import load_file

MARGINS = (0, 0.5, 1, 1.5, 2, 2.5, 3, 4, 5, 6, 8, 12, 1000000)


def traces(requests, groups, encoder, weights, ids):
    anchors, _ = pairs(groups)
    coordinates = features(anchors, "joint") @ encoder.float()
    best = []
    margins = []
    for batch in coordinates.split(32):
        scores = (
            mx.array(batch.numpy()).astype(mx.bfloat16) @ weights["rows"].T
        ).astype(mx.float32) + weights["bias"]
        values = np.array(scores)
        if not np.isfinite(values).all():
            raise ValueError("nonfinite shortlist scores")
        indices = np.argmax(values, axis=1)
        best.extend(ids[indices])
        top = np.partition(values, -2, axis=1)[:, -2:]
        margins.extend(top.max(1) - top.min(1))
    result = []
    offset = 0
    for request, group in zip(requests, groups, strict=True):
        history = request["token_ids"].copy()
        trace = []
        for anchor, gold in zip(group["token"][:-1], group["token"][1:], strict=True):
            history.append(int(anchor))
            candidate, bucket = copy_candidate(history)
            copied = candidate if bucket is not None and 234 & (1 << bucket) else None
            trace.append((int(gold), copied, int(best[offset]), float(margins[offset])))
            offset += 1
        result.append((request["max_new_tokens"], trace))
    if offset != len(best):
        raise ValueError("unconsumed scores")
    return result


def replay(rows, margin):
    totals = np.zeros(6, int)
    for cap, trace in rows:
        pos = 0
        while pos < len(trace):
            gold, copied, nomination, gap = trace[pos]
            eligible = pos + 2 < cap
            proposed = eligible and (copied is not None or gap >= margin)
            hit = (
                proposed
                and gold not in EOS
                and gold == (copied if copied is not None else nomination)
            )
            totals += np.array(
                [
                    1,
                    eligible and copied is None,
                    proposed,
                    hit,
                    proposed and copied is None,
                    hit and copied is None,
                ],
                int,
            )
            pos += 1 + int(hit)
    rounds, drafted, proposed, accepted, feature_proposed, feature_accepted = map(
        int, totals
    )
    # Conditional pair and singleton estimates fixed from earlier measured M2 routes.
    cost = (
        17.26 * (rounds - proposed) + 25.16 * (proposed - accepted) + 30.20 * accepted
    )
    return {
        "rounds": rounds,
        "drafted": drafted,
        "proposed": proposed,
        "accepted": accepted,
        "feature_proposed": feature_proposed,
        "feature_accepted": feature_accepted,
        "target_ms": round(cost, 2),
    }


def shuffled_margins(rows, rng):
    # Preserve the number of high-margin labels at copy abstentions within each request.
    # Accepted pairs can change which of these available positions the next round visits.
    result = []
    for cap, trace in rows:
        positions = [
            i
            for i, (_, copied, _, _) in enumerate(trace)
            if copied is None and i + 2 < cap
        ]
        shuffled = trace.copy()
        for i, j in zip(positions, rng.permutation(positions), strict=True):
            shuffled[i] = (*trace[i][:3], trace[j][3])
        result.append((cap, shuffled))
    return result


def run(bundle, original, extra, plan, rows, output):
    torch.set_num_threads(3)
    for f, h in (
        ("token_fit.safetensors", CODE_ENCODER),
        ("readout.safetensors", SHORT_ROWS),
        ("ids.json", SHORT_IDS),
    ):
        if digest(bundle / f) != h:
            raise ValueError(f"unexpected bundle file {f}")
    encoder = load_file(bundle / "token_fit.safetensors")["encoder"]
    weights = mx.load(str(bundle / "readout.safetensors"))
    ids = np.array(json.loads((bundle / "ids.json").read_bytes()))
    reqs = requests(plan)
    panels = {}
    held_out = {}
    for panel, rs, folder, split in [
        ("mixed-validation", prompts("validation"), original, "validation"),
        ("code-validation", reqs["validation"], rows, "validation"),
        ("mixed-confirmation", extra_plans()["confirmation"], extra, "confirmation"),
        ("code-test", reqs["test"], rows, "test"),
    ]:
        tr = traces(rs, read(folder, split, rs), encoder, weights, ids)
        panels[panel] = {m: replay(tr, m) for m in MARGINS}
        if panel in ("mixed-confirmation", "code-test"):
            held_out[panel] = tr
    winner = min(
        MARGINS,
        key=lambda m: sum(
            panels[p][m]["target_ms"] / panels[p][0]["target_ms"]
            for p in ("mixed-validation", "code-validation")
        ),
    )
    null = {}
    for panel, trace in held_out.items():
        rng = np.random.default_rng(7351)
        samples = [replay(shuffled_margins(trace, rng), winner) for _ in range(128)]
        null[panel] = {
            k: float(np.mean([row[k] for row in samples]))
            for k in ("feature_proposed", "feature_accepted", "target_ms")
        }
    write(
        output,
        {
            "selected_margin": winner,
            "selection": "equal normalized target-only validation time on mixed and code panels",
            "panels": panels,
            "within_request_shuffle_128_mean": null,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("bundle", "original", "extra", "plan", "rows", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    run(**vars(p.parse_args()))
