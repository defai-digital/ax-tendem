"""Cross-fit the admission probability of a frozen Fisher student by token and gap."""

import argparse
import bisect
import collections
import hashlib
import json
import math
import random
from pathlib import Path

import torch
from chat_scale_capture import chunks
from chat_scale_student import dataset, traces
from compact_mtp import digest
from confidence_student import replay
from direct_features import EOS
from discriminant_copy import copy_tags, with_mask
from discriminant_rank import FISHER, WIDE_IDS
from native_pair import write
from safetensors.torch import load_file
from stream_capture import splits

PROTOCOL = "d1ebd936a7208730fec2e5e9f5b308469e3e722b61b4945f8ebc5823ac97b4f7"
GAP_BOUNDS = (2, 4, 8, 12, 16, 24, 32, 48, 64)


def train(rows, seed):
    buckets = collections.defaultdict(list)
    for _, _, cap, seq in rows:
        for pos, (gold, copy, pred, gap) in enumerate(seq):
            if pos + 2 < cap and copy is None:
                buckets[bisect.bisect_right(GAP_BOUNDS, gap)].append(
                    (pred, int(gold == pred and gold not in EOS))
                )
    stats = {}
    rng = random.Random(seed)
    for bin_id, items in buckets.items():
        labels = [p for p, hit in items]
        rng.shuffle(labels)
        prior = (sum(hit for p, hit in items) + 1) / (len(items) + 2)
        groups = [collections.defaultdict(lambda: [0, 0]) for _ in range(2)]
        for (pred, hit), wrong in zip(items, labels, strict=True):
            for k, c in enumerate((pred, wrong)):
                groups[k][c][0] += hit
                groups[k][c][1] += 1
        stats[bin_id] = (prior, *groups)
    return stats


def estimate(stats, pred, gap, arm, cutoff):
    if arm == "m16":
        return gap >= 16
    if arm == "m32":
        return gap >= 32
    prior, *groups = stats.get(bisect.bisect_right(GAP_BOUNDS, gap), (0.5, {}, {}))
    if arm == "gap":
        return prior >= cutoff
    hits, n = groups[0 if arm == "token" else 1].get(pred, (0, 0))
    return (hits + 16 * prior) / (n + 16) >= cutoff


def estimated_ms(counts, singleton, accept, reject):
    return (
        (counts["rounds"] - counts["proposed"]) * singleton
        + (counts["proposed"] - counts["accepted"]) * reject
        + counts["accepted"] * accept
        + 0.36 * counts["drafted"]
    )


def run(protocol, plan, rows, original, extra, study, fisher, wide, costs, output):
    if (
        digest(protocol) != PROTOCOL
        or digest(fisher) != FISHER
        or digest(wide) != WIDE_IDS
    ):
        raise ValueError("unexpected protocol, Fisher weights or shortlist")
    torch.set_num_threads(2)
    cost = json.loads(costs.read_bytes())
    singleton, accept, reject = (
        cost[k] for k in ("singleton_ms", "accept_ms", "reject_ms")
    )
    if (
        not all(map(math.isfinite, (singleton, accept, reject)))
        or not 0 < singleton < reject
        or not singleton < accept < 2 * singleton
    ):
        raise ValueError(
            "expected positive measured costs with an attainable break-even rate"
        )
    cutoff = (reject - singleton) / (singleton + reject - accept)
    weights = load_file(fisher)
    ids = torch.tensor(json.loads(wide.read_bytes()))
    old = splits(original, extra, study)
    sources = {
        "chat": (rows / "val", "features", chunks(plan)["val"]),
        "mixed": old["mixed-validation"],
        "code": old["code-validation"],
    }
    records = []
    for panel, src in sources.items():
        stream = with_mask(
            traces(dataset([src]), weights["encoder"], weights, ids),
            copy_tags(src),
            224,
        )
        for req, (cap, seq) in zip(src[2], stream, strict=True):
            key = json.dumps(req["token_ids"], separators=(",", ":")).encode()
            records.append((panel, key, cap, seq))
    result = {}
    for seed in (7351, 7352):
        folds = [
            int.from_bytes(
                hashlib.sha256(str(seed).encode() + b"/" + key).digest()[:4], "big"
            )
            % 4
            for _, key, _, _ in records
        ]
        panels = collections.defaultdict(lambda: collections.defaultdict(list))
        for i in range(4):
            stats = train(
                [r for r, j in zip(records, folds, strict=True) if j != i], seed + i
            )
            for (panel, key, cap, seq), fold in zip(records, folds, strict=True):
                if fold != i:
                    continue
                for arm in ("m16", "m32", "gap", "token", "shuffled"):
                    gated = [
                        (
                            gold,
                            copy,
                            pred,
                            float(estimate(stats, pred, gap, arm, cutoff)),
                        )
                        for gold, copy, pred, gap in seq
                    ]
                    panels[panel][arm].append((cap, gated))
        panel_costs = {
            p: {
                arm: estimated_ms(replay(rows, 0.5), singleton, accept, reject)
                for arm, rows in arms.items()
            }
            for p, arms in panels.items()
        }
        norms = {
            arm: sum(panel_costs[p][arm] / panel_costs[p]["m32"] for p in panel_costs)
            / len(panel_costs)
            for arm in panel_costs["chat"]
        }
        ref = ("m16", "m32", "gap", "shuffled")
        passed = all(
            norms["token"] <= 0.99 * norms[r]
            and all(v["token"] <= 1.01 * v[r] for v in panel_costs.values())
            for r in ref
        )
        result[str(seed)] = {
            "normalized": norms,
            "cost_ms": panel_costs,
            "passed": passed,
        }
    write(
        output,
        {
            "protocol": digest(protocol),
            "cutoff": cutoff,
            "requests": {p: sum(r[0] == p for r in records) for p in sources},
            "results": result,
            "advance": all(x["passed"] for x in result.values()),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in (
        "protocol",
        "plan",
        "rows",
        "original",
        "extra",
        "study",
        "fisher",
        "wide",
        "costs",
        "output",
    ):
        parser.add_argument("--" + key, type=Path, required=True)
    run(**vars(parser.parse_args()))
