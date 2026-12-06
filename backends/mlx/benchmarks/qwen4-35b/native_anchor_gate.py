"""Screen causal token-ID gates for the published Qwen4 native tool feature encoders."""

import argparse
import json
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path
from statistics import mean
from tempfile import TemporaryDirectory
from typing import NamedTuple

import torch
from chat_scale_student import dataset, traces
from compact_prepacked_study import archived
from direct_features import EOS
from native_pair import write
from native_parameter_slot import TRAIN
from native_residual_feature import base_schedules, cost_table
from repository_edits import TOKENIZER
from safetensors.torch import load_file
from suffix_precedence import RECEIPTS, SUFFIX
from suffix_student import digest
from toolcall_panel import SOURCE
from trained_feature_manifest import export

MANIFESTS = {
    "7351": "4e6068e22dc90b218e93963d5c6d7fa730af6b773e65aa9ad5498768e498dae1",
    "7352": "78c5b4d76500b5e1808a056e33d487f5b1514615fe3a881b5d07a79828d9b387",
}
CAPTURE_BLOBS = {
    "train": "f6ddc5d2b226dc10aa20c6f7d0e02e05f98468a126389653403ed80a89134a6e",
    "validation": "cae0869edb2357179d12000f3381cc94b66b46d181baae47489be68376d7e01c",
    "test": "00bc5662f29333c741cf4eac21e4f00768a962fc401458f28787fc75afa040be",
    "confirmation": "47a16b58e11277436bcbd46ca613b1d65342f201fd1b4f69e5fe4ceb9b4a7c82",
}
POLICIES = ("disabled", "12", "6", "3", "always")
CALL_MS = 0.4
LOOKUP_MS = 0.01


class Step(NamedTuple):
    anchor: int
    base: int | None
    gold: int | None
    neural: int | None


def trajectories(receipt, base, neural):
    rows = []
    for ids, (cap, steps), (other_cap, pred) in zip(
        receipt["output_ids"], base, neural, strict=True
    ):
        if cap != other_cap:
            raise ValueError("inconsistent generation cap")
        anchors = ids[:-1] if len(ids) == cap else ids
        path = []
        for anchor, (token, gold), (label, _, candidate, gap) in zip(
            anchors, steps, pred, strict=True
        ):
            if gold != (None if label in EOS else label):
                raise ValueError("misaligned target successor")
            path.append(
                Step(
                    anchor,
                    token,
                    gold,
                    candidate if gap >= 32 and candidate not in EOS else None,
                )
            )
        rows.append((cap, path))
    return rows


def verified_receipt(model, capture, split, receipt_hash):
    receipt = archived(model / (split + ".json"), receipt_hash)
    meta = json.loads((capture / split / "features.json").read_bytes())
    if (
        meta["sha256"] != CAPTURE_BLOBS[split]
        or meta["output_ids"] != receipt["output_ids"]
        or meta["requests"] != receipt["requests"]
    ):
        raise ValueError("features or trajectories differ from the archived capture")
    # dataset() checks the blob against this digest, plus the target index and anchor boundaries.
    return receipt


def check_ids(ids, seen):
    current = set(ids)
    if len(current) != len(ids) or not current.isdisjoint(seen):
        raise ValueError("duplicate request in or across splits")
    seen.update(current)


def eligible(cap, i, step):
    return step.base is None and i + 2 < cap


def train_table(rows):
    votes = defaultdict(Counter)
    for cap, path in rows:
        local = defaultdict(Counter)
        for i, step in enumerate(path):
            if eligible(cap, i, step):
                local[step.anchor][step.gold] += 1
        for anchor, counts in local.items():
            for token, n in counts.items():
                votes[anchor][token] += Fraction(n, counts.total())
    table = {}
    for anchor, counts in votes.items():
        maximum = max(counts.values())
        best = [t for t, n in counts.items() if n == maximum]
        if len(best) == 1 and best[0] is not None:
            table[anchor] = best[0]
    return table


def event(proposal, gold):
    if proposal is None:
        return 2
    return 0 if proposal == gold else 1


def baseline_tail(cap, path, costs):
    tail = [0.0] * (len(path) + 2)
    for i in reversed(range(len(path))):
        step = path[i]
        kind = event(step.base if i + 2 < cap else None, step.gold)
        tail[i] = costs[kind] + tail[i + 1 + (kind == 0)]
    return tail


def fit_allowlist(rows, table, costs):
    gains = defaultdict(list)
    for cap, path in rows:
        local = defaultdict(list)
        tail = baseline_tail(cap, path, costs)
        for i, step in enumerate(path):
            if eligible(cap, i, step):
                candidate = step.neural if table is None else table.get(step.anchor)
                kind = event(candidate, step.gold)
                after = costs[kind] + tail[i + 1 + (kind == 0)]
                overhead = LOOKUP_MS + (CALL_MS if table is None else 0)
                local[step.anchor].append(tail[i] - after - overhead)
        for anchor, amounts in local.items():
            gains[anchor].append(mean(amounts))
    return {
        str(n): sorted(k for k, v in gains.items() if len(v) >= n and mean(v) > 0)
        for n in (3, 6, 12)
    }


def evaluate(rows, table, policy, allowed, costs):
    counts = Counter(
        rounds=0, hits=0, rejects=0, empty=0, lookups=0, calls=0, extra=0, extra_hits=0
    )
    for cap, path in rows:
        i = 0
        while i < len(path):
            step = path[i]
            candidate = step.base if i + 2 < cap else None
            extra = False
            if policy != "disabled" and eligible(cap, i, step):
                # The direct table lookup is also the membership check for that arm.
                counts["lookups"] += int(table is not None or policy != "always")
                if policy == "always" or step.anchor in allowed:
                    if table is None:
                        counts["calls"] += 1
                        candidate = step.neural
                    else:
                        candidate = table.get(step.anchor)
                    extra = candidate is not None
            kind = event(candidate, step.gold)
            counts["rounds"] += 1
            counts[("hits", "rejects", "empty")[kind]] += 1
            counts["extra"] += extra
            counts["extra_hits"] += extra and kind == 0
            i += 1 + (kind == 0)
    counts["modeled_ms"] = (
        sum(
            counts[k] * c
            for k, c in zip(("hits", "rejects", "empty"), costs, strict=True)
        )
        + LOOKUP_MS * counts["lookups"]
        + CALL_MS * counts["calls"]
    )
    return counts


def publish_report(output, report):
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "screen.json"
        write(staged, report)
        output.hardlink_to(staged)


def run(model, fit, capture, target, source, timing, output):
    if output.exists():
        raise FileExistsError(output)

    from transformers import AutoTokenizer

    if digest(source) != SOURCE or digest(target / "tokenizer.json") != TOKENIZER:
        raise ValueError("unexpected corpus or tokenizer")
    torch.set_num_threads(2)
    costs = cost_table(timing, "candidate")
    items = json.loads(source.read_bytes())
    tk = AutoTokenizer.from_pretrained(target, local_files_only=True)
    suffix = {
        tuple(k): v for k, v in archived(model / "suffix.json", SUFFIX)["entries"]
    }
    encoders = {}
    for seed, sha in MANIFESTS.items():
        folder = fit / seed
        if export(folder, 32, 224).stem != sha:
            raise ValueError("unexpected trained weights or deployment metadata")
        encoders[seed] = load_file(folder / "token_fit.safetensors")["encoder"]
    # Both manifests pin the same folded readout and token IDs.
    folder = fit / "7351"
    ids = torch.tensor(json.loads((folder / "ids.json").read_bytes()))
    head = load_file(folder / "readout.safetensors")
    gates, selected, panels = {}, {}, {}
    seen = set()
    for split, sha in {"train": TRAIN, **RECEIPTS}.items():
        receipt = verified_receipt(model, capture, split, sha)
        check_ids(receipt["ids"], seen)
        base = base_schedules(receipt, items, tk, suffix)
        data = dataset([(capture / split, "features", receipt["requests"])])
        if split != "train":
            panels[split] = {}
        for seed, enc in encoders.items():
            rows = trajectories(receipt, base, traces(data, enc, head, ids))
            if split == "train" and seed == "7351":
                table = train_table(rows)
            arms = [(seed, None)]
            if seed == "7351":
                arms.append(("table", table))
            for label, mapping in arms:
                if split == "train":
                    gates[label] = fit_allowlist(rows, mapping, costs)
                    continue
                policies = (
                    POLICIES
                    if split == "validation"
                    else dict.fromkeys(("disabled", selected[label]))
                )
                metrics = {
                    p: evaluate(rows, mapping, p, set(gates[label].get(p, ())), costs)
                    for p in policies
                }
                panels[split][label] = metrics
                if split == "validation":
                    selected[label] = min(
                        POLICIES, key=lambda p: metrics[p]["modeled_ms"]
                    )
    passed = all(
        panels[s][seed][selected[seed]]["modeled_ms"]
        < min(
            panels[s]["table"][selected["table"]]["modeled_ms"],
            panels[s][seed]["disabled"]["modeled_ms"],
        )
        for s in ("test", "confirmation")
        for seed in encoders
    )
    publish_report(
        output,
        {
            "costs_ms": costs,
            "call_ms": CALL_MS,
            "lookup_ms": LOOKUP_MS,
            "manifests": MANIFESTS,
            "table": table,
            "gates": gates,
            "selected": selected,
            "panels": panels,
            "passed": passed,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("model", "fit", "capture", "target", "source", "timing", "output"):
        p.add_argument("--" + k, required=True, type=Path)
    run(**vars(p.parse_args()))
