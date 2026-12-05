"""Count training draws for newly covered successors at eligible chat anchors."""

import argparse
import json
from collections import Counter
from pathlib import Path

from chat_scale_capture import chunks
from chat_scale_student import SEEDS, training_batches
from compact_mtp import digest
from direct_features import EOS, read
from folded_comparators import SHORT_IDS
from native_pair import write
from qwen4_copy_policy import released_copy
from stream_capture import splits


def exposure_bin(n):
    if n == 0:
        return "0"
    if n == 1:
        return "1"
    if n < 5:
        return "2-4"
    if n < 16:
        return "5-15"
    return "16+"


def run(plan, rows, trained, original, extra, study, output):
    fit = json.loads((trained / "fit.json").read_bytes())
    requests = chunks(plan)
    models = trained / "models"
    if digest(models / "chat1024-7351/ids.json") != SHORT_IDS:
        raise ValueError("unexpected parent shortlist")
    short = set(json.loads((models / "chat1024-7351/ids.json").read_bytes()))
    wide = set(json.loads((models / "chat1024-wide-7351/ids.json").read_bytes()))
    added = wide - short
    training = []

    for i in range(16):
        name = f"train-{i:02d}"
        for group in read(rows / name, "features", requests[name]):
            training.extend(map(int, group["token"][1:]))

    if len(training) != fit["training_transitions"][1]:
        raise ValueError("training population differs from fit")
    # The second, original-data half has the same generator. Its population size
    # determines the draws consumed between consecutive chat half-batches.
    old = splits(original, extra, study)
    prior = []
    for name in ("mixed-train", "extra-train", "code-train"):
        folder, split, cases = old[name]
        if digest(folder / f"{split}.bin") != fit["captures"][name]["sha256"]:
            raise ValueError(f"prior training capture differs: {name}")
        for group in read(folder, split, cases):
            prior.extend(map(int, group["token"][1:]))
    eligible = {}
    for split in ("val", "test"):
        counts = Counter()
        for req, group in zip(
            requests[split],
            read(rows / split, "features", requests[split]),
            strict=True,
        ):
            history = req["token_ids"].copy()
            for i, (anchor, gold) in enumerate(
                zip(group["token"][:-1], group["token"][1:], strict=True)
            ):
                history.append(int(anchor))
                if (
                    i + 2 < req["max_new_tokens"]
                    and int(gold) in added
                    and gold not in EOS
                    and released_copy(history) is None
                ):
                    counts[int(gold)] += 1
        eligible[split] = counts
    totals = Counter(training) + Counter(prior)
    reports = {}
    for seed in SEEDS:
        indices = []
        previous_draws = Counter()
        for current, earlier in training_batches(len(training), len(prior), seed):
            indices.extend(current.tolist())
            previous_draws.update(prior[i] for i in earlier.tolist())
        draws = Counter(training[i] for i in indices) + previous_draws
        touched = set(indices)
        receipt = fit["sampling"][f"chat1024-wide-{seed}"]
        if len(touched) != receipt["distinct_primary_transitions"]:
            raise ValueError("sampler replay differs from recorded fit")
        panels = {}
        for split, counts in eligible.items():
            sampled = Counter()
            population = Counter()
            for token, weight in counts.items():
                sampled[exposure_bin(draws[token])] += weight
                population[exposure_bin(totals[token])] += weight
            if (
                sum(counts.values())
                != fit["coverage"][f"chat1024-wide-{seed}"][f"chat-{split}"][
                    "by_vocabulary"
                ]["added"]["eligible"]
            ):
                raise ValueError("evaluation anchors differ from training report")
            panels[split] = {
                "unique_added_labels": len(counts),
                "anchors": sum(counts.values()),
                "sampled_training_occurrences": dict(sampled),
                "available_training_occurrences": dict(population),
            }
        reports[str(seed)] = panels
    write(output, reports)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "rows", "trained", "original", "extra", "study", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(**vars(parser.parse_args()))
