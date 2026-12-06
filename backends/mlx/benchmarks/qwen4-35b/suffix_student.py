"""Fit a frozen successor table from direct Qwen4 completions for use on copy abstentions."""

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

from qwen4_copy_policy import released_copy

INDEX = "015a6456b0b0b5bbc7ec9ede9f9e3b4134931dd5b4dd7121174de62a7e09306d"
EOS = (248044, 248046)
RECEIPTS = {
    "train": "6364926dd9c2e062e071f4a4840677452da6300f1ca2ca02bb2877ac433e18c6",
    "extra_train": "47996a1727d1e2739cf5b0f3159975fbf08edec2e929c28ba8af19e2a5e81852",
    "validation": "33f4a6b96a56a3f1570ce8b3bbc8b40c84b1b8c14fcb99fb1edbeacd31612b93",
    "confirmation": "7c0d3fe2509d50f9d666440743fa4a76e09275d069c3d94932355566fbefa7c5",
}
EDIT_RECEIPT = "0909535864f5ab60c1dcb5508bb091cb079ca8cb0a9c29cb14d2fff48a1a2412"
WIDTH = 5
POLICIES = ((2, 75), (2, 100), (3, 75), (3, 100), (4, 75), (4, 100))


def prefixes(request, output):
    cap = request["max_new_tokens"]
    if (
        not isinstance(output, list)
        or type(cap) is not int
        or not 1 <= cap <= 128
        or len(output) > cap
        or any(type(i) is not int or not 0 <= i <= 248076 or i in EOS for i in output)
    ):
        raise ValueError("invalid direct completion")
    prefix = list(request["token_ids"])
    for i, anchor in enumerate(output):
        prefix.append(anchor)
        if i + 1 < len(output):
            yield tuple(prefix), output[i + 1]
        elif len(output) < cap:
            # All terminal labels vote for abstention. No successor was observed at the cap.
            yield tuple(prefix), None


def fit(train):
    votes = defaultdict(Counter)
    for request, ids in train:
        record = defaultdict(Counter)
        for history, label in prefixes(request, ids):
            for width in range(1, min(len(history), WIDTH) + 1):
                record[tuple(history[-width:])][label] += 1
        for key, counts in record.items():
            top = counts.most_common(2)
            vote = top[0][0] if len(top) == 1 or top[0][1] > top[1][1] else None
            votes[key][vote] += 1
    return votes


def compile_table(votes, support, purity):
    table = {}
    for key, counts in votes.items():
        top = counts.most_common(2)
        label, n = top[0]
        if (
            label is not None
            and n >= support
            and 100 * n >= purity * counts.total()
            and (len(top) == 1 or top[1][1] < n)
        ):
            table[key] = label
    return table


def lookup(history, table):
    for width in range(min(len(history), WIDTH), 0, -1):
        key = tuple(history[-width:])
        if key in table:
            return table[key]
    return None


def prepare(rows):
    result = []
    for req, ids in rows:
        transitions = [
            (tuple(history[-WIDTH:]), released_copy(history), gold)
            for history, gold in prefixes(req, ids)
        ]
        result.append((req["max_new_tokens"], transitions))
    return result


def replay(requests, table, *, preferred=None):
    total = Counter(
        rounds=0, proposed=0, accepted=0, copied=0, table_hit=0, table_miss=0
    )
    for cap, steps in requests:
        pos = 0
        while pos < len(steps):
            hist, copy, gold = steps[pos]
            guess = None
            copied = False
            if pos + 2 < cap:
                if preferred:
                    guess = lookup(hist, preferred)
                if guess is None:
                    copied = copy is not None
                    guess = copy if copied else lookup(hist, table)
            hit = guess is not None and guess == gold
            total["rounds"] += 1
            total["proposed"] += int(guess is not None)
            total["accepted"] += int(hit)
            total["copied"] += int(copied)
            if guess is not None and not copied:
                total["table_hit" if hit else "table_miss"] += 1
            pos += 1 + int(hit)
    return dict(total)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def captures(root, split, requests=None):
    path = root / (split + ".json")
    if split in RECEIPTS and digest(path) != RECEIPTS[split]:
        raise ValueError(f"unexpected direct {split} receipt")
    receipt = json.loads(path.read_bytes())
    if receipt["target_index"] != INDEX or (
        requests is not None and requests != receipt["requests"]
    ):
        raise ValueError("unexpected requests or target")
    return list(zip(receipt["requests"], receipt["output_ids"], strict=True))


def choose(training, validation):
    votes = fit(training)
    valid = prepare(validation)
    candidates = []
    for support, purity in POLICIES:
        table = compile_table(votes, support, purity)
        v = replay(valid, table)
        candidates.append((v["rounds"], v["proposed"], len(table), support, purity))
    _, _, _, support, purity = min(candidates)
    table = compile_table(votes, support, purity)
    return table, support, purity, candidates


def bundle(table, support, purity):
    return {
        "schema": "ax-tendem.qwen4-suffix.v1",
        "target_index": INDEX,
        "width": WIDTH,
        "support": support,
        "purity": purity,
        "entries": [[list(k), v] for k, v in sorted(table.items())],
    }


def train_receipts(train_receipt, validation_receipt, output):
    def load(path):
        receipt = json.loads(path.read_bytes())
        if receipt["target_index"] != INDEX:
            raise ValueError("unexpected Qwen4 target index")
        pairs = list(zip(receipt["requests"], receipt["output_ids"], strict=True))
        for req, _ in pairs:
            ids, cap = req["token_ids"], req["max_new_tokens"]
            if (
                not isinstance(ids, list)
                or not ids
                or req.get("media")
                or type(cap) is not int
                or not 1 <= cap <= 128
                or len(ids) + cap > 512
                or any(
                    type(i) is not int or not 0 <= i <= 248076 or i == 248057
                    for i in ids
                )
            ):
                raise ValueError("expected a bounded text-only request")
        return pairs

    train = [row for path in train_receipt for row in load(path)]
    validation = load(validation_receipt)
    if not train or not validation:
        raise ValueError("expected training and validation requests")
    seen = [tuple(req["token_ids"]) for req, _ in train + validation]
    if len(seen) != len(set(seen)):
        raise ValueError("training and validation prompts must be distinct")
    table, support, purity, _ = choose(train, validation)
    write(output / "suffix.json", bundle(table, support, purity))
    write(
        output / "fit.json",
        {
            "weights": digest(output / "suffix.json"),
            "training_sha256": [digest(p) for p in train_receipt],
            "validation_sha256": digest(validation_receipt),
            "training_requests": len(train),
            "validation_requests": len(validation),
            "validation": replay(prepare(validation), table),
        },
    )


def run(original, extra, edits, output):
    plans = {
        "train": captures(original, "train"),
        "extra_train": captures(extra, "extra_train"),
        "validation": captures(original, "validation"),
        "confirmation": captures(extra, "confirmation"),
    }
    if digest(edits) != EDIT_RECEIPT:
        raise ValueError("unexpected direct code-edit training receipt")
    edit_data = json.loads(edits.read_bytes())
    if edit_data["target_index"] != INDEX or len(edit_data["requests"]) != 48:
        raise ValueError("unexpected training target or count")
    plans["edits"] = list(
        zip(edit_data["requests"], edit_data["output_ids"], strict=True)
    )
    unique = [tuple(r["token_ids"]) for rows in plans.values() for r, _ in rows]
    if len(unique) != len(set(unique)):
        raise ValueError("training and evaluation prompts must be distinct")
    table, support, purity, candidates = choose(
        plans["train"] + plans["extra_train"], plans["validation"]
    )
    augmented = compile_table(
        fit(plans["train"] + plans["extra_train"] + plans["edits"]), support, purity
    )
    for filename, selected in (
        ("suffix.json", table),
        ("suffix-edits.json", augmented),
    ):
        write(output / filename, bundle(selected, support, purity))
    results = {}
    for name in ("validation", "confirmation"):
        rows = prepare(plans[name])
        results[name] = {
            k: replay(rows, t)
            for k, t in (("copy", {}), ("suffix", table), ("suffix-edits", augmented))
        }
    write(
        output / "fit.json",
        {
            "base_sha256": digest(output / "suffix.json"),
            "augmented_sha256": digest(output / "suffix-edits.json"),
            "additional_edit_receipt": digest(edits),
            "training_requests": len(plans["train"]) + len(plans["extra_train"]),
            "capture_receipts": {
                split: digest(
                    (extra if split in ("extra_train", "confirmation") else original)
                    / (split + ".json")
                )
                for split in plans
                if split != "edits"
            },
            "policies": [
                {"rounds": a, "proposed": b, "entries": c, "support": d, "purity": e}
                for a, b, c, d, e in candidates
            ],
            "panels": results,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    study = modes.add_parser(
        "study", help="reproduce the published two-table experiment"
    )
    for name in ("original", "extra", "edits", "output"):
        study.add_argument("--" + name, type=Path, required=True)
    train = modes.add_parser("train", help="train on your own direct Qwen4 receipts")
    train.add_argument("--train-receipt", type=Path, action="append", required=True)
    train.add_argument("--validation-receipt", type=Path, required=True)
    train.add_argument("--output", type=Path, required=True)
    args = vars(parser.parse_args())
    method = run if args.pop("mode") == "study" else train_receipts
    dest = args.pop("output")
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        staged = Path(tmp) / "model"
        staged.mkdir()
        method(**args, output=staged)
        staged.rename(dest)
