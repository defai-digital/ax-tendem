"""Run the mirrored chat-scaling study and compare offline predictions with serving counters."""

import argparse
import json
from pathlib import Path

from chat_scale_capture import PLAN
from compact_mtp import validate_target
from compact_prepacked_study import archived
from direct_features import read
from folded_comparators import validate_weights
from native_pair import write
from suffix_comparators import crossover

TRANSFER_PLAN = "1dc52f9ffbc54b6a454981cbe0133bfb1ceecc366ac9440f79833fd525b98ea1"
TRANSFER_DIRECT = "925541c31e6752a03ee96a7cf43277a564022a60efc451ff86fad03148b0f809"


def compare_replay(expected, observed):
    keys = ("rounds", "proposed", "accepted")
    differences = []
    for i, (ref, row) in enumerate(zip(expected, observed, strict=True)):
        delta = {k: row["stats"][k] - ref[k] for k in keys if ref[k] != row["stats"][k]}
        if delta:
            differences.append({"index": i, "live_minus_offline": delta})
    return {"matched": len(expected) - len(differences), "differences": differences}


def run(
    engine,
    comparator,
    target,
    public,
    tendem,
    four,
    bundle,
    plan,
    rows,
    transfer,
    trained,
    output,
):
    validate_target(target)
    validate_weights(public, tendem, four, bundle)
    test = archived(plan, PLAN)["splits"]["test"]
    requests = [c["request"] for c in test]
    read(rows / "test", "features", requests)
    cases = [
        {
            "id": c["id"],
            "panel": "ultrachat-test",
            "domain": "chat",
            "request": c["request"],
        }
        for c in test
    ]
    refs = json.loads((rows / "test/features.json").read_bytes())["output_ids"]
    cases.extend(archived(transfer / "plan.json", TRANSFER_PLAN))
    refs.extend(
        x["token_ids"] for x in archived(transfer / "0-direct.json", TRANSFER_DIRECT)
    )
    fit = json.loads((trained / "fit.json").read_bytes())
    wide_margin = fit["calibrated"]["chat1024-wide-7351"]["margin"]
    students = {
        "128": ("chat128-7351", 1.5),
        "1024": ("chat1024-7351", 1.5),
        "wide": ("chat1024-wide-7351", wide_margin),
        "confidence": ("parent", 1.5),
        "old-only": ("old-only-7351", 1.5),
    }

    def lane(arm):
        name, margin = students[arm]
        model = bundle if name == "parent" else trained / "models" / name
        return engine, ["gated-feature", model, model, str(margin)], True

    arms = {
        "direct": (engine, ["direct"], False),
        "128": lane("128"),
        "1024": lane("1024"),
        "wide": lane("wide"),
        "public": (comparator, ["public", public], False),
        "confidence": lane("confidence"),
        "tendem": (comparator, ["tendem", tendem], False),
        "mtp": (engine, ["original512-affine4", four], True),
        "old-only": lane("old-only"),
    }
    comparisons = [("wide", a) for a in arms if a != "wide"] + [
        ("1024", "128"),
        ("1024", "confidence"),
        ("1024", "old-only"),
    ]
    if wide_margin != 1.5:
        students["wide-fixed"] = ("chat1024-wide-7351", 1.5)
        arms["wide-fixed"] = lane("wide-fixed")
        comparisons.extend([("wide-fixed", "1024"), ("wide", "wide-fixed")])
    crossover(arms, cases, refs, comparisons, target, output, measure_memory=True)
    offline = json.loads((trained / "chat-replay.json").read_bytes())
    summary = json.loads((output / "summary.json").read_bytes())
    report = {}
    for i, arm in enumerate(summary["order"]):
        if arm in students:
            name, margin = students[arm]
            thresholds = offline[name]
            key = next(m for m in thresholds if float(m) == margin)
            filename = f"{i}-{arm}.json"
            measured = archived(output / filename, summary["raw_sha256"][filename])
            report[filename] = compare_replay(thresholds[key], measured[: len(test)])
    write(output / "chat-replay-parity.json", report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "engine",
        "comparator",
        "target",
        "public",
        "tendem",
        "four",
        "bundle",
        "plan",
        "rows",
        "transfer",
        "trained",
        "output",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    run(**vars(parser.parse_args()))
