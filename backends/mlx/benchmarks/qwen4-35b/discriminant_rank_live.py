"""Measure the calibrated Qwen4 ranks and the fixed-margin controls on new requests."""

import argparse
import json
from pathlib import Path

from compact_mtp import digest, validate_target
from compact_prepacked_study import archived
from direct_features import capture as capture_rows
from direct_features import read
from discriminant_rank import FISHER, WIDE_IDS
from folded_comparators import validate_weights
from suffix_comparators import crossover

FRESH = "fc40d87dbb15ff6a4b093afc66bdb5d87403620774c3c95f043654edccb7ccea"
VALIDATION = "889f46758a5d8be14bacb247feb19f2e9fa4859111e0d982b83108b738ec6c40"
RANK_WEIGHTS = {
    "nested64": "be507b67216bad449714022537895d3924e7e0ef69df810292e6622aedef2e24",
    "nested128": "56e71145b833ea944a2fbf56761f9e41239449103f315205bc5f41a378026da4",
    "standalone128": FISHER,
}


def cases(plan):
    return [
        {"id": c["id"], "domain": "chat", "panel": "chat", "request": c["request"]}
        for c in archived(plan, FRESH)
    ]


def policies(models):
    validation = archived(models / "validation.json", VALIDATION)
    if validation["selected"] != "nested64":
        raise ValueError("unexpected calibrated rank")
    fits = {
        name: (name, float(validation["results"][name]["margin"]))
        for name in RANK_WEIGHTS
    }
    fits["nested128-m12"] = ("nested128", fits["nested64"][1])
    fits["nested64-m32"] = ("nested64", fits["nested128"][1])
    return fits


def capture(engine, target, plan, output):
    capture_rows(
        engine, target, output, {"features": [c["request"] for c in cases(plan)]}
    )


def validate_base(base):
    expected = {
        "ids.json": WIDE_IDS,
        "student.json": "8dd51b67a66f18cde95ddcd57fc1af8b5974bbf21aeae330264bd4ee07558c34",
        "readout.json": "18d31d6e13c330acb16471eb2a695933965464a040d740eddd33810c3486e480",
    }
    if any(digest(base / key) != sha for key, sha in expected.items()):
        raise ValueError("unexpected standalone Fisher control bundle")


def arguments(name, margin, models, base):
    if name == "standalone128":
        return ["gated-feature", base, base, str(margin), "224"]
    weight = models / (name + ".safetensors")
    if digest(weight) != RANK_WEIGHTS[name]:
        raise ValueError(f"unexpected trained weights for {name}")
    return ["rank-study", base, weight, str(margin)]


def serve(
    engine,
    comparator,
    target,
    public,
    tendem,
    four,
    folded,
    base,
    models,
    plan,
    capture,
    output,
):
    validate_target(target)
    validate_weights(public, tendem, four, folded)
    validate_base(base)
    requests = cases(plan)
    read(capture, "features", [c["request"] for c in requests])
    reference = json.loads((capture / "features.json").read_bytes())["output_ids"]
    arms = {"direct": (engine, ["direct"], False)}
    for arm, (name, margin) in policies(models).items():
        arms[arm] = (engine, arguments(name, margin, models, base), True)
    arms.update(
        mtp=(engine, ["original512-affine4", four], True),
        public=(comparator, ["public", public], False),
        tendem=(comparator, ["tendem", tendem], False),
    )
    comparisons = [("nested64", name) for name in arms if name != "nested64"]
    comparisons.append(("nested64-m32", "nested128"))
    crossover(
        arms, requests, reference, comparisons, target, output, measure_memory=True
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    for fn, keys in [
        (capture, "engine target plan output"),
        (
            serve,
            "engine comparator target public tendem four folded base models plan capture output",
        ),
    ]:
        p = sub.add_parser(fn.__name__)
        p.set_defaults(fn=fn)
        for key in keys.split():
            p.add_argument("--" + key, type=Path, required=True)
    args = vars(parser.parse_args())
    args.pop("fn")(**args)
