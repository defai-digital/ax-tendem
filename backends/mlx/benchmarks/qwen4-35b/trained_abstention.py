"""Time and audit singleton target execution when the trained feature head abstains."""

import argparse
import json
from pathlib import Path

from compact_mtp import validate_target
from compact_prepacked_study import archived
from original512_prepacked import measure
from trained_feature_manifest import export

REFERENCE = "059eca1d4e36f1796d7e00dc50f8e75795e35de11ce0ddb86086be36d45e3b46"
MODEL = "ab3722ea042f034dc7ddd1ceddb5c1d3cc64be256b122d196c9a0a24cd686170"
COUNTERS = ("rounds", "copied", "proposed", "accepted")


def inputs(reference):
    hashes = archived(reference / "summary.json", REFERENCE)["raw_sha256"]

    def read(name):
        return archived(reference / name, hashes[name])

    plan = read("plan.json")
    indices = [i for i, c in enumerate(plan) if c["panel"] in ("chat", "code-transfer")]
    direct = read("0-direct.json")
    old = read("1-frozen-0.5-128.json")
    return (
        [plan[i] for i in indices],
        [direct[i] for i in indices],
        [old[i] for i in indices],
    )


def audit(live, reference):
    cases, direct, control = inputs(reference)
    summary = json.loads((live / "summary.json").read_bytes())

    def load(name):
        return archived(live / name, summary["raw_sha256"][name])

    if load("plan.json") != cases:
        raise ValueError("incorrect request order")
    if summary["launch_order"] != ["direct", "old", "new", "new", "old", "direct"]:
        raise ValueError("incorrect launch order")
    for i, arm in enumerate(summary["launch_order"]):
        batch = load(f"{i}-{arm}.json")
        for case, row, ref, original in zip(cases, batch, direct, control, strict=True):
            if row["token_ids"] != ref["token_ids"]:
                raise ValueError(f"wrong output on {arm}, request {case['id']}")
            if arm != "direct" and any(
                row["stats"][k] != original["stats"][k] for k in COUNTERS
            ):
                raise ValueError(
                    f"changed proposal schedule counters on {arm}, request {case['id']}"
                )


def serve(engine, candidate, target, bundle, reference, output):
    validate_target(target)
    if export(bundle, 6, 128).stem != MODEL:
        raise ValueError("expected calibrated blended rank-128 model")
    cases, direct, control = inputs(reference)
    gated = ["gated-feature", bundle, bundle, "6", "128"]
    measure(
        engine,
        target,
        cases,
        direct,
        None,
        ("direct", "old", "new"),
        {"direct": ["direct"], "old": gated, "new": gated},
        [("new", "old"), ("new", "direct")],
        output,
        candidates={"new": candidate},
        counts_by_arm={"new": control, "old": control},
    )
    audit(output, reference)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    for fn, keys in [
        (serve, "engine candidate target bundle reference output"),
        (audit, "live reference"),
    ]:
        p = sub.add_parser(fn.__name__)
        p.set_defaults(fn=fn)
        for key in keys.split():
            p.add_argument("--" + key, type=Path, required=True)
    args = vars(parser.parse_args())
    args.pop("fn")(**args)
