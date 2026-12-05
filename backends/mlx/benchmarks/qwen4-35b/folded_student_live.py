"""Compare the verified folded readouts and code-adapted student on identical requests."""

import argparse
import json
from pathlib import Path

from code_student_live import code_test
from compact_mtp import HERE, digest, validate_target
from compact_prepack import ORIGINAL_PACKED_Q4
from compact_prepacked_study import archived
from feature_prefix_copy import PARENT
from native_pair import write
from original512_prepacked import measure


def launches(hashes, arm):
    keys = [
        name
        for name in hashes
        if name.partition("-")[2] == arm + ".json" and name.partition("-")[0].isdigit()
    ]
    if len(keys) != 2:
        raise ValueError(f"expected two launches of {arm}")
    return sorted(keys, key=lambda name: int(name.partition("-")[0]))


def run(
    engine,
    target,
    parent,
    adapted,
    models,
    four,
    code_plan,
    code_rows,
    previous,
    offline,
    output,
):
    validate_target(target)
    if (
        digest(parent / "token_fit.safetensors") != PARENT
        or digest(four / "mtp.safetensors") != ORIGINAL_PACKED_Q4
    ):
        raise ValueError("unexpected reference weights")
    adapt = json.loads((adapted / "student.json").read_bytes())
    recipe = adapt["continuation"]
    if (
        recipe["seed"] != 7351
        or recipe["arm"] != "all-code"
        or recipe["parent"] != PARENT
        or adapt["weights"]["token_fit"] != digest(adapted / "token_fit.safetensors")
    ):
        raise ValueError("unexpected code continuation")
    prior = json.loads((HERE / "suffix-student-results.json").read_bytes())["live"][
        "raw_sha256"
    ]
    previous_cases = archived(previous / "plan.json", prior["plan.json"])
    direct = archived(previous / "0-direct.json", prior["0-direct.json"])
    pairs = [
        (c, v)
        for c, v in zip(previous_cases, direct, strict=True)
        if c["panel"] in ("confirmation", "function-transfer")
    ]
    cases, refs = map(list, zip(*pairs, strict=True))
    code_cases, code_refs = code_test(code_plan, code_rows)
    cases.extend(code_cases)
    refs.extend(code_refs)
    arms = {
        "parent": ["feature-prefix", parent, "234"],
        "full": ["folded-feature", parent, models / "full"],
        "adapted-short": ["folded-feature", adapted, models / "training"],
        "mtp": ["original512-affine4", four],
        "direct": ["direct"],
        "adapted": ["feature-prefix", adapted, "234"],
        "short": ["folded-feature", parent, models / "training"],
        "copy": ["target-copy", "234"],
    }
    measure(
        engine,
        target,
        cases,
        refs,
        None,
        tuple(arms),
        arms,
        [
            ("full", "parent"),
            ("short", "parent"),
            ("short", "full"),
            ("adapted-short", "short"),
            ("adapted-short", "adapted"),
            ("adapted-short", "mtp"),
            ("adapted-short", "direct"),
            ("adapted-short", "copy"),
        ],
        output,
    )
    audit(cases, offline, output)


def audit(cases, offline, output):
    results = json.loads(offline.read_bytes())
    evidence = json.loads((output / "summary.json").read_bytes())
    report = {}
    for arm, source in (("parent", "parent"), ("full", "full"), ("short", "training")):
        both = [
            archived(output / k, evidence["raw_sha256"][k])
            for k in launches(evidence["raw_sha256"], arm)
        ]
        for panel in ("confirmation", "mbpp-test"):
            indices = [i for i, c in enumerate(cases) if c["panel"] == panel]
            expected = results[panel][source]["requests"]
            counts = ["rounds", "proposed", "accepted", "copied"]
            for launch in both:
                matched = sum(
                    all(launch[i]["stats"][k] == row[k] for k in counts)
                    for i, row in zip(indices, expected, strict=True)
                )
                report.setdefault(panel, {}).setdefault(arm, []).append(matched)
    write(output / "schedule-parity.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "engine",
        "target",
        "parent",
        "adapted",
        "models",
        "four",
        "code-plan",
        "code-rows",
        "previous",
        "offline",
        "output",
    ):
        p.add_argument("--" + k, type=Path, required=True)
    run(**vars(p.parse_args()))
