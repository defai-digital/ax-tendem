"""Replay the two transfer panels with public, Tendem, native MTP and suffix drafters."""

import argparse
import json
import random
from pathlib import Path

from calibrate import CONFIG, PARENT
from compact_mtp import digest, validate_target
from compact_pair import aggregate, validate
from compact_prepack import ORIGINAL_PACKED_Q4
from compact_prepacked_study import archived
from fit_ranked_head import AFFINE_CONFIG, RELEASE_ARTIFACT
from native_pair import invoke, write


def run(engine, comparator, target, public, tendem, four, models, live, output):
    validate_target(target)
    fit = json.loads((models / "fit.json").read_bytes())
    for root, name, expected in (
        (public, "model.safetensors", PARENT),
        (public, "config.json", CONFIG),
        (tendem, "model.safetensors", RELEASE_ARTIFACT["weights"]),
        (tendem, "config.json", AFFINE_CONFIG),
        (four, "mtp.safetensors", ORIGINAL_PACKED_Q4),
        (models, "suffix-edits.json", fit["augmented_sha256"]),
        (models, "suffix.json", fit["base_sha256"]),
    ):
        if digest(root / name) != expected:
            raise ValueError(f"unexpected comparator file {root / name}")
    hashes = json.loads((live / "summary.json").read_bytes())["raw_sha256"]
    all_cases = archived(live / "plan.json", hashes["plan.json"])
    all_direct = archived(live / "0-direct.json", hashes["0-direct.json"])
    chosen = [
        (c, d["token_ids"])
        for c, d in zip(all_cases, all_direct, strict=True)
        if c["panel"] in ("function-transfer", "multiturn")
    ]
    cases, refs = map(list, zip(*chosen, strict=True))
    arms = {
        "direct": (engine, ["direct"], False),
        "public": (comparator, ["public", public], False),
        "suffix-edits": (engine, ["suffix-copy", models / "suffix-edits.json"], True),
        "tendem": (comparator, ["tendem", tendem], False),
        "mtp": (engine, ["original512-affine4", four], True),
        "suffix": (engine, ["suffix-copy", models / "suffix.json"], True),
    }
    crossover(
        arms,
        cases,
        refs,
        [
            (a, b)
            for a in ("suffix", "suffix-edits")
            for b in ("public", "tendem", "direct", "mtp")
        ],
        target,
        output,
    )


def crossover(
    arms,
    cases,
    refs,
    comparisons,
    target,
    output,
    *,
    measure_memory=False,
    omit_request_fields=None,
):
    output.mkdir(parents=True, exist_ok=False)
    write(output / "plan.json", cases)
    order = [*arms, *reversed(arms)]
    batches = {a: [] for a in arms}
    memory = {a: [] for a in arms}
    perm = list(range(len(cases)))
    random.Random(512).shuffle(perm)
    for i, arm in enumerate(order):
        seq = perm if i < len(arms) else perm[::-1]
        binary, args, batched = arms[arm]
        requests = [
            dict(cases[0]["request"], max_new_tokens=4),
            *[cases[k]["request"] for k in seq],
        ]
        omitted = (omit_request_fields or {}).get(arm, ())
        if omitted:
            requests = [
                {k: v for k, v in req.items() if k not in omitted} for req in requests
            ]
        warm, *out = invoke(
            binary,
            target,
            args,
            requests,
            batched,
            **({"memory": memory[arm]} if measure_memory else {}),
        )
        validate(warm, arm, 4)
        if arm not in ("public", "tendem") and warm["token_ids"] != refs[0][:4]:
            raise ValueError(f"unexpected {arm} warmup tokens")
        rows = [v for _, v in sorted(zip(seq, out, strict=True))]
        for c, row in zip(cases, rows, strict=True):
            validate(
                row,
                arm,
                c["request"]["max_new_tokens"],
            )
        batches[arm].append(rows)
        write(output / f"{i}-{arm}.json", rows)
        print(i, arm, flush=True)
    panels = {}
    for panel in sorted({c["panel"] for c in cases}):
        idx = [j for j, c in enumerate(cases) if c["panel"] == panel]
        panels[panel] = aggregate(
            [cases[j] for j in idx],
            {
                a: [[batch[j] for j in idx] for batch in runs]
                for a, runs in batches.items()
            },
            comparisons,
            direct_ids=[refs[j] for j in idx],
        )
        m = panels[panel]["arms"]
        if any(
            m[a]["exact_direct"] != [len(idx)] * 2
            for a in arms
            if a not in ("public", "tendem")
        ):
            raise ValueError("target or target-verified native stream differs")
    write(
        output / "summary.json",
        {
            "engine": digest(arms["direct"][0]),
            "comparator_engine": digest(arms["public"][0]),
            "order": order,
            **({"process_memory": memory} if measure_memory else {}),
            "panels": panels,
            "raw_sha256": {p.name: digest(p) for p in sorted(output.glob("*.json"))},
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "engine",
        "comparator",
        "target",
        "public",
        "tendem",
        "four",
        "models",
        "live",
        "output",
    ):
        p.add_argument("--" + k, type=Path, required=True)
    run(**vars(p.parse_args()))
