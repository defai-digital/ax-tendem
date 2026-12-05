"""Audit and measure one- and two-token prompt spans on pinned editing tasks."""

import argparse
import json
from pathlib import Path

from compact_handoff import counts
from compact_mtp import HERE, digest, validate_target
from compact_prepack import ORIGINAL_PACKED_Q4
from compact_prepacked_study import archived
from direct_features import EOS
from native_pair import invoke, write
from original512_affine4 import Q4
from original512_prepacked import measure


def candidates(prompt, history, limit, *, min_double_match=1):
    for width in range(min(4, len(history)), 0, -1):
        ends = [
            i
            for i in range(width, len(prompt))
            if prompt[i - width : i] == history[-width:]
        ]
        if ends:
            unanimous = len({prompt[i] for i in ends}) == 1
            bucket = 2 * (width - 1) + int(unanimous)
            if width < min_double_match:
                limit = min(limit, 1)
            return prompt[ends[-1] : ends[-1] + limit] if (234 >> bucket) & 1 else []
    return []


def replay(request, ids, width, *, min_double_match=1):
    prompt = request["token_ids"]
    cap = request["max_new_tokens"]
    tokens = ids + ([EOS[0]] if len(ids) < cap else [])
    pos = proposed = accepted = rounds = 0
    while pos + 1 < len(tokens):
        span = candidates(
            prompt,
            prompt + tokens[: pos + 1],
            min(width, cap - pos - 2),
            min_double_match=min_double_match,
        )
        rounds += 1
        proposed += len(span)
        pos += 1
        for token in span:
            if token in EOS or token != tokens[pos]:
                break
            accepted += 1
            pos += 1
    return rounds, proposed, accepted


def inputs(repository, workflows):
    code = json.loads((HERE / "repository-edit-results.json").read_bytes())
    old = json.loads((HERE / "feature-prefix-copy-results.json").read_bytes())
    cases, refs = [], []
    for root, hashes in (
        (repository, code["raw_sha256"]),
        (workflows, old["workflows"]["raw_sha256"]),
    ):
        cases.extend(archived(root / "plan.json", hashes["plan.json"]))
        refs.extend(archived(root / "0-direct.json", hashes["0-direct.json"]))
    return cases, refs


def check_branches(raw):
    if not raw:
        raise ValueError("empty verifier branch audit")
    for rows in raw:
        if [v["accepted"] for v in rows] != [0, 1, 2]:
            raise ValueError("missing verifier branch")
        for v in rows:
            cache = v["cache"]
            if (
                cache["unequal_arrays"] != 0
                or cache["arrays"] <= 0
                or not cache["same_layout"]
                or not cache["same_text_history"]
            ):
                raise ValueError("three-row checkpoint differs from singleton")


def audit(engine, target, cases, refs, output):
    probes = []
    for c, r in zip(cases, refs, strict=True):
        for offset in sorted({0, min(7, len(r["token_ids"]) - 4)}):
            if offset < 0:
                continue
            probes.append(
                {
                    "token_ids": c["request"]["token_ids"] + r["token_ids"][:offset],
                    "max_new_tokens": 4,
                }
            )
    raw = invoke(engine, target, ["prompt-span-audit"], probes, True)
    check_branches(raw)
    # Exercise every cap around the two-proposal boundary, plus both sides of natural stop.
    capped = [
        {**c["request"], "max_new_tokens": cap}
        for c, r in zip(cases, refs, strict=True)
        for cap in sorted(
            {1, 2, 3, 4, 5, 6, len(r["token_ids"]), len(r["token_ids"]) + 1}
        )
        if cap <= 128
    ]
    direct = invoke(engine, target, ["direct"], capped, False)
    span = invoke(engine, target, ["prompt-span2"], capped, True)
    for req, ref, trial in zip(capped, direct, span, strict=True):
        if trial["token_ids"] != ref["token_ids"] or counts(trial) != replay(
            req, ref["token_ids"], 2
        ):
            raise ValueError("span cap or EOS boundary differs from direct")
    write(
        output,
        {
            "probes": probes,
            "branches": raw,
            "cap_requests": capped,
            "cap_direct": direct,
            "cap_span": span,
        },
    )


def run(engine, target, four, repository, workflows, output):
    validate_target(target)
    if digest(four / "mtp.safetensors") != ORIGINAL_PACKED_Q4:
        raise ValueError("unexpected native checkpoint")
    cases, refs = inputs(repository, workflows)
    output.mkdir(parents=True, exist_ok=False)
    audit(engine, target, cases, refs, output / "audit.json")
    modes = {
        "direct": ["direct"],
        "copy-only": ["target-copy", "234"],
        "prompt-span1": ["prompt-span1"],
        Q4: [Q4, four],
        "prompt-span2": ["prompt-span2"],
    }
    live = output / "live"
    measure(
        engine,
        target,
        cases,
        refs,
        None,
        tuple(modes),
        modes,
        [("prompt-span2", arm) for arm in modes if arm != "prompt-span2"],
        live,
        proposal_widths={"prompt-span2": 2},
    )
    summary = json.loads((live / "summary.json").read_bytes())
    for i, arm in enumerate(summary["launch_order"]):
        if arm not in ("prompt-span1", "prompt-span2"):
            continue
        name = f"{i}-{arm}.json"
        rows = archived(live / name, summary["raw_sha256"][name])
        for c, r, ref in zip(cases, rows, refs, strict=True):
            if (
                counts(r) != replay(c["request"], ref["token_ids"], int(arm[-1]))
                or r["stats"]["copied"] != r["stats"]["proposed"]
            ):
                raise ValueError("measured schedule differs from prompt-only replay")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("engine", "target", "four", "repository", "workflows", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(**vars(parser.parse_args()))
