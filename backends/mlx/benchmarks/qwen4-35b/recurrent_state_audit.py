"""Compare live committed recurrent states and fallback logits against singleton histories."""

import argparse
import json
from collections import Counter
from pathlib import Path

from compact_mtp import digest
from compact_prepacked_study import archived
from direct_features import EOS, prompts, read
from feature_prefix_copy import PARENT
from native_pair import invoke, write
from student_miss_audit import released_copy


def compare(req, single, live):
    ids = live["token_ids"]
    cap = req["max_new_tokens"]
    if len(ids) > cap or any(i in EOS for i in ids):
        raise ValueError("invalid emitted IDs")
    rows = single["anchors"]
    if (single["first"] != ids[0] if ids else single["first"] not in EOS) or len(
        rows
    ) != min(len(ids), cap - 1):
        raise ValueError("incomplete direct prefix")
    history = list(req["token_ids"])
    for i, row in enumerate(rows):
        history.append(ids[i])
        if (
            row["anchor"] != ids[i]
            or (
                row["gold"] != ids[i + 1]
                if i + 1 < len(ids)
                else row["gold"] not in EOS
            )
            or row["copy"] != released_copy(history)
        ):
            raise ValueError("direct target or copying differs")
    trace = iter(live["trace"])
    counts = Counter()
    pos = 0

    def valid_hash(value):
        return (
            isinstance(value, str)
            and len(value) == 64
            and all(c in "0123456789abcdef" for c in value)
        )

    def check(index, need_logits):
        actual = next(trace, None)
        ref = rows[index]
        if (
            actual is None
            or actual["state"] != ref["state"]
            or actual["anchor"] != ref["anchor"]
            or not valid_hash(ref["state"])
        ):
            raise ValueError(f"committed state differs at {index}")
        if need_logits and not valid_hash(ref["logits"]):
            raise ValueError(f"missing singleton vocabulary logits at {index}")
        if actual["logits"] != (ref["logits"] if need_logits else None) or actual[
            "proposal"
        ] != (ref["best"] if need_logits else None):
            raise ValueError(f"proposal or vocabulary logits differ at {index}")
        counts["state_checks"] += 1
        counts["logit_checks"] += int(need_logits)

    while pos < len(rows):
        r = rows[pos]
        counts["rounds"] += 1
        if pos + 2 >= cap:
            pos += 1
            continue
        copied = r["copy"] is not None
        guess = r["copy"] if copied else r["best"]
        hit = guess == r["gold"] and r["gold"] not in EOS
        check(pos, not copied)
        counts["copied"] += int(copied)
        counts["proposed"] += 1
        counts["accepted"] += int(hit)
        counts[("copy_" if copied else "student_") + ("hit" if hit else "miss")] += 1
        if hit and pos + 3 < cap:
            check(pos + 1, False)
            counts["accepted_state_checks"] += 1
        pos += 1 + int(hit)
    if next(trace, None) is not None or any(
        live["stats"][k] != counts[k]
        for k in ("rounds", "proposed", "copied", "accepted")
    ):
        raise ValueError("extra state or incorrect serving counters")
    return counts


def run(engine, target, parent, models, rows, live, output):
    if digest(parent / "token_fit.safetensors") != PARENT:
        raise ValueError("unexpected parent")
    output.mkdir(parents=True, exist_ok=False)
    reqs = prompts("validation")
    groups = read(rows, "validation", reqs)
    expected = json.loads((models / "validation.json").read_bytes())["carry-7351"]
    batch = json.loads((live / "summary.json").read_bytes())
    shas = batch["raw_sha256"]
    cases = archived(live / "plan.json", shas["plan.json"])
    baseline = archived(live / "0-direct.json", shas["0-direct.json"])
    extra = [c["request"] for c in cases[:2] + cases[-2:]]
    refids = [r["token_ids"] for r in baseline[:2] + baseline[-2:]]
    for cap in (1, 2, 3, 4):
        extra.append(dict(extra[0], max_new_tokens=cap))
        refids.append(refids[0][:cap])
    natural = next(
        (
            i
            for i, (c, r) in enumerate(zip(cases, baseline, strict=True))
            if len(r["token_ids"]) < c["request"]["max_new_tokens"] and r["token_ids"]
        ),
        None,
    )
    if natural is None:
        raise ValueError("missing naturally stopped reference")
    c, r = cases[natural], baseline[natural]
    for n in (len(r["token_ids"]) - 1, len(r["token_ids"])):
        extra.append(
            {
                "token_ids": c["request"]["token_ids"] + r["token_ids"][:n],
                "max_new_tokens": 3,
            }
        )
        refids.append(r["token_ids"][n:])
    plan = reqs + extra
    gold = [[int(i) for i in g["token"] if i not in EOS] for g in groups] + refids
    args = [parent, models / "carry-7351", "trained"]
    singleton = invoke(engine, target, ["history-scores", *args], plan, True)
    traced = invoke(engine, target, ["history-trace", *args], plan, True)
    write(output / "traces.json", {"plan": plan, "direct": singleton, "live": traced})
    total = Counter()
    parity = Counter()
    for i, (req, ref, a, b) in enumerate(
        zip(plan, gold, singleton, traced, strict=True)
    ):
        if ref != b["token_ids"]:
            raise ValueError("output mismatch")
        total.update(compare(req, a, b))
        if i < len(reqs):
            ids = [v["best"] for v in a["anchors"]]
            other = expected["predictions"][i]
            if len(ids) != len(other):
                raise ValueError("missing offline predictions")
            parity["positions"] += len(ids)
            parity["matched"] += sum(k == v for k, v in zip(ids, other, strict=True))
    if not all(
        total[k] > 0
        for k in (
            "copy_hit",
            "copy_miss",
            "student_hit",
            "student_miss",
            "accepted_state_checks",
            "logit_checks",
        )
    ):
        raise ValueError("missing live verification branch")
    write(
        output / "summary.json",
        {
            "engine": digest(engine),
            "requests": len(plan),
            "counts": dict(total),
            "offline_nominations": dict(parity),
            "sha256": digest(output / "traces.json"),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("engine", "target", "parent", "models", "rows", "live", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    run(**vars(p.parse_args()))
