"""Compare the released feature student and native MTP at identical direct prefixes."""

import argparse
import json
import math
from collections import Counter
from pathlib import Path

from compact_handoff import counts
from compact_mtp import HERE, digest, validate_target
from compact_prepack import ORIGINAL_PACKED_Q4
from compact_prepacked_study import archived
from direct_features import EOS, prompts
from feature_basis import extra_plans
from feature_prefix_copy import PARENT, copy_candidate
from native_pair import invoke, write


def released_copy(history):
    token, bucket = copy_candidate(history)
    return token if bucket is not None and (234 >> bucket) & 1 else None


def align(req, ids, student, mtp):
    cap = req["max_new_tokens"]
    if (
        not 1 <= cap <= 128
        or len(ids) > cap
        or any(type(i) is not int or not 0 <= i <= 248076 or i in EOS for i in ids)
    ):
        raise ValueError("bad direct reference")
    first = student["first"]
    if (
        type(first) is not int
        or type(mtp["first"]) is not int
        or first != mtp["first"]
        or (ids and first != ids[0])
        or (not ids and first not in EOS)
    ):
        raise ValueError("different initial target decision")
    expected = min(len(ids), cap - 1)
    if any(len(t["anchors"]) != expected for t in (student, mtp)):
        raise ValueError("incomplete direct-prefix coverage")
    rows = []
    history = list(req["token_ids"])
    for i, (f, m) in enumerate(zip(student["anchors"], mtp["anchors"], strict=True)):
        a, g, best, rank, ties = m
        history.append(ids[i])
        if (
            type(a) is not int
            or type(g) is not int
            or type(f["gold"]) is not int
            or type(f["anchor"]) is not int
            or (f["copy"] is not None and type(f["copy"]) is not int)
            or a != ids[i]
            or f["anchor"] != a
            or f["gold"] != g
            or (g != ids[i + 1] if i + 1 < len(ids) else g not in EOS)
            or f["copy"] != released_copy(history)
        ):
            raise ValueError("incorrect target history or copy proposal")
        for pred, r in ((best, rank), (f["best"], f["rank"])):
            if (
                type(pred) is not int
                or not 0 <= pred <= 248076
                or type(r) is not int
                or not 1 <= r <= 248320
                or (r == 1) != (pred == g)
            ):
                raise ValueError("invalid target rank")
        if (
            type(ties) is not int
            or not 1 <= ties <= 248320
            or type(f["margin"]) not in (float, int)
            or not math.isfinite(f["margin"])
            or f["margin"] < 0
        ):
            raise ValueError("invalid score row")
        rows.append({**f, "mtp": best, "mtp_rank": rank})
    return rows


def rounds_at(rows, cap, arm):
    if arm not in ("mtp", "copy", "feature-copy"):
        raise ValueError("unknown proposal policy")
    offset = 0
    while offset < len(rows):
        r = rows[offset]
        guess = r["mtp"] if arm == "mtp" else r["copy"]
        if arm == "feature-copy" and guess is None:
            guess = r["best"]
        can_propose = offset + 2 < cap and guess is not None
        hit = can_propose and guess == r["gold"] and guess not in EOS
        yield offset, can_propose, hit
        offset += 1 + int(hit)


def replay(rows, cap, arm):
    rounds = list(rounds_at(rows, cap, arm))
    return (
        len(rounds),
        sum(proposed for _, proposed, _ in rounds),
        sum(hit for _, _, hit in rounds),
    )


def analyze(rows, cap, positions=None):
    counts = Counter()
    for i in range(len(rows)) if positions is None else positions:
        r = rows[i]
        if i + 2 >= cap or r["gold"] in EOS:
            continue
        group = "abstain" if r["copy"] is None else "copy"
        s = r["best"] == r["gold"]
        m = r["mtp"] == r["gold"]
        counts[
            (
                group,
                "both"
                if s and m
                else "student_only"
                if s
                else "mtp_only"
                if m
                else "neither",
            )
        ] += 1
        if not s and m:
            counts[
                (
                    group,
                    "mtp_only_student_top5"
                    if r["rank"] <= 5
                    else "mtp_only_student_top16"
                    if r["rank"] <= 16
                    else "mtp_only_student_outside16",
                )
            ] += 1
    return counts


def run(engine, target, four, parent, repository, prior, recent, workflows, output):
    validate_target(target)
    if (
        digest(parent / "token_fit.safetensors") != PARENT
        or digest(four / "mtp.safetensors") != ORIGINAL_PACKED_Q4
    ):
        raise ValueError("unexpected drafter")
    output.mkdir(parents=True, exist_ok=False)
    summary = {}
    seen = {
        tuple(r["token_ids"]) for r in prompts("train") + extra_plans()["extra_train"]
    }
    for label, folder, manifest, section in (
        ("historical", repository, "repository-edit-results.json", None),
        ("six_edits", prior, "prompt-span-results.json", "confirmation"),
        ("eight_edits", recent, "gated-span-results.json", None),
        ("workflows", workflows, "feature-prefix-copy-results.json", "workflows"),
    ):
        receipt = json.loads((HERE / manifest).read_bytes())
        hashes = (receipt if section is None else receipt[section])["raw_sha256"]

        def load(name):
            return archived(folder / name, hashes[name])

        cases = load("plan.json")
        reqs = [c["request"] for c in cases]
        for req in reqs:
            key = tuple(req["token_ids"])
            if key in seen:
                raise ValueError("audit input repeats a training or evaluation request")
            seen.add(key)
        direct = load("0-direct.json")
        feature = invoke(engine, target, ["student-scores", parent], reqs, True)
        teacher = invoke(engine, target, ["mtp-scores", four], reqs, True)
        arms = {
            "mtp": "original512-affine4",
            "copy": "copy-only",
            "feature-copy": "copy" if label == "workflows" else "feature-copy",
        }
        controls = {}
        for arm, name in arms.items():
            names = [n for n in hashes if n.split("-", 1)[-1] == name + ".json"]
            if arm == "feature-copy" and label in ("six_edits", "eight_edits"):
                if names:
                    raise ValueError("unexpected single-copy feature arm")
                continue
            if len(names) != 2:
                raise ValueError(f"missing paired serving controls for {arm}")
            controls[arm] = [load(n) for n in names]
            if any(len(batch) != len(cases) for batch in controls[arm]):
                raise ValueError("incomplete serving control")
        total = Counter()
        visited = Counter()
        for i, (c, d, f, m) in enumerate(
            zip(cases, direct, feature, teacher, strict=True)
        ):
            req = c["request"]
            rows = align(req, d["token_ids"], f, m)
            for arm, batches in controls.items():
                schedule = replay(rows, req["max_new_tokens"], arm)
                if any(
                    schedule != counts(batch[i])
                    or batch[i]["token_ids"] != d["token_ids"]
                    for batch in batches
                ):
                    raise ValueError(
                        f"{label}/{c['id']}: mismatch with serving counters for {arm}"
                    )
            cap = req["max_new_tokens"]
            total.update(analyze(rows, cap))
            visited.update(
                analyze(
                    rows, cap, (i for i, _, _ in rounds_at(rows, cap, "feature-copy"))
                )
            )
        path = output / (label + ".json")
        write(
            path,
            {
                "plan_sha256": hashes["plan.json"],
                "direct_sha256": hashes["0-direct.json"],
                "student": feature,
                "mtp": teacher,
            },
        )
        summary[label] = {
            "requests": len(reqs),
            "matched_live_counters": sorted(controls),
            "sha256": digest(path),
            "feature_schedule_abstentions": {
                k: v for (part, k), v in visited.items() if part == "abstain"
            },
            "counts": {
                g: {k: v for (part, k), v in total.items() if part == g}
                for g in ("copy", "abstain")
            },
        }
        write(output / "summary.json", {"engine": digest(engine), "panels": summary})
        print(label, summary[label]["counts"]["abstain"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "engine",
        "target",
        "four",
        "parent",
        "repository",
        "prior",
        "recent",
        "workflows",
        "output",
    ):
        p.add_argument("--" + k, required=True, type=Path)
    run(**vars(p.parse_args()))
