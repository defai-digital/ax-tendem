"""Replay PyTorch and MLX head decisions on a verified Qwen4 serving trajectory."""

import argparse
import json
from pathlib import Path

from compact_mtp import digest
from direct_features import EOS, read
from native_pair import write
from qwen4_copy_policy import copy_candidate

METADATA = "7b1731388d6eb44cd17d8812860c6d98b2989f3e97e23996ffeeef60819e9f0d"
SERVING = {
    "1-candidate.json": "fcb9e292c4559538cabe356e1e80f3fa5bde8b2a4502d8fd5111c54392503a60",
    "6-candidate.json": "9000de70a67c7da42fb9eb92cfe993aaaa8b71b89e2e4a8b60b4b907a21298eb",
}


def route(req, gold, pred, mask):
    history = list(req["token_ids"])
    schedule = []
    pos = 0
    while pos + 1 < len(gold):
        history.append(gold[pos])
        copied = False
        token = -1
        if pos + 2 < req["max_new_tokens"]:
            copy, bucket = copy_candidate(history) if mask else (None, None)
            copied = bucket is not None and bool(mask & (1 << bucket))
            token = copy if copied else pred[pos]
        hit = token == gold[pos + 1] and token not in EOS
        schedule.append((pos, token, copied, hit))
        if hit:
            history.append(token)
        pos += 1 + int(hit)
    counts = {
        "rounds": len(schedule),
        "copied": sum(r[2] for r in schedule),
        "proposed": sum(r[1] >= 0 for r in schedule),
        "accepted": sum(r[3] for r in schedule),
    }
    return schedule, counts


def run(capture, report, reference, output, serving=None):
    recorded = json.loads(report.read_bytes())
    if (
        digest(reference) != recorded["reference_sha256"]
        or digest(capture / "features.json") != METADATA
    ):
        raise ValueError("incorrect reference or capture receipt")
    meta = json.loads((capture / "features.json").read_bytes())
    ref = json.loads(reference.read_bytes())
    if recorded["capture"] != meta["sha256"] or any(
        ref[k] != recorded[k]
        for k in (
            "manifest",
            "capture",
            "encoder",
            "readout",
            "ids",
            "margin",
            "copy_mask",
        )
    ):
        raise ValueError(
            "report and reference identify different models or trajectories"
        )
    reqs = meta["requests"]
    groups = read(capture, "features", reqs)
    expected = ref["proposals"]
    actual = expected.copy()
    changed = set()
    for row in recorded["mismatches"]:
        i = row["row"]
        if (
            type(i) is not int
            or not 0 <= i < len(actual)
            or i in changed
            or expected[i] != row["expected"]
            or row["actual"] == expected[i]
        ):
            raise ValueError("invalid row difference")
        actual[i] = row["actual"]
        changed.add(i)
    if len(changed) != recorded["different"] or len(actual) != recorded["rows"]:
        raise ValueError("inconsistent mismatch or row count")
    masks = [recorded["copy_mask"]]
    live = []
    if serving is not None:
        # v0.3.33 timed only the blended model, at margin 6 and mask 234.
        if (ref["encoder"], ref["readout"], ref["margin"]) != (
            "bd9fbfc1bc458422ed3ef0db408971c187ab14ed7e79a5bb68a40c1270fc3882",
            "c8a02b6221594a08ac24a2bec7a17d621f7885b9a012621b0144701ad4093767",
            6,
        ):
            raise ValueError("the archived serving references use another model")
        if 234 not in masks:
            masks.append(234)
        for name, sha in SERVING.items():
            path = serving / name
            if digest(path) != sha:
                raise ValueError("unexpected serving file")
            batch = json.loads(path.read_bytes())
            if [r["token_ids"] for r in batch] != meta["output_ids"]:
                raise ValueError("serving stream differs from direct capture")
            live.append(batch)
    results = {}
    for mask in masks:
        start = 0
        differences = []
        compared = 0
        for i, (req, group) in enumerate(zip(reqs, groups, strict=True)):
            tokens = group["token"].tolist()
            stop = start + len(tokens) - 1
            a, ref_counts = route(req, tokens, expected[start:stop], mask)
            b, counts = route(req, tokens, actual[start:stop], mask)
            if a != b:
                differences.append({"request": i, "mlx": ref_counts, "torch": counts})
            if mask == 234:
                for batch in live:
                    if ref_counts != {k: batch[i]["stats"][k] for k in ref_counts}:
                        raise ValueError(
                            f"MLX head replay disagrees with live counters on request {i}"
                        )
                    compared += int(ref_counts == counts)
            start = stop
        if start != len(actual):
            raise ValueError("incomplete schedule")
        results[str(mask)] = {
            "matched_request_schedules": len(groups) - len(differences),
            "requests": len(groups),
            "different_requests": differences,
            "matched_live_counter_sets": compared,
            "live_counter_sets": len(groups) * len(live) if mask == 234 else 0,
        }
    write(output, {"report_sha256": digest(report), "masks": results})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "report", "reference", "output", "serving"):
        parser.add_argument("--" + name, type=Path, required=name != "serving")
    run(**vars(parser.parse_args()))
