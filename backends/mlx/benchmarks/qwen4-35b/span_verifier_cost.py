"""Pair one-token, staged and deferred verification at the same target checkpoints."""

import argparse
import json
from pathlib import Path

from compact_mtp import HERE, digest, validate_target
from compact_prepacked_study import archived
from native_pair import invoke, write


def summarize(raw):
    if not raw:
        raise ValueError("empty matched-prefix study")
    totals = {}
    for rows in raw:
        if any(
            type(r.get(k)) is not int
            for r in rows
            for k in ("branch", "arm", "accepted", "ns")
        ):
            raise ValueError("expected integer branch, arm, acceptance and timing")
        for branch in range(3):
            measured = [r for r in rows if r["branch"] == branch]
            order = [r["arm"] for r in measured]
            if (
                len(order) != 6
                or sorted(order[:3]) != [0, 1, 2]
                or order[3:] != order[:3][::-1]
            ):
                raise ValueError("missing or unbalanced paired timing")
            for r in measured:
                if r["ns"] <= 0 or r["accepted"] != (
                    min(branch, 1) if r["arm"] == 0 else branch
                ):
                    raise ValueError("invalid verifier timing or acceptance")
                key = (branch, r["arm"])
                totals[key] = totals.get(key, 0) + r["ns"]
        if len(rows) != 18:
            raise ValueError("unexpected branch")
    return [
        {
            "accepted_of_two": branch,
            "mean_ms": {
                arm: totals[branch, i] / (2e6 * len(raw))
                for i, arm in enumerate(("one", "staged", "deferred"))
            },
        }
        for branch in range(3)
    ]


def run(engine, target, audit, output):
    validate_target(target)
    source = json.loads((HERE / "prompt-span-results.json").read_bytes())["audit"][
        "sha256"
    ]
    probes = archived(audit, source)["probes"]
    raw = invoke(engine, target, ["span-cost"], probes, True)
    write(
        output,
        {
            "source": source,
            "engine": digest(engine),
            "prefixes": len(probes),
            "matched": summarize(raw),
            "raw": raw,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("engine", "target", "audit", "output"):
        p.add_argument("--" + n, type=Path, required=True)
    run(**vars(p.parse_args()))
