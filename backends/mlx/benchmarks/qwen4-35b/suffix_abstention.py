"""Compare Qwen4 target steps on abstention while holding every proposal fixed."""

import argparse
import json
from pathlib import Path

from compact_mtp import validate_target
from compact_prepacked_study import archived
from native_pair import invoke, write
from native_tool_replication import PANEL
from original512_prepacked import measure
from suffix_precedence import SUFFIX
from suffix_student import lookup, prepare, replay

REFERENCE = "905f3da4b5b5790f138bef9067601d505a574db297bc6e27e7e140949281fae1"
SINGLE = "75728d5f6b92e66b0826f2f5a4066bf5b99655aca77d30d8c9840bfdf7f10bc3"
COUNTERS = ("rounds", "proposed", "accepted", "copied")


def boundary_requests(cases, refs, table):
    """Exercise caps around adjacent abstentions, acceptances and rejections."""
    wanted = {
        ("empty", "hit"),
        ("empty", "reject"),
        ("empty", "empty"),
        ("reject", "empty"),
    }
    transitions = {}
    tests = []
    for case, ref in zip(cases, refs, strict=True):
        req, ids = case["request"], ref["token_ids"]
        cap, steps = prepare([(req, ids)])[0]
        pos = 0
        previous = None
        while pos < len(steps):
            history, copy, gold = steps[pos]
            guess = copy if copy is not None else lookup(history, table)
            proposed = pos + 2 < cap and guess is not None
            hit = proposed and guess == gold
            outcome = ("hit" if hit else "reject") if proposed else "empty"
            pair = previous, outcome
            if pair in wanted and pos + 4 <= len(ids):
                transitions["-then-".join(pair)] = (case["id"], pos)
                wanted.remove(pair)
                for cut in sorted({1, 2, 3, 4, pos + 2, pos + 3, pos + 4}):
                    tests.append((dict(req, max_new_tokens=cut), ids[:cut]))
            pos += 1 + int(hit)
            previous = outcome
        if not wanted:
            return tests, transitions
    raise ValueError(f"missing boundary transitions: {sorted(wanted)}")


def check(row, req, ids, table):
    expected = replay(prepare([(req, ids)]), table)
    if row["token_ids"] != ids or any(row["stats"][k] != expected[k] for k in COUNTERS):
        raise ValueError("token stream or proposal schedule differs from direct replay")


def run(engine, target, model, study, single, output):
    validate_target(target)
    table = {tuple(k): v for k, v in archived(model, SUFFIX)["entries"]}
    cases = archived(study / "plan.json", PANEL)
    refs = archived(study / "live/0-direct.json", REFERENCE)
    old = archived(single, SINGLE)
    routes = {
        "control": ["suffix-copy", model],
        "candidate": ["suffix-direct-step", model],
    }
    measure(
        engine,
        target,
        cases,
        refs,
        old,
        tuple(routes),
        routes,
        [("candidate", "control")],
        output,
        same_counts=tuple(routes),
    )
    metrics = {}
    summary = json.loads((output / "summary.json").read_bytes())
    for i, arm in enumerate(summary["launch_order"]):
        filename = f"{i}-{arm}.json"
        rows = archived(output / filename, summary["raw_sha256"][filename])
        empty = elapsed = 0
        for case, row, ref in zip(cases, rows, refs, strict=True):
            check(row, case["request"], ref["token_ids"], table)
            s = row["stats"]
            empty += s["rounds"] - s["proposed"]
            elapsed += (
                s["verify_us"] - s["accepted_verify_us"] - s["rejected_verify_us"]
            )
        metrics[filename] = {"empty_rounds": empty, "empty_verify_us": elapsed}
    write(output / "abstentions.json", metrics)
    boundaries(engine, target, cases, refs, table, routes, output)


def boundaries(engine, target, cases, refs, table, routes, output):
    tests, positions = boundary_requests(cases, refs, table)
    checked = {}
    for arm, command in routes.items():
        rows = invoke(engine, target, command, [req for req, _ in tests], True)
        for (req, ids), row in zip(tests, rows, strict=True):
            check(row, req, ids, table)
        checked[arm] = rows
    write(
        output / "boundaries.json",
        {
            "transitions": positions,
            "caps": [req["max_new_tokens"] for req, _ in tests],
            "rows": checked,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("engine", "target", "model", "study", "single", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    run(**vars(parser.parse_args()))
