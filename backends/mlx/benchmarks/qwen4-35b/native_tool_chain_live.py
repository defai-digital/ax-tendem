"""Compare an independent two-token chain to singleton, direct and native MTP on M2."""

import argparse
import json
from pathlib import Path

from compact_mtp import digest, validate_target
from compact_prepack import ORIGINAL_PACKED_Q4
from compact_prepacked_study import archived
from native_pair import invoke, write
from native_tool_chain import measure as replay_chain
from native_tool_replication import PANEL
from original512_prepacked import measure
from prompt_spans import check_branches
from suffix_precedence import SUFFIX
from suffix_student import prepare


def run(engine, target, model, mtp, study, output):
    validate_target(target)
    if digest(mtp / "mtp.safetensors") != ORIGINAL_PACKED_Q4:
        raise ValueError("unexpected Qwen MTP sidecar")
    table = {tuple(k): v for k, v in archived(model, SUFFIX)["entries"]}
    cases = archived(study / "plan.json", PANEL)
    refs = archived(
        study / "live/0-direct.json",
        "905f3da4b5b5790f138bef9067601d505a574db297bc6e27e7e140949281fae1",
    )
    routes = {
        "direct": ["direct"],
        "single": ["suffix-copy", model],
        "chain": ["suffix-chain", model],
        "mtp": ["original512-affine4", mtp],
    }
    measure(
        engine,
        target,
        cases,
        refs,
        None,
        tuple(routes),
        routes,
        [("chain", r) for r in routes if r != "chain"],
        output,
        proposal_widths={"chain": 2},
    )
    audit(engine, target, model, cases, refs, table, output)


def audit(engine, target, model, cases, refs, table, output):
    stats = {}
    summary = json.loads((output / "summary.json").read_bytes())
    for i, arm in enumerate(summary["launch_order"]):
        if arm not in ("single", "chain"):
            continue
        checks = []
        for row, case in zip(
            json.loads((output / f"{i}-{arm}.json").read_bytes()), cases, strict=True
        ):
            counts = replay_chain(
                prepare([(case["request"], row["token_ids"])]),
                table,
                int(arm == "chain"),
            )
            if any(
                counts[k] != row["stats"][k]
                for k in ("rounds", "proposed", "accepted", "copied")
            ):
                raise ValueError(
                    "worker and replay disagree on proposal or verification counters"
                )
            checks.append(counts)
        stats[f"{i}-{arm}"] = checks
    write(output / "schedules.json", stats)

    checks = [
        (c["request"], r["token_ids"])
        for c, r in zip(cases, refs, strict=True)
        if len(r["token_ids"]) >= 9
    ][:4]
    if len(checks) != 4:
        raise ValueError("insufficient nonterminal branch probes")
    probes = [
        dict(token_ids=req["token_ids"] + ids[:n], max_new_tokens=4)
        for req, ids in checks
        for n in (0, 5)
    ]
    branches = invoke(engine, target, ["prompt-span-audit-deferred"], probes, True)
    check_branches(branches)
    caps = [dict(req, max_new_tokens=cap) for req, _ in checks for cap in range(1, 6)]
    rows = invoke(engine, target, ["suffix-chain", model], caps, True)
    for i, (req, row) in enumerate(zip(caps, rows, strict=True)):
        expected = checks[i // 5][1][: req["max_new_tokens"]]
        counts = replay_chain(prepare([(req, expected)]), table, 1)
        if row["token_ids"] != expected or any(
            counts[k] != row["stats"][k]
            for k in ("rounds", "proposed", "accepted", "copied")
        ):
            raise ValueError("chain differs at the token cap")
    write(
        output / "branches-and-caps.json",
        {"branches": branches, "cap_requests": caps, "cap_rows": rows},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("engine", "target", "model", "mtp", "study", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    run(**vars(p.parse_args()))
