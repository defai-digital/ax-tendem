"""Check exact ordered actions against an independent singleton replay of the fitted ranks."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
from compact_mtp import digest, serving_env, validate_target
from compact_prepacked_study import archived
from direct_features import read
from discriminant_rank_live import (
    RANK_WEIGHTS,
    arguments,
    cases,
    policies,
    validate_base,
)
from native_pair import write
from trained_head_schedule import route


def check_trace(stdout, stderr, requests, output_ids, expected):
    rows = [json.loads(line) for line in stdout.splitlines()]
    markers, actions = [], []
    for line in stderr.splitlines():
        if line.startswith("AX_RANK_REQUEST "):
            markers.append(json.loads(line.split(" ", 1)[1]))
            actions.append([])
        elif line.startswith("AX_RANK_ACTION "):
            if not actions:
                raise ValueError("action precedes its request")
            actions[-1].append(json.loads(line.split(" ", 1)[1]))
    if markers != [[r["token_ids"], r["max_new_tokens"]] for r in requests]:
        raise ValueError("trace request order differs from plan")
    if [row["token_ids"] for row in rows] != output_ids:
        raise ValueError("trace output differs from direct")
    if len(expected) != len(requests) or actions != expected:
        raise ValueError("ordered proposal trace differs from independent replay")
    return actions


def margin_witnesses(traces):
    """Count visited positions where raising only the margin suppresses a proposal."""
    result = {}
    for loose, strict in (("nested64", "nested64-m32"), ("nested128-m12", "nested128")):
        count = 0
        example = None
        for i, (a, b) in enumerate(zip(traces[loose], traces[strict], strict=True)):
            at_strict = {pos: token for pos, token, copied, _ in b if not copied}
            for pos, token, copied, _ in a:
                if copied or pos not in at_strict:
                    continue
                other = at_strict[pos]
                if other == token:
                    continue
                if other != -1 or token < 0:
                    raise ValueError("fixed-rank margin changed the preferred token")
                count += 1
                if example is None:
                    example = {"request": i, "position": pos, "proposal": token}
        if not count:
            raise ValueError(
                "fresh requests never distinguish the two admission margins"
            )
        result[loose] = {"count": count, "first": example}
    return result


def proposals(rows, weights, ids, margin):
    import mlx.core as mx

    encoder = weights["encoder"].astype(mx.float32)
    readout = weights["rows"].T
    pred = []
    for row in rows[:-1]:
        features = mx.concatenate(
            [
                mx.fast.rms_norm(
                    mx.array(row[k].copy()).reshape(1, 1, 2048), None, 1e-6
                )
                for k in ("hidden", "embedding")
            ],
            axis=-1,
        )
        hidden = (features @ encoder).astype(mx.bfloat16)
        scores = np.asarray(
            (hidden @ readout).astype(mx.float32) + weights["bias"]
        ).ravel()
        if not np.isfinite(scores).all():
            raise ValueError("non-finite proposal scores")
        second, first = np.partition(scores, -2)[-2:]
        pred.append(int(ids[scores.argmax()]) if first - second >= margin else -1)
    return pred


def audit(trace_engine, target, plan, capture, models, fisher, base, timed, output):
    import mlx.core as mx

    validate_target(target)
    validate_base(base)
    ids = json.loads((base / "ids.json").read_bytes())
    requests = [c["request"] for c in cases(plan)]
    groups = read(capture, "features", requests)
    output_ids = json.loads((capture / "features.json").read_bytes())["output_ids"]
    summary = json.loads((timed / "summary.json").read_bytes())
    results = {}
    for arm, (name, margin) in policies(models).items():
        weight = fisher if name == "standalone128" else models / (name + ".safetensors")
        if digest(weight) != RANK_WEIGHTS[name]:
            raise ValueError(f"unexpected {name} checkpoint")
        weights = mx.load(str(weight))
        passes = []
        for i, measured in enumerate(summary["order"]):
            if measured == arm:
                filename = f"{i}-{arm}.json"
                passes.append(
                    archived(timed / filename, summary["raw_sha256"][filename])
                )
        if len(passes) != 2 or any(
            [r["token_ids"] for r in run] != output_ids for run in passes
        ):
            raise ValueError(f"missing timed pass or different output for {arm}")
        expected = []
        for j, (req, rows) in enumerate(zip(requests, groups, strict=True)):
            pred = proposals(rows, weights, ids, margin)
            actions, counts = route(req, rows["token"].tolist(), pred, 224)
            if any(
                any(run[j]["stats"][k] != v for k, v in counts.items())
                for run in passes
            ):
                raise ValueError(f"timed counters differ on {arm} request {j}")
            expected.append([list(action) for action in actions])
        proc = subprocess.run(
            [trace_engine, target, *arguments(name, margin, models, base)],
            env=dict(serving_env(), AX_FLASH_NEXT_MTP_VERIFIER="batched"),
            input=json.dumps(requests),
            capture_output=True,
            text=True,
            check=True,
        )
        results[arm] = check_trace(
            proc.stdout, proc.stderr, requests, output_ids, expected
        )
    write(
        output,
        {
            "engine_sha256": digest(trace_engine),
            "capture_sha256": digest(capture / "features.bin"),
            "actions": results,
            "margin_witnesses": margin_witnesses(results),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in (
        "trace_engine",
        "target",
        "plan",
        "capture",
        "models",
        "fisher",
        "base",
        "timed",
        "output",
    ):
        parser.add_argument("--" + key.replace("_", "-"), type=Path, required=True)
    audit(**vars(parser.parse_args()))
