"""Compare singleton MLX readouts with real serving and a fresh direct target trajectory."""

import argparse
import json
from pathlib import Path

import numpy as np
from compact_mtp import digest
from contrastive_confirmation import checkpoints, requests
from direct_features import EOS, read
from discriminant_rank import WIDE_IDS
from native_pair import write
from trained_head_schedule import route


def classify(group, weights, ids, margin):
    import mlx.core as mx

    enc = weights["encoder"].astype(mx.float32)
    rows = weights["rows"].T
    predictions = []
    one = sixteen = eligible = 0
    for row, gold in zip(group[:-1], group["token"][1:], strict=True):
        feature = mx.concatenate(
            [
                mx.fast.rms_norm(mx.array(row[k].copy()).reshape(1, 1, -1), None, 1e-6)
                for k in ("hidden", "embedding")
            ],
            axis=-1,
        )
        z = (feature @ enc).astype(mx.bfloat16)
        scores = np.asarray((z @ rows).astype(mx.float32) + weights["bias"]).reshape(-1)
        if not np.isfinite(scores).all():
            raise ValueError("nonfinite serving scores")
        top = np.argsort(-scores, kind="stable")[:16]
        candidate = int(ids[top[0]])
        predictions.append(
            candidate if scores[top[0]] - scores[top[1]] >= margin else -1
        )
        if gold not in EOS:
            eligible += 1
            one += int(candidate == gold)
            sixteen += int(gold in ids[top])
    return predictions, {"top1": one, "top16": sixteen, "non_eos": eligible}


def audit(plan, capture, fisher, fitted, wide, calibration, primary, product, output):
    import mlx.core as mx

    settings = json.loads(calibration.read_bytes())
    cases = requests(plan)
    req = [v["request"] for v in cases]
    data = read(capture, "features", req)
    canonical = json.loads((capture / "features.json").read_bytes())["output_ids"]
    if digest(wide) != WIDE_IDS:
        raise ValueError("unexpected shortlist")
    ids = np.array(json.loads(wide.read_bytes()))
    suites = []
    for folder, key in ((primary, "launch_order"), (product, "order")):
        summary = json.loads((folder / "summary.json").read_bytes())
        suites.append((folder, summary, key))
    results = {}
    for name, path in checkpoints(fisher, fitted):
        if digest(path) != settings[name]["sha256"]:
            raise ValueError("readout differs from calibration")
        weights = mx.load(str(path))
        checks = []
        arm = name.removesuffix("-7351")
        for folder, summary, key in suites:
            for idx, measured in enumerate(summary[key]):
                if measured != arm:
                    continue
                filename = f"{idx}-{arm}.json"
                if digest(folder / filename) != summary["raw_sha256"][filename]:
                    raise ValueError("timed result hash mismatch")
                batch = json.loads((folder / filename).read_bytes())
                if [r["token_ids"] for r in batch] != canonical:
                    raise ValueError("timed outputs differ from direct")
                checks.append(batch)
        expected = {"parent": 4, "uniform-7351": 2, "hard-7351": 2, "tail-7351": 2}.get(
            name, 0
        )
        if len(checks) != expected:
            raise ValueError(
                f"expected {expected} timed launches for {name}, found {len(checks)}"
            )
        records = []
        for i, (q, group) in enumerate(zip(req, data, strict=True)):
            predictions, quality = classify(
                group, weights, ids, settings[name]["margin"]
            )
            actions, counters = route(q, group["token"].tolist(), predictions, 224)
            calls = sum(
                not copied and pos + 2 < q["max_new_tokens"]
                for pos, _, copied, _ in actions
            )
            for batch in checks:
                if any(batch[i]["stats"][k] != v for k, v in counters.items()):
                    raise ValueError(f"live counter mismatch: {name} request {i}")
            records.append(dict(quality, **counters, head_calls=calls))
        results[name] = {
            "matched_counters": len(checks) * len(req),
            "requests": records,
        }
    rng = np.random.default_rng(7351)
    draws = rng.integers(len(req), size=(10000, len(req)))
    parent = results["parent"]["requests"]
    for info in results.values():
        paired = {}
        rows = info["requests"]
        for key in ("top1", "top16"):
            delta = np.array(
                [
                    (r[key] - p[key]) / p["non_eos"]
                    for r, p in zip(rows, parent, strict=True)
                ]
            )
            paired[key] = {
                "points": float(100 * delta.mean()),
                "paired_95_points": (
                    100 * np.quantile(delta[draws].mean(axis=1), [0.025, 0.975])
                ).tolist(),
            }

        def milliseconds(x):
            return (
                (x["rounds"] - x["proposed"]) * 17.677247371333703
                + (x["proposed"] - x["accepted"]) * 25.787
                + x["accepted"] * 30.27007486631016
                + x["head_calls"] * 0.36
            )

        a, b = (np.array([milliseconds(r) for r in batch]) for batch in (rows, parent))
        paired["estimated_cost"] = {
            "pct": float(100 * (a.sum() / b.sum() - 1)),
            "paired_95_pct": (
                100
                * np.quantile(
                    a[draws].sum(axis=1) / b[draws].sum(axis=1) - 1, [0.025, 0.975]
                )
            ).tolist(),
        }
        info["vs_parent"] = paired
    write(
        output,
        {
            "capture_sha256": digest(capture / "features.bin"),
            "calibration_sha256": digest(calibration),
            "models": results,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in (
        "plan",
        "capture",
        "fisher",
        "fitted",
        "wide",
        "calibration",
        "primary",
        "product",
        "output",
    ):
        parser.add_argument("--" + key, type=Path, required=True)
    audit(**vars(parser.parse_args()))
