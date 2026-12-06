"""Replay native ranking checkpoints with the cost measured inside the Rust decoder."""

import argparse
import json
import math
from pathlib import Path

import torch
from chat_scale_student import dataset, traces
from compact_mtp import digest
from compact_prepacked_study import archived
from native_anchor_gate import verified_receipt
from native_folded_cost import RANKED, summarize
from native_residual_feature import MARGINS, base_schedules, screen
from native_tool_scale_data import FRESH_PLAN
from native_tool_scale_fit import expanded_receipt, oracle_cost, with_anchors
from repository_edits import TOKENIZER
from safetensors.torch import load_file
from suffix_precedence import RECEIPTS, SUFFIX
from toolcall_panel import SOURCE
from trained_feature_manifest import export

CACHE = "09d10d268244753650d3969d361980c1d554ce52a836d45ac7ed22d35754df01"
SCREEN = "7ffc2d0e37e21609c1da4716eecbb4585e4d8b18b6b264b75628bee8ee0ad705"


def measured_cost(folder, manifest):
    summary = json.loads((folder / "summary.json").read_bytes())
    if (
        summary["manifest"] != manifest
        or summary["cache_sha256"] != CACHE
        or digest(folder / "anchors.json") != CACHE
        or len(summary["passes"]) != 2
    ):
        raise ValueError("unmatched host measurement")
    times = []
    first_order = None
    for n, sha in enumerate(summary["passes"]):
        rows = archived(folder / f"pass-{n}.json", sha)
        ids = [row["id"] for row in rows]
        if len(rows) != 32 or len(set(ids)) != 32:
            raise ValueError("incomplete validation timing")
        if first_order is None:
            first_order = ids
        elif ids != first_order[::-1]:
            raise ValueError("validation passes are not mirrored")
        times.extend(r["calls"][i]["ns"] for r in rows for i in r["eligible_positions"])
    if summarize(times) != summary["control_abstentions"]:
        raise ValueError("raw timing differs from summary")
    cost = summary["control_abstentions"]["mean_ms"]
    if not math.isfinite(cost) or cost <= 0:
        raise ValueError("invalid measured cost")
    return cost


def candidate_ranks(scores, ids, gold):
    # IDs in the released shortlist are sorted. Ties go to the first row in serving.
    columns = torch.searchsorted(ids, gold).clamp_max(len(ids) - 1)
    values = scores.gather(1, columns[:, None])
    earlier = torch.arange(len(ids))[None, :] < columns[:, None]
    ranks = 1 + (scores > values).sum(1) + ((scores == values) & earlier).sum(1)
    return torch.where(ids[columns] == gold, ranks, len(ids) + 1)


def ranked_bounds(data, weights, base, seq, costs, denominator):
    encoder, head, ids = weights
    coordinates = data["x"] @ encoder.float()
    ranks = []
    for z, gold in zip(coordinates.split(64), data["gold"].split(64), strict=True):
        scores = (z.bfloat16() @ head["rows"].T).float() + head["bias"]
        ranks.extend(candidate_ranks(scores, ids, gold).tolist())
    bounds = {}
    for k in (1, 2, 4, 16, len(ids)):
        it = iter(ranks)
        proposals = [
            (
                cap,
                [
                    (gold, copy, gold if next(it) <= k else -1, 0)
                    for gold, copy, _, _ in path
                ],
            )
            for cap, path in seq
        ]
        if next(it, None) is not None:
            raise ValueError("ranks disagree with the captured trajectory")
        bounds[k] = 100 * (
            1 - oracle_cost(base, proposals, costs, margin=0, call_ms=0) / denominator
        )
    return bounds


def run(
    target,
    source,
    model,
    release,
    capture,
    extra,
    plan,
    measurement,
    seed,
    rank_bounds=False,
):
    from transformers import AutoTokenizer

    if digest(source) != SOURCE or digest(target / "tokenizer.json") != TOKENIZER:
        raise ValueError("unexpected teacher source")
    bundle = release / "fit" / f"rank-{seed}"
    if export(bundle, 32, 224).stem != RANKED[seed]:
        raise ValueError("unexpected checkpoint")
    cost = measured_cost(measurement, RANKED[seed])
    reference = archived(release / "fit/screen.json", SCREEN)
    control = reference["costs_ms"]
    items = json.loads(source.read_bytes())
    tk = AutoTokenizer.from_pretrained(target, local_files_only=True)
    suffix = {
        tuple(k): v for k, v in archived(model / "suffix.json", SUFFIX)["entries"]
    }
    torch.set_num_threads(2)
    weights = (
        load_file(bundle / "token_fit.safetensors")["encoder"],
        load_file(bundle / "readout.safetensors"),
        torch.tensor(json.loads((bundle / "ids.json").read_bytes())),
    )
    panels = {}
    selected = None
    for split in (*RECEIPTS, "fresh"):
        if split == "fresh":
            folder = extra / split
            rec = expanded_receipt(
                folder, archived(plan / "fresh.json", FRESH_PLAN), FRESH_PLAN
            )
        else:
            folder = capture / split
            rec = verified_receipt(model, capture, split, RECEIPTS[split])
        base = with_anchors(base_schedules(rec, items, tk, suffix), rec["output_ids"])
        data = dataset([(folder, "features", rec["requests"])])
        seq = traces(data, *weights)
        rows = {
            m: screen(base, seq, m, control, call_ms=cost)
            for m in (
                MARGINS if split == "validation" else dict.fromkeys((None, selected))
            )
        }
        if split == "validation":
            selected = min(MARGINS, key=lambda m: rows[m]["modeled_ms"])
        perfect = [
            (cap, [(label, copy, label, 0) for label, copy, _, _ in path])
            for cap, path in seq
        ]
        denominator = rows[None]["modeled_ms"]
        oracle_savings = {
            name: 100
            * (
                1
                - oracle_cost(base, nominations, control, margin=0, call_ms=0)
                / denominator
            )
            for name, nominations in (
                ("current_top1", seq),
                ("perfect_successor", perfect),
            )
        }
        extra_bounds = {}
        if rank_bounds:
            bounds = ranked_bounds(data, weights, base, seq, control, denominator)
            if not math.isclose(
                bounds[1], oracle_savings["current_top1"], abs_tol=1e-9
            ):
                raise ValueError(
                    "candidate-rank oracle differs from the deployed top-1"
                )
            extra_bounds["top_k_oracle_savings_percent"] = bounds
        panels[split] = {
            **extra_bounds,
            "oracle_savings_percent": oracle_savings,
            "change_percent": 100
            * (rows[selected]["modeled_ms"] / rows[None]["modeled_ms"] - 1),
            "margins": {str(m): row for m, row in rows.items()},
        }
    return {
        "seed": seed,
        "call_ms": cost,
        "selected_margin": selected,
        "panels": panels,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in (
        "target",
        "source",
        "model",
        "release",
        "capture",
        "extra",
        "plan",
        "measurement",
    ):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--seed", choices=RANKED, required=True)
    p.add_argument(
        "--rank-bounds",
        action="store_true",
        help="Bound the benefit of choosing from deeper candidates.",
    )
    print(json.dumps(run(**vars(p.parse_args())), indent=2))
