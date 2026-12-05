"""Select suffix-copy buckets on validation, then time the frozen decision on three transfer panels."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from chat_scale_capture import chunks
from chat_scale_student import dataset, traces
from compact_mtp import validate_target
from compact_prepacked_study import archived
from confidence_student import replay
from direct_features import read
from discriminant_confirmation import bundle
from folded_comparators import validate_weights
from native_pair import write
from qwen4_copy_policy import copy_candidate
from safetensors.torch import load_file
from stream_capture import splits
from suffix_comparators import crossover

MASKS = (0, 128, 224, 232, 234, 255)
MODELS = ("parent", "frozen-0.5", "fisher")
CHAT_PLAN = "cab0c2c7bb8d3b17593a3db2bffc0486d723b73f4d2a88eb316fe313a05fdabc"
CHAT_REF = "54a305e18a1569fbb403daf5c5da5c8fb00845255b9d3f71cdcdb3282b0e6f91"
TRANSFER_PLAN = "b7c90f2b798772ef1feec95f61150aa4fed29717998e2e07dd55d11b8ffb2018"
TRANSFER_REF = "d0e6fecfca309cabf2be794be626e297664b5ff371662233adf3f8a9d0d31a0a"


def copy_tags(source):
    folder, split, requests = source
    tags = []
    for req, group in zip(requests, read(folder, split, requests), strict=True):
        history = list(req["token_ids"])
        seq = []
        for token in group["token"][:-1]:
            history.append(int(token))
            seq.append(copy_candidate(history))
        tags.append(seq)
    return tags


def with_mask(groups, tags, mask):
    result = []
    for (cap, seq), buckets in zip(groups, tags, strict=True):
        adjusted = []
        for (gold, default, pred, gap), (token, bucket) in zip(
            seq, buckets, strict=True
        ):
            copy = token if bucket is not None and mask & (1 << bucket) else None
            if mask == 234 and copy != default:
                raise ValueError("released copy policy disagrees with bucket replay")
            adjusted.append((gold, copy, pred, gap))
        result.append((cap, adjusted))
    return result


def screen(plan, rows, original, extra, study, parent, models, output):
    torch.set_num_threads(3)
    fit = json.loads((models / "validation.json").read_bytes())["selection"]
    ids = torch.tensor(json.loads((parent / "ids.json").read_bytes()))
    old = splits(original, extra, study)
    sources = {
        "chat": (rows / "val", "features", chunks(plan)["val"]),
        "code": old["code-validation"],
        "mixed": old["mixed-validation"],
    }
    grid = {k: {str(m): {} for m in MASKS} for k in MODELS}
    for panel, source in sources.items():
        data = dataset([source])
        tags = copy_tags(source)
        for name in MODELS:
            weights = load_file(models / (name + ".safetensors"))
            base = traces(data, weights["encoder"], weights, ids)
            for mask in MASKS:
                row = replay(with_mask(base, tags, mask), fit[name]["margin"])
                row["estimated_ms"] = row["target_ms"] + 0.4 * row["drafted"]
                grid[name][str(mask)][panel] = row
    selected = {}
    for name, arms in grid.items():
        ratios = {
            m: {
                k: row["estimated_ms"] / arms["234"][k]["estimated_ms"]
                for k, row in panels.items()
            }
            for m, panels in arms.items()
        }
        cost = {m: sum(vals.values()) / len(vals) for m, vals in ratios.items()}
        winner = min(arms, key=lambda m: (cost[m], m != "234"))
        selected[name] = {
            "mask": int(winner),
            "ratio": cost[winner],
            "vs_released": ratios[winner],
        }
    write(output, {"selected": selected, "grid": grid})


def serve(
    engine,
    comparator,
    target,
    public,
    tendem,
    four,
    folded,
    parent,
    models,
    calibration,
    chat,
    chat_ref,
    transfer,
    output,
):
    validate_target(target)
    validate_weights(public, tendem, four, folded)
    selection = json.loads(calibration.read_bytes())["selected"]
    margins = json.loads((models / "validation.json").read_bytes())["selection"]
    cases = [
        {"id": c["id"], "domain": "chat", "panel": "chat", "request": c["request"]}
        for c in archived(chat, CHAT_PLAN)
    ]
    refs = archived(chat_ref, CHAT_REF)["output_ids"]
    cases.extend(archived(transfer / "plan.json", TRANSFER_PLAN))
    refs.extend(
        row["token_ids"] for row in archived(transfer / "0-direct.json", TRANSFER_REF)
    )
    if len(cases) != len(refs):
        raise ValueError("reference count differs from request count")
    with TemporaryDirectory() as tmp:
        arms = {"direct": (engine, ["direct"], False)}
        comparisons = []
        for name in ("frozen-0.5", "fisher", "parent"):
            dest = Path(tmp) / name
            bundle(parent, load_file(models / (name + ".safetensors")), dest, name)
            for mask in dict.fromkeys((selection[name]["mask"], 234)):
                lane = f"{name}-{mask}"
                arms[lane] = (
                    engine,
                    [
                        "gated-feature",
                        dest,
                        dest,
                        str(margins[name]["margin"]),
                        str(mask),
                    ],
                    True,
                )
            chosen = f"{name}-{selection[name]['mask']}"
            comparisons.extend(
                (chosen, other)
                for other in (
                    f"{name}-234",
                    "public",
                    "tendem",
                    "direct",
                    "mtp",
                    f"parent-{selection['parent']['mask']}",
                )
                if other != chosen
            )
        arms.update(
            public=(comparator, ["public", public], False),
            tendem=(comparator, ["tendem", tendem], False),
            mtp=(engine, ["original512-affine4", four], True),
        )
        crossover(arms, cases, refs, comparisons, target, output, measure_memory=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)
    for fn, keys in [
        (screen, "plan rows original extra study parent models output"),
        (
            serve,
            "engine comparator target public tendem four folded parent models calibration chat chat_ref transfer output",
        ),
    ]:
        p = sub.add_parser(fn.__name__)
        p.set_defaults(fn=fn)
        for key in keys.split():
            p.add_argument(
                "--" + key.replace("_", "-"), dest=key, type=Path, required=True
            )
    args = vars(parser.parse_args())
    args.pop("fn")(**args)
