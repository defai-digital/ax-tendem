"""Compare 96- and 172-request feature students at equal update and sampling budgets."""

import argparse
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from chat_scale_student import dataset, fit, traces
from compact_prepacked_study import archived
from direct_features import EOS
from native_anchor_gate import MANIFESTS, check_ids, verified_receipt
from native_anchor_live import FROZEN_PAIRS
from native_pair import write
from native_parameter_slot import TRAIN
from native_residual_feature import (
    MARGINS,
    PARENT,
    base_schedules,
    cost_table,
    save_encoder,
    screen,
    subset,
    validate_parent,
)
from native_tool_scale_data import FRESH_PLAN, TRAIN_PLAN
from repository_edits import TOKENIZER
from safetensors.torch import load_file
from suffix_precedence import RECEIPTS, SUFFIX
from suffix_student import digest
from toolcall_panel import SOURCE
from trained_feature_manifest import export

SCALE_MANIFESTS = {
    "7351": "c40c1aa3620a7e9c87bf8e3d3eef8309db263f8e48a3e33f23697f462d624da7",
    "7352": "f17a41bdff50771e0714bc1d2cd4904fd70f401ea7314324af9b9e1bbf99efed",
}
SCALE_FEATURES = {
    TRAIN_PLAN: "b76db96f004b0c4a1412f9aef579183e455adefe78129b0140da3c0e0074e8ce",
    FRESH_PLAN: "277944565b38c67e7a5b4171619a7b6c03dc062f5b0fef6b4f1a83afa32d0b79",
}


def expanded_receipt(folder, cases, plan_sha):
    receipt = json.loads((folder / "receipt.json").read_bytes())
    meta = json.loads((folder / "features.json").read_bytes())
    if (
        receipt["ids"] != [c["id"] for c in cases]
        or receipt["requests"] != [c["request"] for c in cases]
        or meta["sha256"] != SCALE_FEATURES[plan_sha]
        or receipt["features"] != meta["sha256"]
        or receipt["output_ids"] != meta["output_ids"]
        or receipt["plan"] != plan_sha
    ):
        raise ValueError(
            "fresh receipt differs from the verified capture or frozen plan"
        )
    return receipt


def with_anchors(base, outputs):
    anchors = dict(FROZEN_PAIRS)
    return [
        (
            cap,
            [
                (tok if tok is not None else anchors.get(ids[i]), gold)
                for i, (tok, gold) in enumerate(path)
            ],
        )
        for (cap, path), ids in zip(base, outputs, strict=True)
    ]


def unresolved_predictions(base, neural, vocabulary):
    """Classify margin-32 nominations at positions visited by the cheap control."""
    counts = Counter()
    for (cap, path), (neural_cap, seq) in zip(base, neural, strict=True):
        if cap != neural_cap or len(path) != len(seq):
            raise ValueError("misaligned neural trajectory")
        i = 0
        while i < len(path):
            token, gold = path[i]
            legal = i + 2 < cap
            if token is None and legal:
                label, _, nomination, gap = seq[i]
                if gold != (None if label in EOS else label):
                    raise ValueError("neural successor differs from teacher")
                if gold is None:
                    counts["terminal"] += 1
                elif gold not in vocabulary:
                    counts["outside_shortlist"] += 1
                elif nomination != gold:
                    counts["wrong_top1"] += 1
                elif gap < 32:
                    counts["correct_low_margin"] += 1
                else:
                    counts["correct_admitted"] += 1
            i += 1 + (legal and token is not None and token == gold)
    return counts


def oracle_cost(base, neural, costs, *, margin=32, call_ms=0.4):
    """Optimistic cost with a free, next-token-aware admission decision."""
    total = 0.0
    for (cap, path), (other_cap, seq) in zip(base, neural, strict=True):
        if cap != other_cap or len(path) != len(seq):
            raise ValueError("misaligned oracle trajectory")
        tail = [0.0] * (len(path) + 2)
        for i in reversed(range(len(path))):
            token, gold = path[i]
            label, _, nomination, gap = seq[i]
            if gold != (None if label in EOS else label):
                raise ValueError("oracle label differs from the direct teacher")
            if i + 2 >= cap:
                token = None
            if token is None:
                tail[i] = costs[2] + tail[i + 1]
                if (
                    i + 2 < cap
                    and gold is not None
                    and nomination == gold
                    and gap >= margin
                ):
                    tail[i] = min(tail[i], call_ms + costs[0] + tail[i + 2])
            elif token == gold:
                tail[i] = costs[0] + tail[i + 2]
            else:
                tail[i] = costs[1] + tail[i + 1]
        total += tail[0]
    return total


def train(
    model,
    parent,
    controls,
    capture,
    plan,
    extra,
    target,
    source,
    timing,
    output,
    ranking=False,
):
    from transformers import AutoTokenizer

    if digest(source) != SOURCE or digest(target / "tokenizer.json") != TOKENIZER:
        raise ValueError("unexpected corpus or tokenizer")
    validate_parent(parent)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    costs = cost_table(timing, "candidate")
    tk = AutoTokenizer.from_pretrained(target, local_files_only=True)
    items = json.loads(source.read_bytes())
    suffix = {
        tuple(k): v for k, v in archived(model / "suffix.json", SUFFIX)["entries"]
    }

    old = verified_receipt(model, capture, "train", TRAIN)
    new = expanded_receipt(
        extra / "train", archived(plan / "train.json", TRAIN_PLAN), TRAIN_PLAN
    )
    seen = set()
    check_ids(old["ids"], seen)
    check_ids(new["ids"], seen)
    data = dataset(
        [
            (capture / "train", "features", old["requests"]),
            (extra / "train", "features", new["requests"]),
        ]
    )
    base = base_schedules(old, items, tk, suffix) + base_schedules(
        new, items, tk, suffix
    )
    residual = subset(data, base)
    weights = load_file(parent / "token_fit.safetensors")
    head = load_file(parent / "readout.safetensors")
    ids = torch.tensor(json.loads((parent / "ids.json").read_bytes()))
    output.mkdir()
    encoders, selected, panels, bundles = {}, {}, {}, {}
    reference_prefix, fitted_prefix = ("172-", "rank-") if ranking else ("96-", "172-")
    references = SCALE_MANIFESTS if ranking else MANIFESTS
    for seed, sha in references.items():
        control = controls / ("172-" + seed if ranking else seed)
        if export(control, 32, 224).stem != sha:
            raise ValueError("unexpected control checkpoint")
        encoders[reference_prefix + seed] = load_file(
            control / "token_fit.safetensors"
        )["encoder"]
        encoder, details = fit(
            weights["encoder"],
            head,
            ids,
            data,
            residual,
            int(seed),
            steps=96,
            ranking=ranking,
        )
        arm = fitted_prefix + seed
        encoders[arm] = encoder
        dest = output / arm
        metadata = {
            "parent": PARENT,
            "seed": int(seed),
            "updates": 96,
            "training_requests": len(seen),
            "residual_rows": len(residual["gold"]),
            "original_training_receipt": TRAIN,
            "additional_plan": TRAIN_PLAN,
            "additional_capture": new["features"],
            **details,
        }
        if ranking:
            metadata["ranking_margin"] = 32
            metadata["ranking_weight"] = 0.5
        save_encoder(
            parent,
            weights,
            encoder,
            dest,
            "native_tool_ranking" if ranking else "native_tool_scale",
            metadata,
        )
        bundles[arm] = export(dest, 32, 224).stem

    for split in (*RECEIPTS, "fresh"):
        if split == "fresh":
            rec = expanded_receipt(
                extra / split, archived(plan / "fresh.json", FRESH_PLAN), FRESH_PLAN
            )
            folder = extra / split
        else:
            rec = verified_receipt(model, capture, split, RECEIPTS[split])
            folder = capture / split
        check_ids(rec["ids"], seen)
        base = with_anchors(base_schedules(rec, items, tk, suffix), rec["output_ids"])
        data = dataset([(folder, "features", rec["requests"])])
        panels[split] = {}
        for arm, encoder in encoders.items():
            neural = traces(data, encoder, head, ids)
            margins = (
                MARGINS
                if split == "validation"
                else dict.fromkeys((None, 32, selected[arm]))
            )
            scores = {str(m): screen(base, neural, m, costs) for m in margins}
            if split == "fresh":
                scores["unresolved_at_32"] = unresolved_predictions(
                    base, neural, set(ids.tolist())
                )
            scores["oracle_at_32_ms"] = oracle_cost(base, neural, costs)
            panels[split][arm] = scores
            if split == "validation":
                selected[arm] = min(MARGINS, key=lambda m: scores[str(m)]["modeled_ms"])
    passed = True
    for split in ("test", "confirmation", "fresh"):
        for seed in MANIFESTS:
            a, b = fitted_prefix + seed, reference_prefix + seed
            scores = panels[split]
            passed &= scores[a][str(selected[a])]["modeled_ms"] < min(
                scores[b][str(selected[b])]["modeled_ms"],
                scores[a]["None"]["modeled_ms"],
            )
    write(
        output / "screen.json",
        {
            "costs_ms": costs,
            "manifests": {**references, **bundles},
            "selected": selected,
            "panels": panels,
            "passed": passed,
        },
    )


def run(output, **kwargs):
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "fit"
        train(**kwargs, output=staged)
        staged.rename(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "model",
        "parent",
        "controls",
        "capture",
        "plan",
        "extra",
        "target",
        "source",
        "timing",
        "output",
    ):
        p.add_argument("--" + k, type=Path, required=True)
    p.add_argument(
        "--ranking",
        action="store_true",
        help="Compare the ranking loss with the v0.3.47 172-request checkpoints in --controls.",
    )
    run(**vars(p.parse_args()))
