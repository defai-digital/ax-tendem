"""Train and screen independent feature encoders on native Qwen4 tool trajectories."""

import argparse
import json
import shutil
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from chat_scale_student import dataset, fit, traces
from compact_prepacked_study import archived
from direct_features import EOS
from native_pair import write
from native_parameter_slot import TRAIN
from native_tool_candidates import fragment_ids, transitions
from native_tool_panel import functions
from repository_edits import TOKENIZER
from safetensors.torch import load_file, save_file
from suffix_precedence import RECEIPTS, SUFFIX
from suffix_student import digest
from toolcall_panel import SOURCE

PARENT = "bb6565258af8199670f84ac4da2d36896b728a0e59a1ca6af68f04189988d19a"
TIMING = "729d405c2c338b250ba524b985d1ea45e7dfcaac35c8616c1252a5647307a9fb"
MARGINS = (None, 192, 128, 96, 64, 32)


def base_schedules(receipt, items, tokenizer, table):
    schedules = []
    for case, req, ids in zip(
        receipt["ids"], receipt["requests"], receipt["output_ids"], strict=True
    ):
        fragments = fragment_ids(functions(items[int(case)]), tokenizer)
        cap, steps = transitions(req, ids, table, fragments)
        schedules.append(
            (
                cap,
                [
                    (base if base is not None else schema if width >= 4 else None, gold)
                    for base, width, schema, gold, _ in steps
                ],
            )
        )
    return schedules


def subset(data, schedules):
    labels = [None if y in EOS else y for y in data["gold"].tolist()]
    if labels != [gold for _, steps in schedules for _, gold in steps]:
        raise ValueError("training row labels differ from the pinned teacher")
    mask, sizes = [], []
    for cap, steps in schedules:
        selected = [
            base is None and pos + 2 < cap for pos, (base, _) in enumerate(steps)
        ]
        mask.extend(selected)
        sizes.append((cap, [None] * sum(selected)))
    mask = torch.tensor(mask, dtype=torch.bool)
    return {"x": data["x"][mask], "gold": data["gold"][mask], "schedules": sizes}


def cost_table(timing, arm="control"):
    stats = archived(timing, TIMING)["panels"]["native-tool"]["arms"][arm][
        "counts_by_launch"
    ]
    total = {k: sum(v) for k, v in stats.items()}
    hit, miss = total["accepted"], total["proposed"] - total["accepted"]
    empty = total["rounds"] - total["proposed"]
    return [
        total["accepted_verify_us"] / hit / 1000,
        total["rejected_verify_us"] / miss / 1000,
        (total["verify_us"] - total["accepted_verify_us"] - total["rejected_verify_us"])
        / empty
        / 1000,
    ]


def screen(schedules, predictions, margin, costs, *, call_ms=0.4):
    totals = Counter(
        rounds=0, accepted=0, rejected=0, empty=0, calls=0, extra=0, extra_hit=0
    )
    for (cap, base), (neural_cap, neural) in zip(schedules, predictions, strict=True):
        if cap != neural_cap or len(base) != len(neural):
            raise ValueError("unaligned neural trajectory")
        for (_, gold), (label, _, _, _) in zip(base, neural, strict=True):
            if gold != (None if label in EOS else label):
                raise ValueError("capture and direct teacher label differ")
        i = 0
        while i < len(base):
            tok, gold = base[i]
            extra = False
            if i + 2 >= cap:
                tok = None
            elif tok is None and margin is not None:
                totals["calls"] += 1
                _, _, proposed, gap = neural[i]
                if proposed not in EOS and gap >= margin:
                    tok, extra = proposed, True
            hit = tok is not None and tok == gold
            totals["accepted" if hit else "empty" if tok is None else "rejected"] += 1
            totals["rounds"] += 1
            totals["extra"] += int(extra)
            totals["extra_hit"] += int(extra and hit)
            i += 1 + int(hit)
    totals["modeled_ms"] = (
        sum(
            totals[k] * v
            for k, v in zip(("accepted", "rejected", "empty"), costs, strict=True)
        )
        + call_ms * totals["calls"]
    )
    return totals


def save_encoder(parent, parent_weights, encoder, dest, stage, metadata):
    dest.mkdir()
    for name in ("ids.json", "readout.safetensors", "readout.json"):
        shutil.copyfile(parent / name, dest / name)
    save_file(dict(parent_weights, encoder=encoder), dest / "token_fit.safetensors")
    student = json.loads((parent / "student.json").read_bytes())
    student["weights"]["token_fit"] = digest(dest / "token_fit.safetensors")
    student[stage] = metadata
    write(dest / "student.json", student)


def validate_parent(parent):
    manifest = archived(parent / (PARENT + ".json"), PARENT)
    for key, filename in (
        ("encoder", "token_fit.safetensors"),
        ("readout", "readout.safetensors"),
        ("ids", "ids.json"),
        ("student_config", "student.json"),
        ("readout_config", "readout.json"),
    ):
        if digest(parent / filename) != manifest[key + "_sha256"]:
            raise ValueError(f"unexpected parent file {filename}")


def run(model, parent, target, source, capture, timing, output):
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "fit"
        train_and_evaluate(model, parent, target, source, capture, timing, staged)
        staged.rename(output)


def train_and_evaluate(model, parent, target, source, capture, timing, output):
    from transformers import AutoTokenizer

    if digest(source) != SOURCE or digest(target / "tokenizer.json") != TOKENIZER:
        raise ValueError("unexpected source or tokenizer")
    validate_parent(parent)
    table = {tuple(k): v for k, v in archived(model / "suffix.json", SUFFIX)["entries"]}
    tk = AutoTokenizer.from_pretrained(target, local_files_only=True)
    items = json.loads(source.read_bytes())
    costs = cost_table(timing)
    output.mkdir(parents=True, exist_ok=False)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    head = load_file(parent / "readout.safetensors")
    parent_weights = load_file(parent / "token_fit.safetensors")
    ids = torch.tensor(json.loads((parent / "ids.json").read_bytes()))
    encoders = {"parent": parent_weights["encoder"]}
    training = {}
    summary = {}
    thresholds = {}
    for split, sha in {"train": TRAIN, **RECEIPTS}.items():
        rec = archived(model / (split + ".json"), sha)
        meta = json.loads((capture / split / "features.json").read_bytes())
        if meta["output_ids"] != rec["output_ids"]:
            raise ValueError("feature capture differs from published target output")
        data = dataset([(capture / split, "features", rec["requests"])])
        base = base_schedules(rec, items, tk, table)
        if split == "train":
            residual = subset(data, base)
            for seed in (7351, 7352):
                enc, details = fit(
                    parent_weights["encoder"], head, ids, data, residual, seed, steps=96
                )
                label = str(seed)
                encoders[label] = enc
                metadata = dict(
                    parent=PARENT,
                    source=sha,
                    capture=meta["sha256"],
                    seed=seed,
                    updates=96,
                    residual_rows=len(residual["gold"]),
                    **details,
                )
                save_encoder(
                    parent,
                    parent_weights,
                    enc,
                    output / label,
                    "native_residual",
                    metadata,
                )
                training[label] = metadata
            continue
        summary[split] = {}
        for label, enc in encoders.items():
            neural = traces(data, enc, head, ids)
            metrics = {
                str(m): screen(base, neural, m, costs)
                for m in (
                    MARGINS
                    if split == "validation"
                    else dict.fromkeys((None, thresholds[label]))
                )
            }
            if split == "validation":
                thresholds[label] = min(
                    MARGINS, key=lambda m: metrics[str(m)]["modeled_ms"]
                )
            summary[split][label] = metrics
    passed = all(
        summary[s][k][str(thresholds[k])]["modeled_ms"]
        < summary[s][k]["None"]["modeled_ms"]
        for s in ("test", "confirmation")
        for k in training
    )
    write(
        output / "screen.json",
        {
            "costs_ms": costs,
            "neural_cost_ms": 0.4,
            "training": training,
            "thresholds": thresholds,
            "panels": summary,
            "passed": passed,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("model", "parent", "target", "source", "capture", "timing", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    run(**vars(p.parse_args()))
