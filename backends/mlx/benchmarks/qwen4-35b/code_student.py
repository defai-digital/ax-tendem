"""Capture code-generation trajectories and compare matched-budget independent student updates."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from compact_mtp import digest
from direct_features import EOS, capture, prompts, read
from feature_basis import extra_plans, inputs
from feature_prefix_copy import PARENT, replay, trajectories
from feature_student import SEED, features, tensor, token_fit
from native_pair import write
from safetensors.torch import load_file, save_file

PLAN = "c6f691807984a99e119a15804afaf254ff3a9fe210372ff8d0b084fd26fe2a84"


def requests(plan):
    if digest(plan) != PLAN:
        raise ValueError("unexpected pinned MBPP plan")
    entries = json.loads(plan.read_bytes())["splits"]
    reqs = {name: [x["request"] for x in values] for name, values in entries.items()}
    seen = {
        tuple(req["token_ids"])
        for req in prompts("train")
        + prompts("validation")
        + extra_plans()["extra_train"]
        + extra_plans()["confirmation"]
    }
    for group in reqs.values():
        for req in group:
            ids = tuple(req["token_ids"])
            if ids in seen:
                raise ValueError("repeated training or evaluation prompt")
            seen.add(ids)
    return reqs


def missed_positions(cap, trace):
    pos = 0
    result = []
    while pos < len(trace):
        gold, pred, copy, bucket = trace[pos]
        eligible = pos + 2 < cap and gold not in EOS
        copied = bucket is not None and bool(234 & (1 << bucket))
        hit = eligible and gold == (copy if copied else pred)
        if eligible and not copied and not hit:
            result.append(pos)
        pos += 1 + int(hit)
    return result


def fit(original, extra, target, parent, plan, rows, output):
    if digest(parent / "token_fit.safetensors") != PARENT:
        raise ValueError("unexpected frozen student")
    torch.set_num_threads(4)
    base = load_file(parent / "token_fit.safetensors")
    meta = json.loads((parent / "student.json").read_bytes())
    previous, _, shard, key, head = inputs(original, extra, target)
    reqs = requests(plan)
    code = {s: read(rows, s, rs) for s, rs in reqs.items()}
    mixed = previous["train"] + previous["extra_train"]
    traces = trajectories(code["train"], reqs["train"], base, head)
    hard = [missed_positions(cap, trace) for cap, trace in traces]
    rng = np.random.default_rng(4817)
    perm = rng.permutation(len(mixed))
    # Each code request and one independent mixed control contribute the same number
    # of labels. Miss indices are used only with the code request that produced them.
    budgets = {
        i: min(24, len(indices), len(mixed[perm[i]]) - 1)
        for i, indices in enumerate(hard)
        if indices and len(mixed[perm[i]]) > 1
    }
    if not budgets:
        raise ValueError("no matched training positions")
    models = {"parent": base}
    result = {
        "requests": len(budgets),
        "transitions": sum(budgets.values()),
        "updates": 48,
        "panels": {},
    }
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "models"
        stage.mkdir()
        for arm in ("previous", "all-code", "miss-code"):
            before, after = [], []
            for i, n in budgets.items():
                group = mixed[perm[i]] if arm == "previous" else code["train"][i]
                candidates = hard[i] if arm == "miss-code" else range(len(group) - 1)
                idx = np.sort(rng.choice(candidates, n, replace=False))
                before.append(group[idx])
                after.append(group[idx + 1])
            x = features(np.concatenate(before), "joint")
            y = np.concatenate(after)
            for seed in (SEED, SEED + 1):
                weights = token_fit(
                    x,
                    tensor(y, "hidden"),
                    y["token"],
                    base,
                    head,
                    shard,
                    key,
                    steps=48,
                    seed=seed,
                )
                name = f"{arm}-{seed}"
                folder = stage / name
                folder.mkdir()
                file = folder / "token_fit.safetensors"
                save_file(weights, file)
                write(
                    folder / "student.json",
                    {
                        **meta,
                        "weights": {"token_fit": digest(file)},
                        "continuation": {
                            "parent": PARENT,
                            "arm": arm,
                            "seed": seed,
                            "updates": 48,
                            "transitions": result["transitions"],
                        },
                    },
                )
                models[name] = load_file(file)
        for name, groups, rs in (
            ("code-validation", code["validation"], reqs["validation"]),
            ("code-test", code["test"], reqs["test"]),
            ("mixed-validation", previous["validation"], prompts("validation")),
            (
                "mixed-confirmation",
                previous["confirmation"],
                extra_plans()["confirmation"],
            ),
        ):
            result["panels"][name] = {
                k: replay(trajectories(groups, rs, m, head), 234)
                for k, m in models.items()
            }
        write(stage / "summary.json", result)
        stage.rename(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_subparsers(dest="mode", required=True)
    for mode, names in (
        ("capture", ("engine", "target", "plan", "output")),
        ("fit", ("original", "extra", "target", "parent", "plan", "rows", "output")),
    ):
        parser = modes.add_parser(mode)
        for name in names:
            parser.add_argument("--" + name, type=Path, required=True)
    args = vars(p.parse_args())
    mode = args.pop("mode")
    if mode == "capture":
        capture(args["engine"], args["target"], args["output"], requests(args["plan"]))
    else:
        fit(**args)
