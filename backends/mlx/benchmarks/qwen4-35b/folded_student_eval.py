"""Measure full and shortlist folding against the same Qwen4 direct prefixes."""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch
from code_student import requests
from compact_mtp import digest
from direct_features import EOS, prompts, read
from feature_basis import extra_plans, inputs
from feature_prefix_copy import PARENT, copy_candidate, replay
from feature_student import features, pairs, select
from folded_student import VOCAB
from native_pair import write
from safetensors.torch import load_file


def token_ids(best, ids):
    tokens = best if ids is None else ids[best]
    if np.any(tokens < 0) or np.any(tokens > 248076):
        raise ValueError("folded readout selected an undefined tokenizer ID")
    return tokens


def nominate(coordinates, folder):
    file = folder / "readout.safetensors"
    meta = json.loads((folder / "readout.json").read_bytes())
    if digest(file) != meta["weights"]:
        raise ValueError("wrong readout weights")
    weights = mx.load(str(file))
    ids = None
    if meta["ids"] is not None:
        if digest(folder / "ids.json") != meta["ids"]:
            raise ValueError("wrong shortlist")
        ids = np.asarray(json.loads((folder / "ids.json").read_bytes()))
    n = meta["rows"]
    if (
        weights["rows"].shape != (n, 128)
        or weights["rows"].dtype != mx.bfloat16
        or weights["bias"].shape != (n,)
        or weights["bias"].dtype != mx.float32
        or (ids is None and n != VOCAB)
        or (
            ids is not None
            and (
                ids.shape != (n,)
                or not np.issubdtype(ids.dtype, np.integer)
                or n < 1
                or ids[0] < 0
                or ids[-1] > 248076
                or np.any(ids[1:] <= ids[:-1])
            )
        )
    ):
        raise ValueError("invalid folded readout or token map")
    result = []
    for z in coordinates.split(32):
        x = mx.array(z.numpy()).astype(mx.bfloat16)
        logits = (x @ weights["rows"].T).astype(mx.float32) + weights["bias"]
        if not mx.all(mx.isfinite(logits)).item():
            raise ValueError("nonfinite folded logits")
        best = np.asarray(mx.argmax(logits, axis=1))
        result.extend(token_ids(best, ids).tolist())
    return np.asarray(result)


def score(groups, reqs, guesses, parent_ids, full_ids, shortlist):
    offset = 0
    traces = []
    fallback = {
        "positions": 0,
        "parent_correct": 0,
        "correct": 0,
        "same_as_parent": 0,
        "lost_parent_hits": 0,
        "new_hits": 0,
        "full_winner_excluded": 0,
        "changed_despite_full_winner_present": 0,
        "gold_in_shortlist": 0,
    }
    for req, g in zip(reqs, groups, strict=True):
        history = req["token_ids"].copy()
        trace = []
        for i, (anchor, gold) in enumerate(
            zip(g["token"][:-1], g["token"][1:], strict=True)
        ):
            history.append(int(anchor))
            proposal, bucket = copy_candidate(history)
            token, parent = int(guesses[offset]), int(parent_ids[offset])
            if (
                i + 2 < req["max_new_tokens"]
                and gold not in EOS
                and (bucket is None or not (234 & (1 << bucket)))
            ):
                folded_id = int(full_ids[offset])
                fallback["lost_parent_hits"] += int(parent == gold and token != gold)
                fallback["new_hits"] += int(parent != gold and token == gold)
                fallback["full_winner_excluded"] += int(folded_id not in shortlist)
                fallback["changed_despite_full_winner_present"] += int(
                    folded_id in shortlist and token != folded_id
                )
                fallback["positions"] += 1
                fallback["parent_correct"] += int(parent == gold)
                fallback["correct"] += int(token == gold)
                fallback["same_as_parent"] += int(token == parent)
                fallback["gold_in_shortlist"] += int(int(gold) in shortlist)
            trace.append((int(gold), token, proposal, bucket))
            offset += 1
        traces.append((req["max_new_tokens"], trace))
    if offset != len(guesses) or offset != len(parent_ids) or offset != len(full_ids):
        raise ValueError("wrong number of nominations")
    return {
        "rounds": replay(traces, 234),
        "abstentions": fallback,
        "requests": [replay([req], 234) for req in traces],
    }


def run(original, extra, target, parent, models, code_plan, code_rows, output):
    if digest(parent / "token_fit.safetensors") != PARENT:
        raise ValueError("wrong frozen parent")
    torch.set_num_threads(4)
    data, _, _, _, head = inputs(original, extra, target)
    plans = {
        k: prompts(k) for k in ("validation", "evolution-panel", "ranked-head-holdout")
    }
    plans["confirmation"] = extra_plans()["confirmation"]
    code_requests = requests(code_plan)
    for k in ("validation", "test"):
        req = code_requests[k]
        name = "mbpp-" + k
        data[name] = read(code_rows, k, req)
        plans[name] = req
    base = load_file(parent / "token_fit.safetensors")
    shortlist = set(json.loads((models / "training/ids.json").read_bytes()))
    reports = {}
    for split, reqs in plans.items():
        groups = data[split]
        before, _ = pairs(groups)
        coords = features(before, "joint") @ base["encoder"].float()
        baseline = select(coords @ base["decoder"].float() + base["bias"].float(), head)
        pred = {
            "parent": baseline,
            **{name: nominate(coords, models / name) for name in ("full", "training")},
        }
        reports[split] = {
            k: score(groups, reqs, v, baseline, pred["full"], shortlist)
            for k, v in pred.items()
        }
    write(output, reports)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "original",
        "extra",
        "target",
        "parent",
        "models",
        "code-plan",
        "code-rows",
        "output",
    ):
        p.add_argument("--" + k, type=Path, required=True)
    run(**vars(p.parse_args()))
