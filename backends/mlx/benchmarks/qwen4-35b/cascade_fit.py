"""Compare an exact same fitted suffix table with and without a confidence fallback."""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch
from code_student import requests
from compact_mtp import digest
from confidence_student import traces
from direct_features import EOS, prompts, read
from feature_basis import extra_plans
from folded_comparators import CODE_ENCODER, SHORT_IDS, SHORT_ROWS
from native_pair import write
from safetensors.torch import load_file
from suffix_student import WIDTH, bundle, captures, compile_table, fit, lookup


def inputs(req, folder, split, enc, wt, ids):
    groups = read(folder, split, req)
    traces_by_request = traces(req, groups, enc, wt, ids)
    examples = []
    for request, group, (cap, transitions) in zip(
        req, groups, traces_by_request, strict=True
    ):
        history = request["token_ids"].copy()
        v = []
        for anchor, (gold, copied, nominee, margin) in zip(
            group["token"][:-1], transitions, strict=True
        ):
            history.append(int(anchor))
            v.append(
                (
                    gold,
                    copied,
                    nominee if margin >= 1.5 else None,
                    tuple(history[-WIDTH:]),
                )
            )
        examples.append((cap, v))
    return examples


def replay(groups, table, neural=True):
    rounds = proposed = accepted = feature_calls = table_proposals = (
        table_acceptances
    ) = 0
    for cap, transitions in groups:
        i = 0
        while i < len(transitions):
            gold, copied, nominee, history = transitions[i]
            guess = None
            if i + 2 < cap:
                guess = copied
                if guess is None:
                    guess = lookup(history, table)
                    if guess is not None:
                        table_proposals += 1
                        table_acceptances += int(guess == gold and gold not in EOS)
                    elif neural:
                        feature_calls += 1
                        guess = nominee
            accept = guess is not None and gold == guess and gold not in EOS
            rounds += 1
            proposed += int(guess is not None)
            accepted += int(accept)
            i += 1 + int(accept)
    # includes 0.4 ms as a fixed, approximate shortlist readout call. Also report counters independently.
    return {
        "rounds": rounds,
        "proposed": proposed,
        "accepted": accepted,
        "feature_calls": feature_calls,
        "table_proposed": table_proposals,
        "table_accepted": table_acceptances,
        "cost": round(
            17.26 * (rounds - proposed)
            + 25.16 * (proposed - accepted)
            + 30.20 * accepted
            + 0.4 * feature_calls,
            4,
        ),
    }


def run(original, extra, study, weights, output):
    old, d, r, x = original, study, weights, output
    rs = requests(d / "plan.json")

    for name, sha in [
        ("token_fit.safetensors", CODE_ENCODER),
        ("readout.safetensors", SHORT_ROWS),
        ("ids.json", SHORT_IDS),
    ]:
        if digest(r / name) != sha:
            raise ValueError("wrong calibrated artifact " + name)
    if (
        digest(d / "rows/train.json")
        != "c3ca5ea48cb3d3a84b5440c51d4f351e73db27c5806c86f2c5cf7dcabccda284"
    ):
        raise ValueError("wrong MBPP training receipt")
    receipt = json.loads((d / "rows/train.json").read_bytes())
    if rs["train"] != receipt["requests"]:
        raise ValueError("unexpected training requests")
    code = list(zip(receipt["requests"], receipt["output_ids"], strict=True))
    orig = captures(old, "train") + captures(extra, "extra_train")
    if len({tuple(rq["token_ids"]) for rq, _ in code + orig}) != 192:
        raise ValueError("overlapping training requests")
    torch.set_num_threads(3)
    enc = load_file(r / "token_fit.safetensors")["encoder"]
    wt = mx.load(str(r / "readout.safetensors"))
    ids = np.array(json.loads((r / "ids.json").read_bytes()))
    output.mkdir(parents=True, exist_ok=False)
    data = {
        "mixed-validation": inputs(
            prompts("validation"), old, "validation", enc, wt, ids
        ),
        "code-validation": inputs(
            rs["validation"], d / "rows", "validation", enc, wt, ids
        ),
        "mixed-confirmation": inputs(
            extra_plans()["confirmation"], extra, "confirmation", enc, wt, ids
        ),
        "code-test": inputs(rs["test"], d / "rows", "test", enc, wt, ids),
    }
    votes = fit(orig + code)
    options = [(2, 70), (2, 90), (3, 70), (3, 90), (4, 80), (6, 90), (8, 95)]
    tables = {(s, p): compile_table(votes, s, p) for s, p in options}

    def metric(k):
        t = tables[k]
        return sum(
            replay(data[p], t)["cost"] / replay(data[p], {})["cost"]
            for p in ("mixed-validation", "code-validation")
        ), len(t)

    key = min(options, key=metric)
    table = tables[key]
    write(x / "table.json", bundle(table, *key))
    res = {
        k: {
            "neural": replay(v, {}),
            "table": replay(v, table, False),
            "both": replay(v, table),
        }
        for k, v in data.items()
    }
    write(
        x / "fit.json",
        {
            "support": key[0],
            "purity": key[1],
            "entries": len(table),
            "training_requests": len(orig + code),
            "metrics": {str(k): metric(k) for k in options},
            "panels": res,
        },
    )
    print(key, len(table), res)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("original", "extra", "study", "weights", "output"):
        p.add_argument("--" + name, type=Path, required=True)
    run(**vars(p.parse_args()))
