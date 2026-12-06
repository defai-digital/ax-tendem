"""Fit a Qwen4 discriminant readout against either hard or uniform negative tokens."""

import argparse
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.nn.functional as F
from chat_scale_capture import chunks
from chat_scale_student import dataset, traces, training_batches
from compact_mtp import digest
from confidence_student import replay
from direct_features import EOS
from discriminant_copy import copy_tags, with_mask
from discriminant_rank import FISHER, WIDE_IDS
from discriminant_student import MARGINS
from native_pair import write
from safetensors.torch import load_file, save_file
from stream_capture import splits

TEMPERATURE = 16.0
SEEDS = (7351, 7352)


def negatives(scores, labels, mode, generator, count=16):
    gold = labels.clamp_min(0)[:, None]
    if mode == "hard":
        return scores.scatter(1, gold, -torch.inf).topk(count).indices
    random_scores = torch.rand(scores.shape, generator=generator)
    random_scores.scatter_(1, gold, -torch.inf)
    if mode == "uniform":
        return random_scores.topk(count).indices
    if mode != "tail" or count % 2:
        raise ValueError("expected an even-sized tail sample")
    hard = scores.scatter(1, gold, -torch.inf).topk(count // 2).indices
    random_scores.scatter_(1, hard, -torch.inf)
    sampled = random_scores.topk(count // 2).indices
    return torch.cat([hard, sampled], dim=1)


def losses(base, labels, x, delta, offset, mode, rng):
    pair = base.topk(2).indices
    gold = labels.clamp_min(0)
    if mode == "full":
        logits = base / TEMPERATURE + x @ delta.T + offset
        inside = F.cross_entropy(logits, gold, reduction="none")
        pair_logits = logits.gather(1, pair)
    else:
        bad = negatives(base, labels, mode, rng)
        candidates = torch.cat([gold[:, None], bad, pair], 1)
        update = (delta[candidates] * x[:, None, :]).sum(-1) + offset[candidates]
        logits = base.gather(1, candidates) / TEMPERATURE + update
        pair_logits = logits[:, -2:]
        selected = logits[:, :-2]
        if mode == "tail":
            half = bad.shape[1] // 2
            log_weight = math.log((base.shape[1] - half - 1) / half)
            selected = torch.cat(
                [selected[:, : 1 + half], selected[:, 1 + half :] + log_weight], dim=1
            )
        inside = -selected.log_softmax(1)[:, 0]
    outside = F.relu(pair_logits[:, 0] - pair_logits[:, 1])
    return torch.where(labels >= 0, inside, outside)


def fold(rows, bias, delta, offset, mean, scale):
    correction = delta * (TEMPERATURE / scale)
    fitted_rows = (rows.float() + correction).bfloat16()
    # Preserve the fitted logit at the training mean after rounding each serving row.
    deployed_delta = fitted_rows.float() - rows.float()
    fitted_bias = bias + TEMPERATURE * offset - deployed_delta @ mean
    if not fitted_rows.isfinite().all() or not fitted_bias.isfinite().all():
        raise ValueError("nonfinite fitted readout")
    return fitted_rows, fitted_bias


def fit(coords, gold, nchat, parent, mode, seed, mean, scale):
    rows, bias = parent["rows"], parent["bias"]
    delta = torch.zeros_like(rows, dtype=torch.float32, requires_grad=True)
    offset = torch.zeros_like(bias, requires_grad=True)
    optim = torch.optim.AdamW([delta, offset], lr=0.003, weight_decay=0.03)
    rng = torch.Generator().manual_seed(seed + 202)
    for chat, prior in training_batches(nchat, len(gold) - nchat, seed, steps=256):
        idx = torch.cat([chat, prior + nchat])
        z = coords[idx]
        labels = gold[idx]
        base = (z @ rows.T).float() + bias
        x = (z.float() - mean) / scale
        loss = losses(base, labels, x, delta, offset, mode, rng).mean()
        optim.zero_grad()
        loss.backward()
        optim.step()
    with torch.no_grad():
        fitted_rows, fitted_bias = fold(rows, bias, delta, offset, mean, scale)
        return {"encoder": parent["encoder"], "rows": fitted_rows, "bias": fitted_bias}


def evaluate(panel, tags, weights, ids):
    groups = with_mask(traces(panel, weights["encoder"], weights, ids), tags, 224)
    counts = {str(m): replay(groups, m) for m in MARGINS}
    top1 = top16 = eligible = 0
    for xs, target in zip(panel["x"].split(64), panel["gold"].split(64), strict=True):
        z = (xs @ weights["encoder"].float()).bfloat16()
        scores = (z @ weights["rows"].T).float() + weights["bias"]
        valid = ~torch.isin(target, torch.tensor(EOS))
        # Stable row order resolves score ties, including a tie at rank 16.
        ranked = ids[scores.argsort(dim=1, descending=True, stable=True)[:, :16]]
        found = (ranked == target[:, None]) & valid[:, None]
        eligible += int(valid.sum())
        top1 += int(found[:, 0].sum())
        top16 += int(found.any(1).sum())
    return {"top1": top1, "top16": top16, "non_eos": eligible, "margins": counts}


def cost(row):
    singleton, accepted, rejected = 17.677247371333703, 30.27007486631016, 25.787
    return (
        singleton * (row["rounds"] - row["proposed"])
        + accepted * row["accepted"]
        + rejected * (row["proposed"] - row["accepted"])
        + 0.36 * row["drafted"]
    )


def select(panels, reference):
    options = {}
    for margin in MARGINS:
        ratios = {
            p: cost(v["margins"][str(margin)]) / reference[p] for p, v in panels.items()
        }
        options[margin] = {
            "margin": margin,
            "mean": sum(ratios.values()) / len(ratios),
            "panels": ratios,
        }
    return min(options.values(), key=lambda v: (v["mean"], v["margin"]))


def run(plan, rows, original, extra, study, fisher, wide, output):
    if digest(fisher) != FISHER or digest(wide) != WIDE_IDS:
        raise ValueError("unexpected Fisher weights or shortlist")
    if output.exists():
        raise FileExistsError(output)
    # Sampled negative sets repeat token rows. Fix the order of scatter-adds in their gradients.
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(4)
    parent = load_file(fisher)
    ids = torch.tensor(json.loads(wide.read_bytes()))
    req = chunks(plan)
    sources = splits(original, extra, study)
    chat = dataset(
        [(rows / k, "features", rs) for k, rs in req.items() if k.startswith("train-")]
    )
    prior = dataset([sources[k] for k in ("mixed-train", "extra-train", "code-train")])
    nchat = len(chat["gold"])
    encoder = parent["encoder"].float()
    coords = torch.cat([(data["x"] @ encoder).bfloat16() for data in (chat, prior)])
    lookup = torch.full((248077,), -1)
    lookup[ids] = torch.arange(len(ids))
    gold = lookup[torch.cat([chat["gold"], prior["gold"]])]
    del chat, prior
    mean, scale = coords.float().mean(0), coords.float().std(0).clamp_min(1e-3)
    validation = {
        "chat": (rows / "val", "features", req["val"]),
        "mixed": sources["mixed-validation"],
        "code": sources["code-validation"],
    }
    panels = {k: (dataset([v]), copy_tags(v)) for k, v in validation.items()}

    def measure(weights):
        return {
            k: evaluate(panel, tags, weights, ids)
            for k, (panel, tags) in panels.items()
        }

    baseline = measure(parent)
    reference = {k: cost(panel["margins"]["32"]) for k, panel in baseline.items()}
    base = select(baseline, reference)
    results = {}
    with TemporaryDirectory(dir=output.parent) as tmp:
        dest = Path(tmp) / "fitted"
        dest.mkdir()
        for seed in SEEDS:
            selected = {"parent": base}
            metrics = {}
            for mode in ("uniform", "hard", "tail", "full"):
                weights = fit(coords, gold, nchat, parent, mode, seed, mean, scale)
                save_file(weights, str(dest / f"{mode}-{seed}.safetensors"))
                metrics[mode] = measure(weights)
                selected[mode] = select(metrics[mode], reference)
            hard = selected["hard"]
            passed = all(
                hard["mean"] <= 0.99 * other["mean"]
                and all(
                    hard["panels"][k] <= 1.01 * v for k, v in other["panels"].items()
                )
                for other in (base, selected["uniform"])
            )
            mass_gate = {
                mode: (
                    selected[mode]["mean"] <= 0.99 * base["mean"]
                    and all(
                        selected[mode]["panels"][p] <= 1.01 * base["panels"][p]
                        for p in panels
                    )
                    and all(
                        metrics[mode]["chat"][k] >= baseline["chat"][k]
                        for k in ("top1", "top16")
                    )
                )
                for mode in ("tail", "full")
            }
            results[str(seed)] = {
                "mass_gate": mass_gate,
                "selected": selected,
                "metrics": metrics,
                "passed": passed,
            }
        eligible = [
            mode
            for mode in ("tail", "full")
            if all(run["mass_gate"][mode] for run in results.values())
        ]
        winner = min(
            eligible,
            key=lambda mode: max(
                run["selected"][mode]["mean"] for run in results.values()
            ),
            default=None,
        )
        write(
            dest / "validation.json",
            {
                "mass_selection": winner,
                "training_counts": [nchat, len(gold) - nchat],
                "parent": baseline,
                "results": results,
                "advance": all(v["passed"] for v in results.values()),
            },
        )
        dest.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in (
        "plan",
        "rows",
        "original",
        "extra",
        "study",
        "fisher",
        "wide",
        "output",
    ):
        parser.add_argument("--" + key, type=Path, required=True)
    run(**vars(parser.parse_args()))
