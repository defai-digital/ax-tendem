"""Distill the deployed selector projection using observed teacher odds on reached pairs."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import panel
from stable.fusion_replay import FusionAdapter, load_requests


def rival_target(logp, teacher_ids, rival):
    """Return P(gold | gold or rival), or its lower bound for an unlisted rival."""
    present = teacher_ids[:, None, :].eq(rival[:, :, None])
    known = present.any(-1)
    recorded = logp[:, None, :-1].masked_fill(~present, -torch.inf).amax(-1)
    upper = torch.minimum(logp[:, -2], logp[:, -1])[:, None]
    return (logp[:, :1] - torch.where(known, recorded, upper)).sigmoid(), known


def scores(projection, row):
    q = projection(row["hidden"]) * row["pred"]
    edges = (q.float()[:, None] * row["succ"].float()).sum(-1).bfloat16()
    return row["unary"].float() + edges.float()


def pair_loss(score, row, keep):
    gap = (score.gather(1, row["winner"][:, None]) - score.gather(1, row["rival"]))[
        keep
    ]
    target = row["target"][keep]
    # The true odds can exceed the lower bound. Stop penalizing an
    # unlisted rival once the student reaches that bound.
    active = row["known"][keep] | (gap.detach().sigmoid() < target)
    entropy = F.binary_cross_entropy(target, target, reduction="none")
    return (
        (F.binary_cross_entropy_with_logits(gap, target, reduction="none") - entropy)
        * active
    ).mean()


def expected_prefix_length(score, row):
    probability = (score.softmax(dim=-1) * row["pool"].eq(row["gold"][:, None])).sum(
        dim=-1
    )
    # A correct prefix always uses the recorded preceding token. Its
    # probability is a product up to the first missing or unobserved label.
    grid = probability.new_zeros(row["reached"].shape)
    grid[row["reached"]] = probability
    return grid.cumprod(dim=1).sum(dim=1).mean()


def evaluate(projection, samples):
    counts = Counter()
    losses = []
    expected = []
    for row in samples:
        score = scores(projection, row)
        expected.append(expected_prefix_length(score, row).item())
        if row["keep"].any():
            losses.append(pair_loss(score, row, row["keep"]).item())
        indices = score.argmax(1, keepdim=True)
        choice = row["pool"].gather(1, indices).flatten()
        correct = choice.eq(row["gold"])
        front = torch.zeros_like(row["reached"])
        front[row["reached"]] = correct
        counts.update(
            slots=len(choice),
            correct=int(correct.sum()),
            prefix_correct=int(front.int().cumprod(1).sum()),
            same_as_served=int(choice.eq(row["served"]).sum()),
            recovered=int((correct & row["served"].ne(row["gold"])).sum()),
            lost=int((~correct & row["served"].eq(row["gold"])).sum()),
        )
    return {
        **counts,
        "mean_request_expected_prefix": sum(expected) / len(expected),
        "mean_request_pair_kl": sum(losses) / len(losses) if losses else None,
    }


def prepare(sample, head, pred, succ, base, rivals):
    ids, _, anchors, pool, reached, hidden, proposed, teacher_ids, lp, gold, _ = sample
    prev = torch.cat((ids[anchors, None], proposed[:, :-1]), dim=1)[reached]
    h, p, g = hidden[reached], pool[reached], gold[reached]
    unary = torch.cat(
        [
            (hh.float()[:, None] * head[pp].float()).sum(-1).bfloat16()
            for hh, pp in zip(h.split(32), p.split(32), strict=True)
        ]
    )
    row = {
        "hidden": h,
        "pool": p,
        "gold": g,
        "unary": unary,
        "pred": pred[prev],
        "succ": succ[p],
        "reached": reached,
        "served": proposed[reached],
    }
    labels = p.eq(g[:, None])
    if rivals == "all":
        challenger = torch.arange(p.shape[1]).expand_as(p)
    else:
        challenger = (
            scores(base, row).masked_fill(labels, -torch.inf).argmax(1, keepdim=True)
        )
    keep = labels.any(1, keepdim=True) & ~labels.gather(1, challenger)
    target, known = rival_target(
        lp[reached], teacher_ids[reached], p.gather(1, challenger)
    )
    row.update(
        keep=keep,
        winner=labels.long().argmax(1),
        rival=challenger,
        target=target,
        known=known,
    )
    return row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("target", "draft", "capture", "calibration", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--rivals", choices=("strongest", "all"), default="strongest")
    p.add_argument("--objective", choices=("pair", "prefix"), default="pair")
    args = p.parse_args()
    torch.set_num_threads(4)
    source = json.loads((args.capture / "provenance.json").read_bytes())
    idx = args.target / "model.safetensors.index.json"
    draft_file = args.draft / "model.safetensors"
    if (
        source.get("teacher_top_k") != 32
        or panel.digest(idx) != source["target_index"]
        or panel.digest(draft_file) != source["draft_sha256"]
    ):
        raise ValueError("target, draft or teacher differs from capture")
    cfg = json.loads((args.draft / "config.json").read_bytes())["dflash_config"]
    if cfg["output_multiplier"] != 1 or cfg["final_logit_softcapping"] is not None:
        raise ValueError("expected unscaled draft logits")
    head_file = (
        args.target / json.loads(idx.read_bytes())["weight_map"]["lm_head.weight"]
    )
    with safe_open(head_file, framework="pt") as f:
        head = f.get_tensor("lm_head.weight")
    with safe_open(draft_file, framework="pt") as f:
        pref = "candidate_selector."
        orig = f.get_tensor(pref + "hidden_projection.weight")
        pred = f.get_tensor(pref + "predecessor_codebook")
        succ = f.get_tensor(pref + "successor_codebook")
    linear = torch.nn.Linear(
        2048, 256, bias=False, dtype=torch.bfloat16
    ).requires_grad_(False)
    linear.weight.copy_(orig)
    with torch.no_grad():
        data = {
            split: [prepare(s, head, pred, succ, linear, args.rivals) for s in batch]
            for split, batch in load_requests(args.capture, args.calibration).items()
        }
        frozen = evaluate(linear, data["validation"])
    args.output.mkdir()
    report = {
        "frozen": frozen,
        "train_frozen": evaluate(linear, data["train"]),
        "rivals": args.rivals,
        "objective": args.objective,
        "seeds": {},
        "target": source["target"],
        "draft_sha256": source["draft_sha256"],
        "calibration_sha256": source["calibration"],
        "capture_sha256": panel.digest(args.capture / "ranked.json"),
    }
    for seed in (42, 43):
        torch.manual_seed(seed)
        linear.weight.copy_(orig)
        adapter = FusionAdapter(linear, rank=8)
        opt = torch.optim.AdamW((adapter.up, adapter.down), lr=0.001)
        for i in torch.randperm(len(data["train"])).tolist():
            row = data["train"][i]
            keep = row["keep"]
            if not keep.any():
                continue
            score = scores(adapter, row)
            loss = (
                -expected_prefix_length(score, row)
                if args.objective == "prefix"
                else pair_loss(score, row, keep)
            )
            if not loss.isfinite():
                raise ValueError("nonfinite selector objective")
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_((adapter.up, adapter.down), 1.0)
            opt.step()
        folded = adapter.fold()
        with torch.no_grad():
            report["seeds"][str(seed)] = evaluate(folded, data["validation"])
            report["seeds"][str(seed)]["train"] = evaluate(folded, data["train"])
        weight = args.output / f"selector-{seed}.safetensors"
        save_file(
            {pref + "hidden_projection.weight": folded.weight.detach().contiguous()},
            str(weight),
        )
        report["seeds"][str(seed)]["weight_sha256"] = panel.digest(weight)
    (args.output / "result.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
