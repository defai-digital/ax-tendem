"""Fit one bounded scale per hidden channel using reached verifier decisions."""

import argparse
import json
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import panel


def load_positions(
    directory,
    device="cuda",
    *,
    include_path=False,
    round_starts=None,
    verified_ple=None,
):
    batches = defaultdict(list)
    for path in sorted((directory / "rounds").glob("*.safetensors")):
        with safe_open(path, framework="pt") as fn:
            names = fn.keys()
            batches[fn.metadata()["rid"]].append({k: fn.get_tensor(k) for k in names})
    positions = defaultdict(list)
    tally = defaultdict(Counter)
    requests = json.loads((directory / "ranked.json").read_bytes())
    declared = json.loads((directory / "provenance.json").read_bytes())["cases"]
    if {r["rid"] for r in requests} != set(declared) or len(requests) != len(declared):
        raise ValueError("captured responses differ from the declared request set")
    for row in requests:
        rid, output, rounds = row["rid"], row["output"], row["rounds"]
        events = batches.pop(rid, [])
        if len(events) not in (rounds, rounds + 1) or not rounds:
            raise ValueError("incomplete capture")
        split = rid.split("-")[1]
        ids = [int(events[0]["draft"][0])]
        hist = Counter()
        previous_ple = None
        for r in events[:rounds]:
            draft, gold, pool, hidden = [
                r[k] for k in ("draft", "target", "pool", "hidden")
            ]
            n = int(r["accepted"].item())
            if (
                draft.shape != (8,)
                or gold.shape != (8,)
                or pool.shape != (7, 16)
                or hidden.shape != (7, 2048)
                or hidden.dtype != torch.bfloat16
                or not hidden.isfinite().all()
                or min(int(pool.min()), int(gold.min())) < 0
                or max(int(pool.max()), int(gold.max())) >= 248320
                or len(ids) >= len(output)
            ):
                raise ValueError("unexpected block or hidden shape")
            if not (
                0 <= n <= 7
                and ids[-1] == int(draft[0])
                and torch.equal(draft[1 : 1 + n], gold[:n])
                and int(gold[n]) == int(r["bonus"].item())
            ):
                raise ValueError("trace does not reproduce acceptance and bonus")
            if n < 7 and int(draft[n + 1]) == int(gold[n]):
                raise ValueError("invalid first rejection")
            if (
                not (pool == draft[1:, None]).any(1).all()
                or (pool.sort(1).values.diff() == 0).any()
            ):
                raise ValueError(
                    "chosen token outside the candidate pool or duplicate nominee"
                )
            hist[n] += 1
            used = min(n + 1, 7, len(output) - len(ids))
            if round_starts is not None:
                round_starts[split].append((len(positions[split]), rid, len(ids) - 1))
            if verified_ple is not None:
                if previous_ple is not None:
                    verified_ple[(rid, len(ids) - 1)] = previous_ple
                previous_ple = r.get("verified_ple")
                if (
                    previous_ple is None
                    or previous_ple.shape != (3, 2048)
                    or previous_ple.dtype != torch.bfloat16
                    or not previous_ple.isfinite().all()
                ):
                    raise ValueError("missing or invalid verified PLE feature")
            for i in range(used):
                position = (hidden[i], pool[i], gold[i])
                if include_path:
                    position += (draft[i], draft[i + 1])
                positions[split].append(position)
                hit = i < n
                tally[split][
                    "selected"
                    if hit
                    else (
                        "rejected_inside"
                        if (pool[i] == gold[i]).any()
                        else "rejected_outside"
                    )
                ] += 1
            ids.extend(draft[1 : n + 1].tolist() + [int(gold[n])])
        if ids[: len(output)] != output or hist != Counter(
            {k: v for k, v in enumerate(row["histogram"]) if v}
        ):
            raise ValueError("trace cannot reconstruct output or histogram")
    if batches or positions.keys() != {"train", "validation"}:
        raise ValueError("unpaired requests or incomplete split")
    return {
        s: tuple(torch.stack(c).to(device) for c in zip(*rows, strict=True))
        for s, rows in positions.items()
    }, dict(tally)


def scores(hidden, pool, gold, weight, scale):
    # A distinct target outside the pool contributes to training. Its injected ID
    # is never part of an evaluation shortlist or eligible to count as a hit.
    rows = torch.cat((pool, gold[:, None]), 1)
    logits = torch.einsum("bd,bkd->bk", hidden.float() * scale, weight[rows].float())
    match = rows == gold[:, None]
    logits = logits.masked_fill(
        torch.cat(
            (
                torch.zeros_like(pool, dtype=torch.bool),
                match[:, :-1].any(dim=1, keepdim=True),
            ),
            1,
        ),
        -torch.inf,
    )
    return logits, match.to(torch.int64).argmax(1)


def report(data, weight, scale):
    hidden, pool, gold = data
    hits = 0
    nll = 0.0
    with torch.no_grad():
        for h, p, g in zip(
            hidden.split(64), pool.split(64), gold.split(64), strict=True
        ):
            logits, y = scores(h, p, g, weight, scale)
            nll += float(F.cross_entropy(logits, y, reduction="sum"))
            chosen = p.gather(1, logits[:, :-1].argmax(1, keepdim=True)).flatten()
            hits += int((chosen == g).sum())
    return {
        "positions": len(gold),
        "frozen_pool_unary_hits": hits,
        "sampled_cross_entropy": nll / len(gold),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("capture", "target", "draft", "output"):
        p.add_argument("--" + key, type=Path, required=True)
    args = p.parse_args()
    provenance = json.loads((args.capture / "provenance.json").read_bytes())
    if (
        panel.digest(args.target / "model.safetensors.index.json")
        != provenance["target_index"]
        or panel.digest(args.draft / "model.safetensors") != provenance["draft_sha256"]
    ):
        raise ValueError("target or draft differs from the capture")
    cfg = json.loads((args.draft / "config.json").read_text())
    if (
        cfg["use_gemma_norm"]
        or cfg["dflash_config"]["output_multiplier"] != 1
        or cfg["dflash_config"]["final_logit_softcapping"] is not None
    ):
        raise ValueError("this fold assumes an ordinary RMSNorm and unscaled logits")
    data, counts = load_positions(args.capture)
    index = json.loads((args.target / "model.safetensors.index.json").read_bytes())
    with safe_open(
        args.target / index["weight_map"]["lm_head.weight"], framework="pt"
    ) as f:
        weight = f.get_tensor("lm_head.weight").cuda()
    if weight.shape != (248320, 2048) or weight.dtype != torch.bfloat16:
        raise ValueError("unexpected deployment readout")
    h, pool, gold = data["train"]
    torch.manual_seed(42)
    scale = torch.ones(2048, device="cuda", requires_grad=True)
    optimizer = torch.optim.Adam([scale], lr=0.003)
    baseline = {k: report(rows, weight, scale) for k, rows in data.items()}
    for _ in range(3):
        for i in torch.randperm(len(h), device="cuda").split(64):
            logits, y = scores(h[i], pool[i], gold[i], weight, scale)
            loss = F.cross_entropy(logits, y) + 2 * (scale - 1).square().mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                scale.clamp_(0.95, 1.05)
    after = {k: report(rows, weight, scale) for k, rows in data.items()}
    folder = args.output
    folder.mkdir()
    tensors = load_file(args.draft / "model.safetensors")
    norm = tensors["norm.weight"]
    tensors["norm.weight"] = (norm.float() * scale.detach().cpu()).to(norm.dtype)
    shutil.copyfile(args.draft / "config.json", folder / "config.json")
    save_file(tensors, folder / "model.safetensors", metadata={"format": "pt"})
    results = {
        "target_index": provenance["target_index"],
        "calibration": provenance["calibration"],
        "counts": counts,
        "before": baseline,
        "after": after,
        "changed_norm_values": int((norm != tensors["norm.weight"]).sum()),
        "seed": 42,
        "epochs": 3,
    }
    (folder / "fit.json").write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
