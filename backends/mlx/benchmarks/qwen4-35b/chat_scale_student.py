"""Measure the effects of distinct chat prompts and vocabulary coverage at a fixed training budget."""

import argparse
import json
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.nn.functional as F
from chat_scale_capture import PLAN, chunks
from compact_mtp import digest
from confidence_student import replay
from direct_features import EOS, read
from feature_student import features, pairs
from folded_comparators import CODE_ENCODER, SHORT_IDS, SHORT_ROWS
from native_pair import write
from qwen4_copy_policy import released_copy
from safetensors.torch import load_file, save_file
from stream_capture import splits

FULL_ROWS = "ce0c7de0fcc7dee818ffa444c23613f7e3c6785be6588eb9699b937e2da33929"
MARGINS = (0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0)
VALIDATION = ("chat-val", "mixed-val", "code-val")
SEEDS = (7351, 7352)
UPDATES = 192


def dataset(sources):
    xs, ys, schedules = [], [], []
    doc_freq = Counter()
    for folder, split, requests in sources:
        groups = read(folder, split, requests)
        before, after = pairs(groups)
        xs.append(features(before, "joint"))
        ys.append(torch.tensor(after["token"].astype("int64")))
        for req, group in zip(requests, groups, strict=True):
            history = req["token_ids"].copy()
            copies = []
            for token in group["token"][:-1]:
                history.append(int(token))
                copies.append(released_copy(history))
            schedules.append((req["max_new_tokens"], copies))
            doc_freq.update(set(map(int, group["token"][1:])) - set(EOS))
    return {
        "x": torch.cat(xs),
        "gold": torch.cat(ys),
        "schedules": schedules,
        "df": doc_freq,
    }


def wider_vocabulary(short, df, limit=4096):
    existing = set(short)
    if len(short) > limit or len(existing) != len(short):
        raise ValueError("invalid starting shortlist")
    added = [
        t
        for t, n in sorted(df.items(), key=lambda v: (-v[1], v[0]))
        if n >= 2 and t not in existing
    ]
    return sorted(short + added[: limit - len(short)])


def training_batches(primary_size, prior_size, seed, steps=UPDATES):
    rng = torch.Generator().manual_seed(seed)
    for _ in range(steps):
        yield (
            torch.randint(primary_size, (64,), generator=rng),
            torch.randint(prior_size, (64,), generator=rng),
        )


def ranking_penalty(scores, labels, gold_ids):
    """Penalize insufficient separation from the strongest non-gold competitor."""
    gold_column = labels.clamp_min(0).unsqueeze(1)
    positive = scores.gather(1, gold_column).squeeze(1)
    rival = scores.scatter(1, gold_column, -float("inf")).amax(dim=1)
    use = labels >= 0
    for stop in EOS:
        use = use & (gold_ids != stop)
    return 0.5 * torch.where(use, F.relu(32.0 + rival - positive), 0.0).mean()


def fit(parent, head, ids, prior, primary, seed, steps=UPDATES, *, ranking=False):
    lookup = torch.full((248077,), -1)
    lookup[ids] = torch.arange(len(ids))
    initial = parent.float()
    enc = initial.clone().requires_grad_()
    optimizer = torch.optim.AdamW([enc], lr=0.00007, weight_decay=0.03)
    rows = head["rows"].float().T
    sampled = torch.zeros(len(primary["gold"]), dtype=torch.bool)
    for ia, ib in training_batches(len(sampled), len(prior["gold"]), seed, steps):
        sampled[ia] = True
        x = torch.cat([primary["x"][ia], prior["x"][ib]])
        gold_ids = torch.cat([primary["gold"][ia], prior["gold"][ib]])
        labels = lookup[gold_ids]
        z = x @ enc
        scores = z @ rows + head["bias"]
        top = scores.topk(2).values
        loss = (
            torch.where(
                labels >= 0,
                F.cross_entropy(scores, labels.clamp_min(0), reduction="none"),
                F.relu(top[:, 0] - top[:, 1] - 1.0),
            ).mean()
            + 0.005 * (z - x @ initial).square().mean()
        )
        if ranking:
            loss = loss + ranking_penalty(scores, labels, gold_ids)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([enc], 1.0)
        optimizer.step()
    offset = 0
    visited = 0
    for _, copies in primary["schedules"]:
        visited += int(sampled[offset : offset + len(copies)].any())
        offset += len(copies)
    if offset != len(sampled):
        raise ValueError("training schedules disagree with label count")
    return enc.detach().bfloat16().contiguous(), {
        "primary_draws": steps * 64,
        "distinct_primary_transitions": int(sampled.sum()),
        "distinct_primary_requests": visited,
    }


@torch.inference_mode()
def traces(panel, encoder, head, ids):
    coords = panel["x"] @ encoder.float()
    options, margins = [], []
    for batch in coords.split(64):
        scores = (batch.bfloat16() @ head["rows"].T).float() + head["bias"]
        if not torch.isfinite(scores).all():
            raise ValueError("nonfinite readout scores")
        top = scores.topk(2).values
        margins.extend((top[:, 0] - top[:, 1]).tolist())
        options.extend(ids[scores.argmax(1)].tolist())
    candidates = iter(zip(panel["gold"].tolist(), options, margins, strict=True))
    result = []
    for cap, copies in panel["schedules"]:
        seq = []
        for copy in copies:
            gold, proposed, gap = next(candidates)
            seq.append((gold, copy, proposed, gap))
        result.append((cap, seq))
    if next(candidates, None) is not None:
        raise ValueError("request schedules did not consume every transition")
    return result


def diagnose(groups, ids, parent_ids=None):
    vocabulary = set(ids.tolist())
    eligible = inside = correct = low_correct = outside_abstentions = 0
    released = vocabulary if parent_ids is None else set(parent_ids)
    by_vocabulary = {
        k: {"eligible": 0, "top1": 0, "top1_at_1_5": 0}
        for k in ("released", "added", "absent")
    }
    oracle = []
    for cap, seq in groups:
        upper = []
        for i, (gold, copy, pred, gap) in enumerate(seq):
            covered = gold in vocabulary
            if copy is None and i + 2 < cap and gold not in EOS:
                region = by_vocabulary[
                    "released" if gold in released else "added" if covered else "absent"
                ]
                region["eligible"] += 1
                region["top1"] += pred == gold
                region["top1_at_1_5"] += pred == gold and gap >= 1.5
                eligible += 1
                inside += covered
                correct += pred == gold
                low_correct += pred == gold and gap < 1.5
                outside_abstentions += not covered and gap < 1.5
            upper.append((gold, copy, gold if covered else -1, 2.0 if covered else 0.0))
        oracle.append((cap, upper))
    return {
        "eligible_nonterminal_no_copy": eligible,
        "covered": inside,
        "correct_top1": correct,
        "correct_below_margin_1_5": low_correct,
        "outside_below_margin_1_5": outside_abstentions,
        "oracle": replay(oracle, 1.5),
        "by_vocabulary": by_vocabulary,
    }


def calibrate(metrics, baseline):
    def cost(m):
        def time(row):
            return row["target_ms"] + 0.4 * row["drafted"]

        return sum(time(metrics[n][m]) / time(baseline[n]["1.5"]) for n in VALIDATION)

    margin = min(metrics["chat-val"], key=lambda m: (cost(m), float(m)))
    return {
        "margin": float(margin),
        "validation_ratio": cost(margin) / len(VALIDATION),
        "panels": {n: v[margin] for n, v in metrics.items()},
    }


def save_model(
    folder, bundle, model, encoder, head, ids, recipe, seed, updates=UPDATES
):
    folder.mkdir(parents=True)
    save_file({**model, "encoder": encoder}, str(folder / "token_fit.safetensors"))
    save_file(head, str(folder / "readout.safetensors"))
    write(folder / "ids.json", ids.tolist())
    meta = json.loads((bundle / "student.json").read_bytes())
    meta["weights"]["token_fit"] = digest(folder / "token_fit.safetensors")
    meta["chat_scale"] = {
        "parent": CODE_ENCODER,
        "variant": recipe,
        "updates": updates,
        "seed": seed,
        "plan": PLAN,
    }
    write(folder / "student.json", meta)
    meta = json.loads((bundle / "readout.json").read_bytes())
    meta.update(
        rows=len(ids),
        weights=digest(folder / "readout.safetensors"),
        ids=digest(folder / "ids.json"),
    )
    write(folder / "readout.json", meta)


def run(original, extra, study, bundle, full, plan, rows, output):
    if output.exists():
        raise FileExistsError(output)
    for path, expected in [
        (bundle / "token_fit.safetensors", CODE_ENCODER),
        (bundle / "ids.json", SHORT_IDS),
        (bundle / "readout.safetensors", SHORT_ROWS),
        (full / "readout.safetensors", FULL_ROWS),
    ]:
        if digest(path) != expected:
            raise ValueError(f"unexpected weights or token IDs at {path}")
    requests = chunks(plan)
    old = splits(original, extra, study)
    previous = set()
    for batch in [*(source[2] for source in old.values()), *requests.values()]:
        for req in batch:
            key = tuple(req["token_ids"])
            if key in previous:
                raise ValueError("duplicate request across training and evaluation")
            previous.add(key)
    torch.set_num_threads(4)
    model = load_file(bundle / "token_fit.safetensors")
    short = json.loads((bundle / "ids.json").read_bytes())
    matrix = load_file(full / "readout.safetensors")
    short_head = load_file(bundle / "readout.safetensors")
    if any(not torch.equal(v, matrix[k][short]) for k, v in short_head.items()):
        raise ValueError("expanded readout changes the parent rows")

    def chat_source(name):
        return rows / name, "features", requests[name]

    sources = {**old, **{name: chat_source(name) for name in requests}}
    receipts = {
        name: json.loads((folder / f"{split}.json").read_bytes())
        for name, (folder, split, _) in sources.items()
    }
    if len({receipts[name]["engine"] for name in requests}) != 1:
        raise ValueError("chat capture used multiple engines")
    prior = dataset([old[n] for n in ("mixed-train", "extra-train", "code-train")])
    chat = dataset([chat_source(f"train-{i:02d}") for i in range(16)])
    chat128 = dataset([chat_source("train-00"), chat_source("train-01")])
    panels = {
        "chat-val": dataset([chat_source("val")]),
        "chat-test": dataset([chat_source("test")]),
    }
    panels.update(
        {
            n: dataset([old[k]])
            for n, k in {
                "mixed-val": "mixed-validation",
                "code-val": "code-validation",
                "mixed-test": "confirmation",
                "code-test": "code-test",
            }.items()
        }
    )
    wide = wider_vocabulary(short, chat["df"])
    counts = [
        len(chat128["gold"]),
        len(chat["gold"]),
    ]
    wide_head = {k: v[wide].contiguous() for k, v in matrix.items()}
    metrics, coverage, per_request, sampling = {}, {}, {}, {}

    def evaluate(name, encoder, head, ids):
        metrics[name], coverage[name] = {}, {}
        for n, panel in panels.items():
            groups = traces(panel, encoder, head, ids)
            coverage[name][n] = diagnose(groups, ids, short)
            metrics[name][n] = {str(m): replay(groups, m) for m in MARGINS}
            if n == "chat-test":
                per_request[name] = {
                    str(m): [replay([group], m) for group in groups] for m in MARGINS
                }

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        dest = Path(tmp) / "study"
        dest.mkdir()
        evaluate("parent", model["encoder"], short_head, torch.tensor(short))
        for recipe, primary, head, vocab in [
            ("old-only", prior, short_head, short),
            ("chat128", chat128, short_head, short),
            ("chat1024", chat, short_head, short),
            ("chat1024-wide", chat, wide_head, wide),
        ]:
            ids = torch.tensor(vocab)
            for seed in SEEDS:
                name = f"{recipe}-{seed}"
                encoder, sampling[name] = fit(
                    model["encoder"], head, ids, prior, primary, seed
                )
                save_model(
                    dest / "models" / name,
                    bundle,
                    model,
                    encoder,
                    head,
                    ids,
                    recipe,
                    seed,
                )
                evaluate(name, encoder, head, ids)
                # Cross the fitted encoder and shortlist to isolate each component at evaluation.
                if recipe == "chat1024":
                    evaluate(
                        f"{name}-wide-readout", encoder, wide_head, torch.tensor(wide)
                    )
                elif recipe == "chat1024-wide":
                    evaluate(
                        f"{name}-short-readout",
                        encoder,
                        short_head,
                        torch.tensor(short),
                    )
                print(name, flush=True)
        write(dest / "chat-replay.json", per_request)
        write(
            dest / "fit.json",
            {
                "rows": len(wide),
                "cases": [128, 1024],
                "plan": PLAN,
                "captures": {
                    name: {k: receipt[k] for k in ("engine", "sha256", "target_index")}
                    for name, receipt in receipts.items()
                },
                "training_transitions": counts,
                "sampling": sampling,
                "calibrated": {
                    k: calibrate(v, metrics["parent"]) for k, v in metrics.items()
                },
                "coverage": coverage,
                "metrics": metrics,
            },
        )
        dest.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "original",
        "extra",
        "study",
        "bundle",
        "full",
        "plan",
        "rows",
        "output",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    run(**vars(parser.parse_args()))
