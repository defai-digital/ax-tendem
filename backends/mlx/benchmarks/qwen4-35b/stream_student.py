"""Fit parameter-matched residuals to mixed and pre-mixer Qwen4 target features."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from compact_mtp import digest
from confidence_student import replay
from direct_features import EOS, read
from feature_student import features, norm, pairs
from folded_comparators import CODE_ENCODER, SHORT_IDS, SHORT_ROWS
from native_pair import write
from qwen4_copy_policy import released_copy
from safetensors.torch import load_file, save_file
from stream_capture import splits, stream_tensor
from torch.nn import functional as F

TRAIN = ("mixed-train", "extra-train", "code-train")
EVAL = ("mixed-validation", "code-validation", "confirmation", "code-test")
SEEDS = (7351, 7352)


def dataset(name, source, streams, receipt, encoder, token_rows):
    folder, split, requests = source
    groups = read(folder, split, requests)
    before, after = pairs(groups)
    previous = torch.from_numpy(before["hidden"].copy())
    if receipt["reference"] != digest(folder / f"{split}.bin"):
        raise ValueError("pre-mixer rows belong to a different direct trajectory")
    # Exclude the last row of each request. Its successor belongs to another sequence.
    mask = np.concatenate([np.arange(len(group)) + 1 < len(group) for group in groups])
    raw = stream_tensor(streams / f"{name}.bf16", receipt, len(mask))
    raw = torch.from_numpy(raw[mask])
    gold = torch.from_numpy(after["token"].astype(np.int64))
    schedules = []
    for req, group in zip(requests, groups, strict=True):
        history = req["token_ids"].copy()
        copies = []
        for token in group["token"][:-1]:
            history.append(int(token))
            copies.append(released_copy(history))
        schedules.append((req["max_new_tokens"], copies))
    return {
        "parent": features(before, "joint") @ encoder,
        "mixed": norm(previous),
        "streams": norm(raw),
        "mean-stream": norm(raw.mean(1)),
        "labels": token_rows[gold],
        "gold": gold,
        "schedules": schedules,
    }


def coordinates(data, arm, projection, indices):
    base = data["parent"][indices]
    if projection is None:
        return base
    source = data[arm][indices]
    if arm == "streams":
        residual = torch.einsum("nsh,shr->nsr", source, projection).flatten(1)
    else:
        residual = source @ projection.permute(1, 0, 2).reshape(2048, 128)
    return base + residual


def fit(data, arm, seed, readout):
    random = torch.Generator().manual_seed(seed)
    projection = torch.zeros(4, 2048, 32, requires_grad=True)
    optimizer = torch.optim.AdamW([projection], lr=0.0001, weight_decay=0.03)
    rows = readout["rows"].float().T
    for _ in range(96):
        batch = torch.randint(len(data["parent"]), (96,), generator=random)
        coords = coordinates(data, arm, projection, batch)
        scores = coords @ rows + readout["bias"]
        labels = data["labels"][batch]
        top = scores.topk(2).values
        miss_penalty = F.relu(top[:, 0] - top[:, 1] - 1.0)
        per_row = torch.where(
            labels >= 0,
            F.cross_entropy(scores, labels.clamp_min(0), reduction="none"),
            miss_penalty,
        )
        loss = per_row.mean() + 0.005 * (coords - data["parent"][batch]).square().mean()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([projection], 1.0)
        optimizer.step()
    return projection.detach().bfloat16().contiguous()


@torch.inference_mode()
def evaluate(data, arm, projection, readout, ids):
    coords = coordinates(data, arm, projection, slice(None)).bfloat16()
    scores = (coords @ readout["rows"].T).float() + readout["bias"]
    top = scores.topk(2).values
    margins = (top[:, 0] - top[:, 1]).tolist()
    proposals = ids[scores.argmax(1)].tolist()
    gold = data["gold"].tolist()
    groups = []
    i = 0
    for cap, copies in data["schedules"]:
        seq = []
        for copy in copies:
            seq.append((gold[i], copy, proposals[i], margins[i]))
            i += 1
        groups.append((cap, seq))
    if i != len(gold):
        raise ValueError("incomplete request schedules")
    result = replay(groups, 1.5)
    result["correct_at_all_anchors"] = sum(
        a == b and b not in EOS for a, b in zip(proposals, gold, strict=True)
    )
    return result


def run(original, extra, study, streams, bundle, output):
    if output.exists():
        raise FileExistsError(output)
    for file, expected in (
        ("token_fit.safetensors", CODE_ENCODER),
        ("readout.safetensors", SHORT_ROWS),
        ("ids.json", SHORT_IDS),
    ):
        if digest(bundle / file) != expected:
            raise ValueError(f"unexpected parent asset {file}")
    torch.set_num_threads(3)
    encoder = load_file(bundle / "token_fit.safetensors")["encoder"].float()
    readout = load_file(bundle / "readout.safetensors")
    ids = torch.tensor(json.loads((bundle / "ids.json").read_bytes()))
    token_rows = torch.full((248077,), -1)
    token_rows[ids] = torch.arange(len(ids))
    receipts = json.loads((streams / "receipt.json").read_bytes())
    panels = {
        name: dataset(name, source, streams, receipts[name], encoder, token_rows)
        for name, source in splits(original, extra, study).items()
    }
    training = {
        key: torch.cat([panels[name][key] for name in TRAIN])
        for key in ("parent", "mixed", "streams", "mean-stream", "labels")
    }

    def report(arm, projection):
        return {
            name: evaluate(panels[name], arm, projection, readout, ids) for name in EVAL
        }

    with TemporaryDirectory(dir=output.parent) as temp:
        dest = Path(temp) / "weights"
        dest.mkdir()
        results = {"parent": report(None, None)}
        for arm in ("mixed", "streams", "mean-stream"):
            for seed in SEEDS:
                projection = fit(training, arm, seed, readout)
                key = f"{arm}-{seed}"
                save_file({"projection": projection}, str(dest / f"{key}.safetensors"))
                results[key] = report(arm, projection.float())
        write(dest / "fit.json", results)
        dest.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("original", "extra", "study", "streams", "bundle", "output"):
        parser.add_argument("--" + argument, type=Path, required=True)
    run(**vars(parser.parse_args()))
