"""Train a gated residual on consecutive verified Qwen4 feature coordinates."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from compact_mtp import digest
from direct_features import prompts
from feature_basis import extra_plans, inputs
from feature_prefix_copy import PARENT, copy_candidate, replay
from feature_student import SEED, features, pairs, select, shortlist, tensor
from native_pair import write
from safetensors import safe_open
from safetensors.torch import load_file, save_file

WIDTH = 64
STEPS = 96
BATCH_REQUESTS = 8


class History(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.input = torch.nn.Linear(128, 2 * WIDTH)
        self.previous = torch.nn.Linear(WIDTH, 2 * WIDTH, bias=False)
        self.readout = torch.nn.Linear(WIDTH, 128, bias=False)
        torch.nn.init.zeros_(self.readout.weight)

    def forward(self, coordinates, carry):
        projected = self.input(coordinates)
        previous = coordinates.new_zeros((len(coordinates), WIDTH))
        states = []
        for step in projected.unbind(1):
            if carry:
                step = step + self.previous(previous)
            candidate, gate = step.chunk(2, dim=-1)
            candidate, gate = candidate.tanh(), gate.sigmoid()
            # Parent coordinates condition both arms. Only the carry arm reads past states.
            state = candidate + gate * ((previous if carry else 0) - candidate)
            states.append(state)
            previous = state
        return coordinates + self.readout(torch.stack(states, 1))


def coordinates(groups, parent):
    before, _ = pairs(groups)
    flat = features(before, "joint") @ parent["encoder"].float()
    return list(flat.split([len(g) - 1 for g in groups]))


def negatives(groups, coords, parent, head, shard, key):
    _, after = pairs(groups)
    decoder, bias = parent["decoder"].float(), parent["bias"].float()
    gold = torch.from_numpy(after["token"].astype("int64"))
    ids = torch.cat(
        (
            gold[:, None],
            shortlist(tensor(after, "hidden"), head),
            shortlist(torch.cat(coords) @ decoder + bias, head),
        ),
        dim=1,
    )
    repeats = torch.tril(ids[:, :, None] == ids[:, None, :], diagonal=-1).any(2)
    unique, slots = ids.unique(sorted=True, return_inverse=True)
    with safe_open(shard, framework="pt") as f:
        table = f.get_tensor(key)[unique].float()
    return (table @ decoder.T)[slots], (table @ bias)[slots], repeats


def train(coords, candidates, seed, carry):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = History()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0)
    lengths = [len(x) for x in coords]
    packed = torch.nn.utils.rnn.pad_sequence(coords, batch_first=True)
    # Padding uses a sentinel and is excluded from both losses. Requests retain token order.
    indices = torch.nn.utils.rnn.pad_sequence(
        torch.arange(sum(lengths)).split(lengths), batch_first=True, padding_value=-1
    )
    rows, bias, duplicates = candidates
    rng = torch.Generator().manual_seed(seed)
    steps = 0
    while steps < STEPS:
        for requests in torch.randperm(len(coords), generator=rng).split(
            BATCH_REQUESTS
        ):
            active = indices[requests] >= 0
            idx = indices[requests][active]
            base = packed[requests]
            output = model(base, carry)[active]
            logits = (output[:, None, :] * rows[idx]).sum(-1) + bias[idx]
            loss = torch.nn.functional.cross_entropy(
                logits.masked_fill(duplicates[idx], -torch.inf),
                torch.zeros(len(idx), dtype=torch.long),
            )
            loss = loss + 0.1 * (output - base[active]).square().mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            steps += 1
            if steps == STEPS:
                break
    return model


def export_model(model, path, parent, arm, seed, receipts):
    path.mkdir()
    weights = {
        k: v.detach().bfloat16().contiguous() for k, v in model.state_dict().items()
    }
    save_file(weights, path / "history.safetensors")
    write(
        path / "history.json",
        {
            "schema": "ax-tendem.qwen4-feature-history.v1",
            "parent": parent,
            "width": WIDTH,
            "carry": arm == "carry",
            "seed": seed,
            "updates": STEPS,
            "weights": digest(path / "history.safetensors"),
            "captures": {k: receipts[k]["sha256"] for k in ("train", "extra_train")},
        },
    )
    model.load_state_dict(load_file(path / "history.safetensors"))


@torch.no_grad()
def score(groups, plans, coords, parent, model, carry):
    decoder, bias, head = parent
    padded = torch.nn.utils.rnn.pad_sequence(coords, batch_first=True)
    result = model(padded, carry) if model is not None else padded
    compact = torch.cat([row[: len(z)] for row, z in zip(result, coords, strict=True)])
    flat = select(compact @ decoder + bias, head)
    pos = 0
    traces = []
    predictions = []
    for req, g in zip(plans, groups, strict=True):
        history = req["token_ids"].copy()
        start = pos
        trace = []
        for anchor, gold in zip(g["token"][:-1], g["token"][1:], strict=True):
            history.append(int(anchor))
            token, bucket = copy_candidate(history)
            trace.append((int(gold), int(flat[pos]), token, bucket))
            pos += 1
        traces.append((req["max_new_tokens"], trace))
        predictions.append(flat[start:pos].tolist())
    return {
        "totals": replay(traces, 234),
        "requests": [replay([t], 234) for t in traces],
        "predictions": predictions,
    }


def run(rows, extra, target, parent, output):
    if output.exists():
        raise FileExistsError(output)
    weight = parent / "token_fit.safetensors"
    if digest(weight) != PARENT:
        raise ValueError("unexpected parent")
    torch.set_num_threads(4)
    base = load_file(weight)
    data, receipts, shard, key, head = inputs(rows, extra, target)
    plans = extra_plans()
    plans.update(
        {
            k: prompts(k)
            for k in ("validation", "evolution-panel", "ranked-head-holdout")
        }
    )
    groups = data["train"] + data["extra_train"]
    train_coords = coordinates(groups, base)
    candidates = negatives(groups, train_coords, base, head, shard, key)
    report = {
        "requests": len(groups),
        "transitions": sum(map(len, train_coords)),
        "panels": {},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temp:
        work = Path(temp) / "fit"
        work.mkdir()
        models = {"parent": (None, False)}
        for seed in (SEED, SEED + 1):
            for arm in ("reset", "carry"):
                carry = arm == "carry"
                name = f"{arm}-{seed}"
                model = train(train_coords, candidates, seed, carry)
                export_model(model, work / name, PARENT, arm, seed, receipts)
                models[name] = model, carry
                if carry:
                    models[f"clear-{seed}"] = model, False
        for split in (
            "validation",
            "confirmation",
            "evolution-panel",
            "ranked-head-holdout",
        ):
            coords = coordinates(data[split], base)
            results = {
                name: score(
                    data[split],
                    plans[split],
                    coords,
                    (base["decoder"].float(), base["bias"].float(), head),
                    model,
                    carry,
                )
                for name, (model, carry) in models.items()
            }
            write(work / (split + ".json"), results)
            report["panels"][split] = {name: v["totals"] for name, v in results.items()}
        # Only the trained modes participate in selection. A tie retains the parent.
        valid = report["panels"]["validation"]
        report["winner"] = min(
            (k for k in valid if not k.startswith("clear-")),
            key=lambda k: valid[k]["rounds"],
        )
        write(work / "summary.json", report)
        work.rename(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("rows", "extra", "target", "parent", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    run(**vars(p.parse_args()))
