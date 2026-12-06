"""Screen request-local token nominations after the released Qwen4 head abstains."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean

import torch
import torch.nn.functional as F
from chat_scale_capture import chunks
from chat_scale_student import FULL_ROWS
from compact_mtp import digest
from direct_features import EOS, read
from feature_student import features
from native_pair import write
from qwen4_copy_policy import copy_candidate
from safetensors.torch import load_file
from stream_capture import splits

WIDTH = 16
THRESHOLDS = (0.30, 0.45, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.90, 1.0)
MANIFEST = "3315b145530d4d108581dcf050880f5ca26caeb112b152fcb7886861a208adf9"
SINGLE, HIT, MISS = 17.677247371333703, 30.27007486631016, 25.787


def candidates(history, prompt_size, vocab):
    """Build candidate features without reading tokens after the verified anchor."""
    found = {}
    end = len(history)
    start = max(0, end - 128)
    for i in range(end - 1, start - 1, -1):
        tok = history[i]
        if tok in vocab or tok >= 248044:
            continue
        if tok not in found:
            if len(found) == WIDTH:
                continue
            found[tok] = [math.log1p(end - i), 0, 0, 0, 0]
        f = found[tok]
        f[1] += 1
        f[2] += int(i >= prompt_size)
        # A previous occurrence following the current suffix supports this ID.
        for width in (1, 2):
            if i >= width and history[i - width : i] == history[-width:]:
                f[2 + width] = 1
    return list(found), [
        [d / 5, math.log1p(n), math.log1p(g), one, two]
        for d, n, g, one, two in found.values()
    ]


def collect(sources, encoder, head, ids):
    vocab = set(ids.tolist())
    queries, options, attrs, labels, requests = [], [], [], [], []
    for folder, split, plan in sources:
        groups = read(folder, split, plan)
        for req, group in zip(plan, groups, strict=True):
            history = req["token_ids"].copy()
            prompt_size = len(history)
            gold = group["token"].tolist()
            z = features(group[:-1], "joint") @ encoder
            scores = (z.bfloat16() @ head["rows"].T).float() + head["bias"]
            if not scores.isfinite().all():
                raise ValueError("nonfinite released head score")
            v, ix = scores.topk(2, dim=-1)
            base = torch.where(v[:, 0] - v[:, 1] >= 64, ids[ix[:, 0]], -1).tolist()
            sequence = []
            for pos, first in enumerate(base):
                history.append(gold[pos])
                target = gold[pos + 1]
                room = pos + 2 < req["max_new_tokens"]
                token, bucket = copy_candidate(history) if room else (None, None)
                copy = room and bucket is not None and bool(224 & (1 << bucket))
                called = room and not copy
                fallback = token if copy else first if called else -1
                index = -1
                lookup = called and fallback < 0
                if lookup:
                    pool, fs = candidates(history, prompt_size, vocab)
                    if pool:
                        index = len(labels)
                        queries.append(F.normalize(z[pos], dim=0))
                        labels.append(pool.index(target) + 1 if target in pool else 0)
                        options.append(pool + [-1] * (WIDTH - len(pool)))
                        attrs.append(fs + [[0.0] * 5] * (WIDTH - len(fs)))
                sequence.append((target, fallback, called, lookup, index))
            requests.append(sequence)
    return {
        "query": torch.stack(queries),
        "options": torch.tensor(options),
        "attrs": torch.tensor(attrs),
        "labels": torch.tensor(labels),
        "requests": requests,
    }


class Pointer(torch.nn.Module):
    def __init__(self, conditioned):
        super().__init__()
        self.history = torch.nn.Sequential(
            torch.nn.Linear(5, 16), torch.nn.Tanh(), torch.nn.Linear(16, 1)
        )
        self.conditioned = conditioned
        if conditioned:
            self.q = torch.nn.Linear(128, 16, bias=False)
            self.k = torch.nn.Linear(128, 16, bias=False)
            self.scale = torch.nn.Parameter(torch.tensor(1.0))

    def forward(self, data, indices, keys):
        options = data["options"][indices]
        scores = self.history(data["attrs"][indices]).squeeze(-1)
        if self.conditioned:
            q = data["query"][indices]
            k = keys[options.clamp_min(0)]
            scores = scores + self.scale * (q[:, None] * k).sum(-1)
            scores = scores + (self.q(q)[:, None] * self.k(k)).sum(-1)
        scores = scores.masked_fill(options < 0, -torch.inf)
        return F.pad(scores, (1, 0), value=0.0)


def fit(train, keys, conditioned, seed):
    torch.manual_seed(seed)
    model = Pointer(conditioned)
    rng = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.005)
    for _ in range(512):
        batch = torch.randint(len(train["labels"]), (128,), generator=rng)
        loss = F.cross_entropy(model(train, batch, keys), train["labels"][batch])
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return model


@torch.inference_mode()
def nominate(model, data, keys):
    proposals = []
    for ix in torch.arange(len(data["labels"])).split(256):
        prob = model(data, ix, keys).softmax(1)
        confidence, column = prob[:, 1:].max(1)
        tokens = data["options"][ix, column]
        proposals.extend(zip(tokens.tolist(), confidence.tolist(), strict=True))
    return proposals


def replay(data, proposals, threshold):
    rounds = proposed = accepted = calls = lookups = additions = hits = 0
    enabled = threshold < 1
    for sequence in data["requests"]:
        pos = 0
        while pos < len(sequence):
            gold, token, called, lookup, row = sequence[pos]
            rounds += 1
            calls += called
            lookups += lookup and enabled
            added = False
            if row >= 0 and enabled:
                candidate, confidence = proposals[row]
                if confidence >= threshold:
                    token = candidate
                    added = True
            hit = token == gold and gold not in EOS
            proposed += token >= 0
            accepted += hit
            additions += added
            hits += added and hit
            pos += 1 + int(hit)
    ms = SINGLE * (rounds - proposed) + HIT * accepted + MISS * (proposed - accepted)
    return {
        "rounds": rounds,
        "proposed": proposed,
        "accepted": accepted,
        "head_calls": calls,
        "lookups": lookups,
        "added_proposals": additions,
        "added_hits": hits,
        "free_ms": ms + 0.36 * calls,
        "charged_ms": ms + 0.36 * calls + 0.10 * lookups,
    }


def panel_results(model, panels, keys, thresholds):
    results = {}
    for name, data in panels.items():
        predictions = nominate(model, data, keys)
        baseline = replay(data, [], 1)
        results[name] = {}
        for t in thresholds:
            item = replay(data, predictions, t)
            item["ratio"] = item["charged_ms"] / baseline["charged_ms"]
            results[name][t] = item
    return results


def run(plan, rows, original, extra, study, bundle, full, output):
    deps = json.loads((bundle / (MANIFEST + ".json")).read_bytes())
    for expected, path in [
        (MANIFEST, bundle / (MANIFEST + ".json")),
        (deps["encoder_sha256"], bundle / "token_fit.safetensors"),
        (deps["ids_sha256"], bundle / "ids.json"),
        (deps["readout_sha256"], bundle / "readout.safetensors"),
        (FULL_ROWS, full),
    ]:
        if digest(path) != expected:
            raise ValueError(f"unexpected experiment input {path.name}")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    keys = F.normalize(load_file(full)["rows"].float(), dim=1)
    encoder = load_file(bundle / "token_fit.safetensors")["encoder"].float()
    head = load_file(bundle / "readout.safetensors")
    ids = torch.tensor(json.loads((bundle / "ids.json").read_bytes()))
    old = splits(original, extra, study)
    chat = chunks(plan)
    chat_sources = {k: (rows / k, "features", v) for k, v in chat.items()}
    train_src = [v for k, v in chat_sources.items() if k.startswith("train-")]
    train_src.extend(old[k] for k in ("mixed-train", "extra-train", "code-train"))
    val_src = {
        "chat": chat_sources["val"],
        "mixed": old["mixed-validation"],
        "code": old["code-validation"],
    }
    test_src = {
        "chat": chat_sources["test"],
        "mixed": old["confirmation"],
        "code": old["code-test"],
    }
    seen = set()
    for group in (train_src, val_src.values(), test_src.values()):
        prefixes = {
            tuple(req["token_ids"]) for _, _, requests in group for req in requests
        }
        if seen & prefixes:
            raise ValueError(
                "request prefix repeated between training, validation and test"
            )
        seen.update(prefixes)

    def load(sources):
        return collect(sources, encoder, head, ids)

    train = load(train_src)
    val = {k: load([src]) for k, src in val_src.items()}
    test = {k: load([src]) for k, src in test_src.items()}
    result = {}
    for seed in (7351, 7352):
        arms = {}
        for name in ("history", "conditioned"):
            model = fit(train, keys, name == "conditioned", seed)
            grid = panel_results(model, val, keys, THRESHOLDS)
            t = min(
                THRESHOLDS,
                key=lambda x: (mean(v[x]["ratio"] for v in grid.values()), -x),
            )
            panels = panel_results(model, test, keys, (t, 1))
            selected = {k: v[t] for k, v in panels.items()}
            arms[name] = {
                "threshold": t,
                "validation": grid,
                "test": selected,
                "baseline": {k: v[1] for k, v in panels.items()},
                "mean_ratio": mean(v["ratio"] for v in selected.values()),
            }
        result[seed] = arms
    advance = all(
        arms["conditioned"]["mean_ratio"] <= 0.99
        and arms["conditioned"]["mean_ratio"] < arms["history"]["mean_ratio"]
        and max(v["ratio"] for v in arms["conditioned"]["test"].values()) <= 1.01
        for arms in result.values()
    )
    write(
        output,
        {
            "manifest": MANIFEST,
            "train_rows": len(train["labels"]),
            "requests": {
                "train": len(train["requests"]),
                "validation": {k: len(v["requests"]) for k, v in val.items()},
                "test": {k: len(v["requests"]) for k, v in test.items()},
            },
            "validation_lookup_hit_opportunities": {
                k: [len(v["labels"]), int((v["labels"] > 0).sum())]
                for k, v in val.items()
            },
            "train_candidate_hits": int((train["labels"] != 0).sum()),
            "results": result,
            "advance": advance,
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in (
        "plan",
        "rows",
        "original",
        "extra",
        "study",
        "bundle",
        "full",
        "output",
    ):
        p.add_argument("--" + key, type=Path, required=True)
    run(**vars(p.parse_args()))
