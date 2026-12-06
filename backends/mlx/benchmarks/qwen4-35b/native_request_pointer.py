"""Train a token pointer over candidates supplied by a single native Qwen4 request."""

import argparse
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from chat_scale_student import dataset
from compact_mtp import digest
from compact_prepacked_study import archived
from direct_features import EOS, WIDTH
from feature_student import norm
from native_anchor_gate import check_ids, verified_receipt
from native_embedding_parity import EMBEDDING, decode, embedding_shard
from native_folded_cost import RANKED, control_positions
from native_host_screen import SCREEN
from native_pair import write
from native_parameter_slot import TRAIN
from native_residual_feature import base_schedules, screen
from native_tool_candidates import fragment_ids
from native_tool_panel import functions
from native_tool_scale_data import FRESH_PLAN, TRAIN_PLAN
from native_tool_scale_fit import expanded_receipt, with_anchors
from repository_edits import TOKENIZER
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from suffix_precedence import RECEIPTS, SUFFIX
from toolcall_panel import SOURCE
from torch import nn
from torch.nn import functional as F
from trained_feature_manifest import export

THRESHOLDS = (None, 0.95, 0.85, 0.70, 0.50, 0.30)
CALL_MS = 0.134


def validate_tokenizer(target):
    if (
        digest(target / "tokenizer.json") != TOKENIZER
        or digest(target / "tokenizer_config.json")
        != "316eca8075beddb07a7b31357de252d0a208b9e550d44ec723459e46c8dafda9"
    ):
        raise ValueError("unexpected pointer tokenizer or special-token configuration")


def candidate_pool(prompt, user, fragments, special):
    sources = (set(prompt), set(user), {i for row in fragments for i in row})
    ids = sorted(set.union(*sources) - set(special) - set(EOS))
    return ids, [[i in source for source in sources] for i in ids]


@dataclass
class Panel:
    state: torch.Tensor
    gold: torch.Tensor
    base: list
    ids: torch.Tensor
    roles: torch.Tensor
    request_index: torch.Tensor
    labels: torch.Tensor
    eligible: torch.Tensor


def panel(inputs, items, tk, table):
    pools, base, sources = [], [], []
    for rec, folder in inputs:
        sources.append((folder, "features", rec["requests"]))
        base.extend(
            with_anchors(base_schedules(rec, items, tk, table), rec["output_ids"])
        )
        for key, req in zip(rec["ids"], rec["requests"], strict=True):
            item = items[int(key)]
            user = tk.encode(
                item["conversations"][0]["value"], add_special_tokens=False
            )
            frags = fragment_ids(functions(item), tk)
            pools.append(
                candidate_pool(req["token_ids"], user, frags, tk.all_special_ids)
            )
    data = dataset(sources)
    width = max(len(ids) for ids, _ in pools)
    ids = torch.full((len(pools), width), -1)
    roles = torch.zeros(len(pools), width, 3)
    labels, requests, eligible, teacher = [], [], [], []
    for r, ((tokens, flags), (cap, path)) in enumerate(zip(pools, base, strict=True)):
        ids[r, : len(tokens)] = torch.tensor(tokens, dtype=torch.long)
        roles[r, : len(tokens)] = torch.tensor(flags, dtype=torch.float32).reshape(
            -1, 3
        )
        classes = {token: i + 1 for i, token in enumerate(tokens)}
        for j, (cheap, gold) in enumerate(path):
            requests.append(r)
            teacher.append(gold)
            labels.append(classes.get(gold, 0))
            eligible.append(cheap is None and j + 2 < cap)
    if teacher != [None if g in EOS else g for g in data["gold"].tolist()]:
        raise ValueError("pointer features do not follow the direct teacher")
    return Panel(
        data["x"],
        data["gold"],
        base,
        ids,
        roles,
        torch.tensor(requests),
        torch.tensor(labels),
        torch.tensor(eligible),
    )


def embedding_rows(shard, ids):
    with safe_open(shard, framework="numpy") as f:
        w, s = (f.get_slice(EMBEDDING + key) for key in ("weight", "scales"))
        return torch.tensor(
            np.stack([decode(w[i], s[i]) for i in ids]), dtype=torch.float32
        )


class Pointer(nn.Module):
    def __init__(self, *, residual=None):
        super().__init__()
        self.query = nn.Linear(256, 128)
        self.membership = nn.Linear(3, 1, bias=False)
        self.reject = nn.Linear(256, 1)
        if residual not in (None, "hidden", "interaction"):
            raise ValueError("unknown pointer residual")
        self.residual = residual
        if residual is not None:
            self.scale = nn.Parameter(torch.zeros(128))

    def forward(self, query, keys, flags, valid):
        projected = self.query(query)
        if self.residual is not None:
            hidden, anchor = query.split(128, dim=1)
            feature = hidden * anchor if self.residual == "interaction" else hidden
            projected = projected + self.scale * feature
        scores = torch.bmm(keys, projected.unsqueeze(2)).squeeze(2) / math.sqrt(128)
        scores = scores + self.membership(flags).squeeze(2)
        return torch.cat(
            (self.reject(query), scores.masked_fill(~valid, -torch.inf)), dim=1
        )


@dataclass
class Projected:
    query: torch.Tensor
    keys: torch.Tensor
    data: Panel

    def score(self, model, idx, hidden):
        owner = self.data.request_index[idx]
        q = self.query[idx]
        if not hidden:
            q = torch.cat((torch.zeros_like(q[:, :128]), q[:, 128:]), dim=1)
        return model(
            q, self.keys[owner], self.data.roles[owner], self.data.ids[owner] >= 0
        )


def project(data, encoder, shard):
    # Embeddings are target-owned and independent of the split's output labels.
    ids = data.ids[data.ids >= 0].unique(sorted=True)
    h, e = encoder.float().split(WIDTH, dim=0)
    scale = math.sqrt(128)
    if len(ids):
        raw = embedding_rows(shard, ids.tolist())
        projected = scale * F.normalize(norm(raw) @ e, dim=1)
        indices = torch.searchsorted(ids, data.ids.clamp_min(0)).clamp_max(len(ids) - 1)
        keys = projected[indices]
    else:
        keys = e.new_zeros((*data.ids.shape, e.shape[1]))
    hidden, anchor = data.state.split(WIDTH, dim=1)
    query = scale * torch.cat(
        (F.normalize(hidden @ h, dim=1), F.normalize(anchor @ e, dim=1)), dim=1
    )
    return Projected(query, keys, data)


def saving_mask(base, costs):
    """Compare a correct one-token proposal with the complete cheap continuation."""
    accepted, rejected, empty = costs
    mask = []
    for cap, path in base:
        tail = [0.0] * (len(path) + 2)
        keep = [False] * len(path)
        for i in reversed(range(len(path))):
            tok, gold = path[i]
            legal = i + 2 < cap
            if not legal or tok is None:
                tail[i] = empty + tail[i + 1]
                keep[i] = (
                    legal
                    and gold is not None
                    and CALL_MS + accepted + tail[i + 2] < tail[i]
                )
            elif tok == gold:
                tail[i] = accepted + tail[i + 2]
            else:
                tail[i] = rejected + tail[i + 1]
        mask.extend(keep)
    return torch.tensor(mask, dtype=torch.bool)


def fit(data, seed, hidden, labels, *, residual=None):
    torch.manual_seed(seed)
    model = Pointer(residual=residual)
    opt = torch.optim.AdamW(model.parameters(), lr=0.0025)
    rng = torch.Generator().manual_seed(seed)
    available = torch.where(data.data.eligible)[0]
    for _ in range(192):
        idx = available[torch.randint(len(available), (64,), generator=rng)]
        loss = F.cross_entropy(data.score(model, idx, hidden), labels[idx])
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    return model


@torch.inference_mode()
def predictions(model, data, hidden):
    p = data.data
    sequence = []
    classes_to_tokens = F.pad(p.ids, (1, 0), value=EOS[0])
    for idx in torch.arange(len(p.gold)).split(64):
        probs = data.score(model, idx, hidden).softmax(1)
        if not probs.isfinite().all():
            raise ValueError("nonfinite pointer probabilities")
        confidence, classes = probs.max(1)
        token = classes_to_tokens[p.request_index[idx], classes]
        sequence.extend(
            zip(p.gold[idx].tolist(), token.tolist(), confidence.tolist(), strict=True)
        )
    pos, result = 0, []
    for cap, path in p.base:
        result.append(
            (
                cap,
                [
                    (g, None, tok, prob)
                    for g, tok, prob in sequence[pos : pos + len(path)]
                ],
            )
        )
        pos += len(path)
    if pos != len(sequence):
        raise ValueError("requests did not consume all predictions")
    return result


def coverage(data, predicted, vocab):
    counts = Counter()
    for i, ((cap, path), (_, seq)) in enumerate(zip(data.base, predicted, strict=True)):
        pool = {
            tok: flags
            for tok, flags in zip(
                data.ids[i].tolist(), data.roles[i].tolist(), strict=True
            )
            if tok >= 0
        }
        for j in control_positions(cap, path):
            gold = path[j][1]
            counts["eligible"] += 1
            if gold is None:
                counts["terminal"] += 1
                continue
            counts["outside_fixed_head"] += gold not in vocab
            counts["in_pool"] += gold in pool
            counts["in_pool_outside_fixed_head"] += gold in pool and gold not in vocab
            if gold not in vocab and gold in pool:
                for src, present in zip(
                    ("prompt", "user", "schema_fragment"), pool[gold], strict=True
                ):
                    counts["outside_in_" + src] += int(present)
            counts["correct_top1"] += seq[j][2] == gold
            counts["correct_top1_outside_fixed_head"] += (
                seq[j][2] == gold and gold not in vocab
            )
    return dict(counts)


def experiment(
    target,
    source,
    model,
    capture,
    extra,
    plan,
    release,
    output,
    *,
    compare_residuals=False,
):
    from transformers import AutoTokenizer

    shard = embedding_shard(target)
    validate_tokenizer(target)
    if digest(source) != SOURCE:
        raise ValueError("unexpected source")
    tk = AutoTokenizer.from_pretrained(target, local_files_only=True)
    items = json.loads(source.read_bytes())
    table = {tuple(k): v for k, v in archived(model / "suffix.json", SUFFIX)["entries"]}
    costs = archived(release / "fit/screen.json", SCREEN)["costs_ms"]
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    inputs = {
        s: [(verified_receipt(model, capture, s, sha), capture / s)]
        for s, sha in (("train", TRAIN), *RECEIPTS.items())
    }
    for s, sha in (("train", TRAIN_PLAN), ("fresh", FRESH_PLAN)):
        new = expanded_receipt(extra / s, archived(plan / (s + ".json"), sha), sha)
        inputs.setdefault(s, []).append((new, extra / s))
    seen = set()
    for sources in inputs.values():
        for rec, _ in sources:
            check_ids(rec["ids"], seen)
    output.mkdir()
    panels = {s: panel(rows, items, tk, table) for s, rows in inputs.items()}
    report = {}
    for seed, sha in RANKED.items():
        bundle = release / "fit" / ("rank-" + seed)
        if export(bundle, 32, 224).stem != sha:
            raise ValueError("unexpected encoder")
        vocab = set(json.loads((bundle / "ids.json").read_bytes()))
        encoder = load_file(bundle / "token_fit.safetensors")["encoder"]
        projected = {s: project(p, encoder, shard) for s, p in panels.items()}
        arms = (
            ("hidden", "interaction")
            if compare_residuals
            else ("anchor", "state", "saving")
        )
        for arm in arms:
            hidden = arm != "anchor"
            train = projected["train"]
            labels = train.data.labels
            if arm == "saving":
                labels = torch.where(saving_mask(train.data.base, costs), labels, 0)
            name = f"{arm}-{seed}"
            pointer = fit(
                train,
                int(seed),
                hidden,
                labels,
                residual=arm if compare_residuals else None,
            )
            checkpoint = output / (name + ".safetensors")
            save_file(
                pointer.state_dict(),
                str(checkpoint),
                metadata={
                    "pointer": json.dumps(
                        {"encoder_manifest": sha, "arm": arm}, sort_keys=True
                    )
                },
            )
            pointer.load_state_dict(load_file(checkpoint))
            selected = {}
            results = {}
            for s in (*RECEIPTS, "fresh"):
                p = projected[s]
                pred = predictions(pointer, p, hidden)
                scores = {}
                for charge in (CALL_MS, 0.0):
                    options = (
                        THRESHOLDS
                        if s == "validation"
                        else dict.fromkeys((None, 0.5, selected[charge]))
                    )
                    scores[charge] = {
                        m: screen(p.data.base, pred, m, costs, call_ms=charge)
                        for m in options
                    }
                    if s == "validation":
                        selected[charge] = min(
                            options, key=lambda m: scores[charge][m]["modeled_ms"]
                        )
                results[s] = {
                    "coverage": coverage(p.data, pred, vocab),
                    "costs": {
                        str(c): {str(m): row for m, row in vals.items()}
                        for c, vals in scores.items()
                    },
                }
            report[name] = {
                "weights": digest(checkpoint),
                "training_eligible": int(train.data.eligible.sum()),
                "training_positive": int(((labels > 0) & train.data.eligible).sum()),
                "encoder_manifest": sha,
                "selected": selected,
                "panels": results,
            }
    write(output / "report.json", report)


def run(output, **kwargs):
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "fit"
        experiment(output=staged, **kwargs)
        staged.rename(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in (
        "target",
        "source",
        "model",
        "capture",
        "extra",
        "plan",
        "release",
        "output",
    ):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument(
        "--compare-residuals",
        action="store_true",
        help="Compare matched hidden-only and predecessor-conditioned residuals.",
    )
    run(**vars(p.parse_args()))
