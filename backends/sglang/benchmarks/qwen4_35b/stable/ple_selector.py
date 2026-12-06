"""Fit a first-slot residual on frozen deployed Qwen4 candidates and verifier labels."""

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors import safe_open

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import panel
from stable.fit_verify_norm import load_positions


def suffix_window(prompt, output, anchor_offset, eos):
    # The target returned output[anchor_offset] as the bonus. Its layer-two
    # feature is not yet available to the next draft.
    if not prompt or not 0 <= anchor_offset < len(output):
        raise ValueError("invalid anchor position")
    tokens = (prompt + output[:anchor_offset])[-3:]
    window = [eos] * (3 - len(tokens)) + tokens
    if window[-2] == eos:
        window[0] = eos
    return window


def lookup_features(target, index, windows):
    prefix = "model.language_model.layers.1.ple.ple_embedding."

    def tensor(name):
        key = prefix + name
        with safe_open(target / index[key], framework="pt") as f:
            return f.get_tensor(key)

    m, sizes, offsets = [
        tensor(k).flatten()
        for k in ("layer_multipliers", "ngram_heads_vocab_sizes", "ngram_heads_offsets")
    ]
    if len(m) != 3 or sizes.shape != (16,) or sizes.shape != offsets.shape:
        raise ValueError("unexpected PLE hash metadata")
    x = torch.tensor(windows)
    mix = x[:, 2] * m[0] ^ x[:, 1] * m[1]
    tri = mix ^ x[:, 0] * m[2]
    ids = (
        torch.cat((mix[:, None] % sizes[:8], tri[:, None] % sizes[8:]), dim=1) + offsets
    )

    def table(i):
        return tensor(f"ngram_embedding.shard_{i}.weight")

    stride, channels = table(0).shape
    if channels != 128:
        raise ValueError("unexpected PLE row width")
    rows = ids.flatten()
    vectors = torch.empty(len(rows), channels, dtype=torch.bfloat16)
    for shard in (rows // stride).unique().tolist():
        where = (rows // stride == shard).nonzero().flatten()
        w = table(shard)
        if w.dtype != vectors.dtype:
            raise ValueError("expected BF16 PLE weights")
        vectors[where] = w[rows[where] % stride]
    return vectors.view(len(windows), -1).float()


def permutation(requests, generator):
    # Rotate the grouped rows, preserving every observed feature while
    # ensuring no shuffled feature originates from the same request.
    order = sorted(range(len(requests)), key=requests.__getitem__)
    largest = max(Counter(requests).values())
    shift = int(
        torch.randint(largest, len(order) - largest + 1, (), generator=generator)
    )
    result = torch.empty(len(order), dtype=torch.long)
    result[order] = torch.tensor(order).roll(shift)
    if any(r == requests[j] for r, j in zip(requests, result.tolist(), strict=True)):
        raise ValueError("control received a feature from its own request")
    return result


def evaluate(pred, gold, deployed, requests):
    hit = pred == gold
    before = deployed == gold
    delta = hit.int() - before.int()
    return {
        "slots": len(hit),
        "correct": int(hit.sum()),
        "recovered": int((delta > 0).sum()),
        "lost": int((delta < 0).sum()),
        "changed": int((pred != deployed).sum()),
        "net_by_request": {
            r: int(delta[[i for i, v in enumerate(requests) if v == r]].sum())
            for r in sorted(set(requests))
        },
    }


def probe(train, validation, mode, seed):
    gen = torch.Generator().manual_seed(seed)
    projection = torch.randn(2048, 32, generator=gen) / 2048**0.5
    features = []
    for d in (train, validation):
        feature = {"shuffled": "ple", "shuffled_delta": "delta"}.get(mode, mode)
        source = d[feature]
        if mode in {"shuffled", "shuffled_delta"}:
            source = source[permutation(d["requests"], gen)]
        features.append(source @ projection)
    mean = features[0].mean(0)
    std = features[0].std(0).clamp_min(1e-5)
    x, xv = [(f - mean) / std for f in features]
    mapping = torch.zeros(32, 256, requires_grad=True)
    opt = torch.optim.Adam([mapping], lr=0.003)
    match = train["ids"] == train["gold"][:, None]
    live = match.any(1)
    labels = match[live].long().argmax(1)
    for _ in range(12):
        adj = torch.einsum("br,bkr->bk", x @ mapping, train["keys"])
        loss = (
            F.cross_entropy((train["base"] + adj)[live], labels)
            + mapping.square().mean()
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
    results = {}
    with torch.no_grad():
        for label, d, f in (("train", train, x), ("validation", validation, xv)):
            scores = d["base"] + torch.einsum("br,bkr->bk", f @ mapping, d["keys"])
            pred = d["ids"].gather(1, scores.argmax(1, keepdim=True)).flatten()
            results[label] = evaluate(pred, d["gold"], d["deployed"], d["requests"])
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "target", "draft", "calibration"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--verified-ple", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(4)
    prov = json.loads((args.capture / "provenance.json").read_bytes())
    idx = args.target / "model.safetensors.index.json"
    draft = args.draft / "model.safetensors"
    if (panel.digest(idx), panel.digest(draft), panel.digest(args.calibration)) != (
        prov["target_index"],
        prov["draft_sha256"],
        prov["calibration"],
    ):
        raise ValueError("wrong target, draft or calibration")
    config = json.loads((args.target / "config.json").read_bytes())["text_config"]
    index = json.loads(idx.read_bytes())["weight_map"]
    eos = config["eos_token_id"]
    cases = json.loads(args.calibration.read_bytes())
    responses = {
        r["rid"]: r["output"]
        for r in json.loads((args.capture / "ranked.json").read_bytes())
    }
    starts = defaultdict(list)
    verified = {} if args.verified_ple else None
    if args.verified_ple and prov.get("ple_features") != ["pre", "delta", "post"]:
        raise ValueError("capture lacks verified pre-PLE, additive and post-PLE rows")
    positions, _ = load_positions(
        args.capture,
        "cpu",
        include_path=True,
        round_starts=starts,
        verified_ple=verified,
    )
    with safe_open(args.target / index["lm_head.weight"], framework="pt") as f:
        head = f.get_tensor("lm_head.weight")
    with safe_open(draft, framework="pt") as f:
        proj, pred, succ = (
            f.get_tensor("candidate_selector." + s)
            for s in (
                "hidden_projection.weight",
                "predecessor_codebook",
                "successor_codebook",
            )
        )
    splits, frozen = {}, {}
    for split, records in starts.items():
        if args.verified_ple:
            # Prefill runs a different graph. Only subsequent rounds have a
            # measured layer-two contribution from the preceding verification.
            records = [(i, r, off) for i, r, off in records if off > 0]
        ix, requests, offsets = zip(*records, strict=True)
        h, pool, gold, anchors, chosen = (t[list(ix)] for t in positions[split])
        windows = []
        for rid, off, anchor in zip(requests, offsets, anchors.tolist(), strict=True):
            prompt = cases[split][int(rid.rsplit("-", 1)[1])]["token_ids"]
            if (
                hashlib.sha256(json.dumps(prompt).encode()).hexdigest()
                != prov["cases"][rid]
                or responses[rid][off] != anchor
            ):
                raise ValueError("prompt or pre-anchor history differs from serving")
            windows.append(suffix_window(prompt, responses[rid], off, eos))
        query = (h.float() @ proj.float().T).bfloat16() * pred[anchors]
        keys = succ[pool].float()
        edges = (query.float()[:, None] * keys).sum(2).bfloat16().float()
        # Shard the gather to keep the CPU working set bounded.
        unary = torch.cat(
            [
                (hh.float()[:, None] * head[pp].float()).sum(2).bfloat16().float()
                for hh, pp in zip(h.split(32), pool.split(32), strict=True)
            ]
        )
        base = unary + edges
        splits[split] = {
            "hidden": h.float(),
            "base": base,
            "keys": keys,
            "ids": pool,
            "gold": gold,
            "deployed": chosen,
            "requests": requests,
        }
        if args.verified_ple:
            vectors = torch.stack(
                [verified[(rid, off)] for _, rid, off in records]
            ).float()
            splits[split].update(
                zip(("pre", "delta", "post"), vectors.unbind(1), strict=True)
            )
        else:
            splits[split]["ple"] = lookup_features(args.target, index, windows)
        replay = pool.gather(1, base.argmax(1, keepdim=True)).flatten()
        frozen[split] = evaluate(replay, gold, chosen, requests)
    modes = (
        ("pre", "delta", "post", "shuffled_delta", "hidden")
        if args.verified_ple
        else ("ple", "shuffled", "hidden")
    )
    result = {
        str(seed): {
            mode: probe(splits["train"], splits["validation"], mode, seed)
            for mode in modes
        }
        for seed in (42, 43)
    }
    print(
        json.dumps(
            {
                "capture_sha256": panel.digest(args.capture / "ranked.json"),
                "frozen_replay": frozen,
                "probes": result,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
