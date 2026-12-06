"""Check the published CUDA target head and embeddings against captured MLX anchor rows."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from feature_readout import FeatureReadout, pinned
from feature_replay import CHAT_CAPTURE, ROW, reference_rows
from safetensors import safe_open

INDEX = "63968d98280650ad301730b766d7b188eb6ae55100a58df08ddffc1187c9996e"
SHARD = "8b1e94aea5e9092801b0fa849c2d49bf81392c9afc783a76ba04667f459cd2ca"
MODELS = {
    "fisher": (
        "fisher-bundle",
        "e49094504c7c55e9d9471b354941748e73e4af5a40cd9fd18f47e606314f8336",
        "0fdaeb0eada168b0c7f52dd82560536ef1577c47c419b3dd181e3a677647a3aa",
    ),
    "frozen": (
        "confirmation/frozen-0.5",
        "ab3722ea042f034dc7ddd1ceddb5c1d3cc64be256b122d196c9a0a24cd686170",
        "4a626f664c8c049a34b6578e8f40a1ef8c7b694f4fe3ff0e2cc6d6d85030208d",
    ),
}


def target_weights(target, device="cuda"):
    mapping = json.loads(pinned(target / "model.safetensors.index.json", INDEX))[
        "weight_map"
    ]
    head, embedding = "lm_head.weight", "model.language_model.embed_tokens.weight"
    path = target / mapping[head]
    if path != target / mapping[embedding]:
        raise ValueError("unexpected embedding shard")
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHARD:
            raise ValueError("unexpected CUDA weight shard")
    with safe_open(path, framework="pt", device="cpu") as weights:
        w, e = (weights.get_tensor(k).to(device) for k in (head, embedding))
    if (
        w.shape != (248320, 2048)
        or e.shape != w.shape
        or w.dtype != torch.bfloat16
        or e.dtype != w.dtype
    ):
        raise ValueError("expected BF16 Qwen4 output and embedding tables")
    return w, e


def projection(w, hidden, gold, batch):
    bad, minimum = [], float("inf")
    for i in range(0, len(gold), batch):
        logits = torch.nn.functional.linear(hidden[i : i + batch].bfloat16(), w).float()
        if not logits.isfinite().all():
            raise ValueError("nonfinite CUDA target projection")
        pred = logits.argmax(-1)
        top = logits.topk(2).values
        gaps = top[:, 0] - top[:, 1]
        minimum = min(minimum, float(gaps.min()))
        for j in torch.nonzero(pred != gold[i : i + batch]).flatten().tolist():
            bad.append([i + j, int(gold[i + j]), int(pred[j]), float(gaps[j])])
    return {"mismatches": bad, "minimum_gap": minimum}


@torch.inference_mode()
def run(target, models, references, output):
    w, e = target_weights(target)
    rows = np.frombuffer(
        pinned(models / "capture/features.bin", CHAT_CAPTURE), dtype=ROW
    )
    gold = torch.from_numpy(rows["token"].astype("int64")).cuda()
    hidden = torch.from_numpy(rows["hidden"].copy()).cuda()
    recorded = torch.from_numpy(rows["embedding"].copy()).cuda()
    active = e[gold].float()
    diff = (active - recorded).abs().amax(dim=-1)
    proposals = {}
    valid = np.flatnonzero(rows["step"][1:] != 0)
    for key, (folder, manifest, ref_hash) in MODELS.items():
        model = FeatureReadout(models / folder / (manifest + ".json"), "cuda")
        reference = json.loads(pinned(references / (key + "-reference.json"), ref_hash))
        expected, _ = reference_rows(
            reference, len(valid), model.ids.tolist(), model.margin
        )
        got = []
        for start in range(0, len(valid), 32):
            ix = torch.from_numpy(valid[start : start + 32]).cuda()
            token, _ = model.propose(hidden[ix], active[ix])
            got.extend(token.tolist())
        proposals[key] = {
            "rows": len(got),
            "different": int(np.count_nonzero(expected != got)),
        }
    result = {
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(),
        "index": INDEX,
        "shard": SHARD,
        "rows": len(rows),
        "head_shape": list(w.shape),
        "embedding_shape": list(e.shape),
        "rows_with_exact_embeddings": int((diff == 0).sum()),
        "max_abs_embedding_difference": float(diff.max()),
        "projections": {str(b): projection(w, hidden, gold, b) for b in (1, 32)},
        "proposal_with_pack_embedding": proposals,
    }
    output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("target", "models", "references", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    run(**vars(parser.parse_args()))
