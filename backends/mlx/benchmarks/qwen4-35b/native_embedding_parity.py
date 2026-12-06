"""Check the target's MXFP8 input embedding against captured training and validation rows."""

import argparse
import json

import numpy as np
from compact_mtp import INDEX, digest
from direct_features import WIDTH, read
from native_anchor_gate import verified_receipt
from native_parameter_slot import TRAIN
from safetensors import safe_open
from suffix_precedence import RECEIPTS


def decode(words, scales):
    if words.dtype != np.dtype("<u4"):
        raise ValueError("expected packed little-endian U32 words")
    codes = np.ascontiguousarray(words).view(np.uint8)
    if (
        codes.ndim not in (1, 2)
        or codes.shape[-1] != WIDTH
        or scales.shape != (*codes.shape[:-1], WIDTH // 32)
        or scales.dtype != np.uint8
    ):
        raise ValueError("unexpected MXFP8 layout")
    mag = codes & 127
    exp = (mag >> 3).astype(int)
    frac = mag & 7
    values = np.where(exp == 0, frac / 512.0, np.ldexp(1 + frac / 8.0, exp - 7))
    if np.any(mag == 127) or np.any(scales == 255):
        raise ValueError("nonfinite MXFP8 embedding")
    signed = np.where(codes < 128, values, -values)
    return np.ldexp(signed, np.repeat(scales.astype(int) - 127, 32, axis=-1))


EMBEDDING = "language_model.model.embed_tokens."
SHARD_SHA = "d719cd916913d1571d379c8342635269eb8d56bcaa4b408c55ce17e9e5e3d33f"


def embedding_shard(target):
    index_path = target / "model.safetensors.index.json"
    if digest(index_path) != INDEX:
        raise ValueError("unexpected target index")
    index = json.loads(index_path.read_bytes())["weight_map"]
    shard = target / index[EMBEDDING + "weight"]
    if (
        index[EMBEDDING + "weight"] != index[EMBEDDING + "scales"]
        or digest(shard) != SHARD_SHA
    ):
        raise ValueError("unexpected target embedding shard")
    return shard


def run(target, model, capture):
    reports = {}
    with safe_open(embedding_shard(target), framework="numpy") as tensors:
        weights = tensors.get_slice(EMBEDDING + "weight")
        scales = tensors.get_slice(EMBEDDING + "scales")
        for split, sha in (("train", TRAIN), ("validation", RECEIPTS["validation"])):
            receipt = verified_receipt(model, capture, split, sha)
            groups = read(capture / split, "features", receipt["requests"])
            checked = {}
            for group in groups:
                for row in group:
                    token = int(row["token"])
                    if token not in checked:
                        checked[token] = decode(weights[token], scales[token])
                    if not np.array_equal(checked[token], row["embedding"]):
                        raise ValueError(
                            f"{split} token {token} differs from the target"
                        )
            reports[split] = {
                "rows": sum(map(len, groups)),
                "distinct_tokens": len(checked),
            }
    return reports


if __name__ == "__main__":
    from pathlib import Path

    p = argparse.ArgumentParser(description=__doc__)
    for k in ("target", "model", "capture"):
        p.add_argument("--" + k, type=Path, required=True)
    print(json.dumps(run(**vars(p.parse_args())), indent=2))
