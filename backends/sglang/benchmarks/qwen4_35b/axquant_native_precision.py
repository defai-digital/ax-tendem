"""Measure the decision sensitivity of independent native heads to AX Quant NVFP4 weights."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from axquant.nvfp4 import dequantize_nvfp4, quantize_nvfp4_cuda
from feature_readout import FeatureReadout, rms, select

FEATURE_SHA = "a6ffbbb2b9c6bfd795d094cc6b7e25764c99719d72c8a91664821842be93f811"
MODELS = {
    "7351": "725f4191e7ca7651bbeb6fb3fc57f4d42db9b7ccf4d3e2051bf17333724543ad",
    "7352": "6b76987ba1f7bb69621946e2c49ceefeebbe3d6ca0ccb6519e85ed91261c52c2",
}
ROW = np.dtype(
    [
        ("step", "<u4"),
        ("token", "<u4"),
        ("hidden", "<f4", 2048),
        ("embedding", "<f4", 2048),
    ]
)


def quantized(weight):
    packed = quantize_nvfp4_cuda(weight)
    decoded = torch.from_numpy(dequantize_nvfp4(packed)).to(
        device=weight.device, dtype=weight.dtype
    )
    return decoded, packed.packed.nbytes + packed.scale_bytes.nbytes + 4


@torch.inference_mode()
def measure(root):
    path = root / "unseen-capture/features.bin"
    if hashlib.sha256(path.read_bytes()).hexdigest() != FEATURE_SHA:
        raise ValueError("unmatched target states")
    data = np.memmap(path, dtype=ROW, mode="r")
    idx = np.flatnonzero(data["step"][1:] != 0)
    x = torch.cat(
        [
            rms(torch.from_numpy(data[k][idx].copy()).cuda())
            for k in ("hidden", "embedding")
        ],
        dim=1,
    )
    gold = torch.from_numpy(data["token"][idx + 1].astype("int64")).cuda()
    result = {}
    for seed, manifest in MODELS.items():
        head = FeatureReadout(root / ("rank-" + seed) / (manifest + ".json"), "cuda")
        enc = head.encoder.T.contiguous()
        readout = head.rows_t.T.contiguous()
        enc4, enc_bytes = quantized(enc)
        head4, read_bytes = quantized(readout)
        baseline = None
        for name, w, r, size in (
            ("reference", enc, readout, enc.numel() * 2 + readout.nbytes),
            ("encoder4", enc4, readout, enc_bytes + readout.nbytes),
            ("readout4", enc, head4, enc.numel() * 2 + read_bytes),
            ("both4", enc4, head4, enc_bytes + read_bytes),
        ):
            logits = ((x @ w.T).bfloat16() @ r.T).float() + head.bias
            token, _ = select(logits, head.ids, head.margin)
            if baseline is None:
                baseline = token
            result[seed + "-" + name] = {
                "matrix_storage_bytes": size,
                "positions": len(idx),
                "correct_top1": (head.ids[logits.argmax(1)] == gold).sum().item(),
                "admitted": (token >= 0).sum().item(),
                "correct_admitted": (token == gold).sum().item(),
                "decision_changes": (token != baseline).sum().item(),
            }
    return {
        "device": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "seeds": result,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(json.dumps(measure(parser.parse_args().root), indent=2))
