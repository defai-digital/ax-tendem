"""Propose a single verified-prefix token with the v0.3.28 AX feature student."""

import hashlib
import json

import torch
from safetensors.torch import load

ENCODER = "0fc8b9533897802e85e234d26c2e31a7532bfe514234c20bc9959e73c5d10999"
READOUT = "bcb2c4505c3f59387645748220b8b19956917f5aa81a574b3e2b39db4f196d2d"
IDS = "72dd39f78469fbe2b375594e1c0178833826a7efd8fd7a321979e1124c24f5c6"


def pinned(file, expected):
    data = file.read_bytes()
    if hashlib.sha256(data).hexdigest() != expected:
        raise ValueError(f"unexpected calibrated artifact: {file.name}")
    return data


def rms(x):
    x = x.float()
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)


def select(scores, ids):
    # Tied maxima have zero margin and always abstain.
    values, indices = scores.topk(2, dim=-1)
    margin = values[..., 0] - values[..., 1]
    token = ids[indices[..., 0]]
    return torch.where((margin >= 1.5) & scores.isfinite().all(-1), token, -1), margin


class FeatureReadout:
    def __init__(self, bundle, device):
        self.encoder = load(pinned(bundle / "token_fit.safetensors", ENCODER))[
            "encoder"
        ].to(device=device, dtype=torch.float32)
        readout = load(pinned(bundle / "readout.safetensors", READOUT))
        self.rows_t = readout["rows"].to(device).T
        self.bias = readout["bias"].to(device)
        self.ids = torch.tensor(
            json.loads(pinned(bundle / "ids.json", IDS)), device=device
        )

    @torch.inference_mode()
    def propose(self, hidden, anchor_embedding):
        """Consume post-mixer state and the embedding of the newly verified anchor.

        Returns one token ID per row, or -1 on abstention, plus the score margins.
        Hidden and anchor_embedding share a batch shape ending in width 2048.
        """
        if hidden.shape != anchor_embedding.shape or hidden.shape[-1:] != (2048,):
            raise ValueError("expected aligned 2048-wide target and embedding rows")
        if hidden.is_cuda and torch.get_float32_matmul_precision() != "highest":
            raise ValueError("calibrated encoder requires full FP32 matmul precision")
        with torch.autocast(hidden.device.type, enabled=False):
            x = torch.cat((rms(hidden), rms(anchor_embedding)), dim=-1)
            coords = (x @ self.encoder).to(torch.bfloat16)
            scores = (coords @ self.rows_t).float() + self.bias
        return select(scores, self.ids)
