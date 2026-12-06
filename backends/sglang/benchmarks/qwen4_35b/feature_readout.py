"""Propose a single verified-prefix token with a released or independently trained AX feature student."""

import hashlib
import json
import struct
from itertools import pairwise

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


TARGET_INDEX = "015a6456b0b0b5bbc7ec9ede9f9e3b4134931dd5b4dd7121174de62a7e09306d"
TARGET_HEAD = "a96513da886db131a3d2b89d5bf7f047c92aa2e2cb3c6795ba40b2d6f356f821"
FOLDED_PARENT = "9f12228d6b4e5139e60afe5f54421267225117ce9a3b66f6b273d4b1b54cbbb8"
FILES = {
    "encoder_sha256": "token_fit.safetensors",
    "readout_sha256": "readout.safetensors",
    "ids_sha256": "ids.json",
    "readout_config_sha256": "readout.json",
    "student_config_sha256": "student.json",
}


def unique_fields(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("duplicate deployment metadata field")
    return result


def read_manifest(path):
    raw = path.read_bytes()
    if path.name != hashlib.sha256(raw).hexdigest() + ".json":
        raise ValueError("deployment manifest name differs from its contents")
    config = json.loads(raw, object_pairs_hook=unique_fields)
    required = {*FILES, "schema", "margin"}
    if not isinstance(config, dict) or config.keys() not in (
        required,
        required | {"copy_mask"},
    ):
        raise ValueError("unexpected deployment manifest fields")
    margin = config["margin"]
    mask = config.get("copy_mask", 234)
    if (
        config["schema"] != "ax-tendem.trained-feature.v1"
        or type(mask) is not int
        or not 0 <= mask <= 255
        or type(margin) not in (int, float)
        or not 0 <= margin <= torch.finfo(torch.float32).max
    ):
        raise ValueError("invalid trained feature deployment")
    # Match the runtime representation even for a hand-authored manifest.
    config["margin"] = struct.unpack("!f", struct.pack("!f", margin))[0]
    config["copy_mask"] = mask
    files = {k: pinned(path.parent / name, config[k]) for k, name in FILES.items()}
    student = json.loads(
        files["student_config_sha256"], object_pairs_hook=unique_fields
    )
    head = json.loads(files["readout_config_sha256"], object_pairs_hook=unique_fields)
    if (
        not isinstance(student, dict)
        or not isinstance(head, dict)
        or not isinstance(student.get("weights"), dict)
        or student.get("schema") != "ax-tendem.feature-student.v1"
        or student.get("rank") != 128
        or student.get("target_index") != TARGET_INDEX
        or student.get("head_shard") != TARGET_HEAD
        or student["weights"].get("token_fit") != config["encoder_sha256"]
        or head.get("schema") != "ax-tendem.qwen4-folded-readout.v1"
        or head.get("target_index") != TARGET_INDEX
        or head.get("target_head") != TARGET_HEAD
        or head.get("parent") != FOLDED_PARENT
        or head.get("weights") != config["readout_sha256"]
        or head.get("ids") != config["ids_sha256"]
    ):
        raise ValueError("unexpected student/readout metadata")
    return config, head, files


def rms(x):
    x = x.float()
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6)


def select(scores, ids, threshold=1.5):
    values, indices = scores.topk(2, dim=-1)
    margin = values[..., 0] - values[..., 1]
    # Unlike argmax, topk can return a later index for tied maxima.
    winner = scores.argmax(dim=-1) if threshold == 0 else indices[..., 0]
    token = ids[winner]
    # Keep the row invalid even when the nonfinite value is below both winners.
    margin = margin.masked_fill(~scores.isfinite().all(-1), float("nan"))
    return torch.where(margin >= threshold, token, -1), margin


class FeatureReadout:
    def __init__(self, bundle, device):
        """Load the v0.3.28 directory, or a content-addressed trained manifest."""
        self.margin = 1.5
        self.copy_mask = 234
        if bundle.is_dir():
            enc = load(pinned(bundle / "token_fit.safetensors", ENCODER))
            readout = load(pinned(bundle / "readout.safetensors", READOUT))
            ids = json.loads(pinned(bundle / "ids.json", IDS))
        else:
            config, meta, files = read_manifest(bundle)
            self.margin = config["margin"]
            self.copy_mask = config["copy_mask"]
            enc = load(files["encoder_sha256"])
            readout = load(files["readout_sha256"])
            ids = json.loads(files["ids_sha256"])
            if (
                not isinstance(ids, list)
                or not 2 <= len(ids) <= 248077
                or type(meta.get("rows")) is not int
                or meta["rows"] != len(ids)
                or any(type(i) is not int or not 0 <= i <= 248076 for i in ids)
                or any(a >= b for a, b in pairwise(ids))
            ):
                raise ValueError("invalid trained shortlist")
            shapes = {"encoder": (4096, 128), "decoder": (128, 2048), "bias": (2048,)}
            if (
                any(
                    k not in enc
                    or enc[k].dtype != torch.bfloat16
                    or enc[k].shape != shape
                    for k, shape in shapes.items()
                )
                or set(readout) != {"rows", "bias"}
                or readout["rows"].shape != (len(ids), 128)
                or readout["rows"].dtype != torch.bfloat16
                or readout["bias"].shape != (len(ids),)
                or readout["bias"].dtype != torch.float32
            ):
                raise ValueError("invalid trained feature tensor shape or dtype")
            if any(
                not tensor.isfinite().all()
                for tensor in (enc["encoder"], readout["rows"], readout["bias"])
            ):
                raise ValueError("nonfinite trained projection")
            basis = hashlib.sha256()
            for name in ("decoder", "bias"):
                basis.update(
                    enc[name]
                    .float()
                    .contiguous()
                    .numpy()
                    .astype("<f4", copy=False)
                    .tobytes()
                )
            if basis.hexdigest() != meta.get("basis"):
                raise ValueError("readout does not match the student basis")
        self.encoder = enc["encoder"].to(device=device, dtype=torch.float32)
        self.rows_t = readout["rows"].to(device).T
        self.bias = readout["bias"].to(device)
        self.ids = torch.tensor(ids, device=device)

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
        return select(scores, self.ids, self.margin)
