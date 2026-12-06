"""Time an independently trained Qwen4 readout with features already on the host."""

import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import numpy as np
from compact_mtp import digest
from direct_features import EOS, read
from native_anchor_gate import CAPTURE_BLOBS
from native_folded_cost import summarize
from safetensors.torch import load_file
from trained_feature_manifest import export


def bf16(x):
    bits = x.view(np.uint32)
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) & np.uint32(0xFFFF0000)
    return rounded.view(np.float32)


def norm(x):
    return x / np.sqrt(np.mean(x * x) + np.float32(1e-6))


def score(row, encoder, rows, bias, ids):
    x = np.concatenate((norm(row["hidden"]), norm(row["embedding"])))
    z = bf16(x @ encoder)
    scores = bf16(rows @ z) + bias
    best = np.argmax(scores)
    value = scores[best]
    scores[best] = -np.inf
    token = int(ids[best])
    return token if value - scores.max() >= 32 and token not in EOS else None


def run(capture, release):
    capture = capture / "validation"
    receipt = json.loads((capture / "features.json").read_bytes())
    raw = release / "measured/pass-0.json"
    bundle = release / "fit/rank-7351"
    if (
        digest(raw)
        != "888d22a95a44457e3b8be8557d9774ac8ce942411ab626763a20b9e005e4453c"
        or receipt["sha256"] != CAPTURE_BLOBS["validation"]
        or export(bundle, 32, 224).stem
        != "725f4191e7ca7651bbeb6fb3fc57f4d42db9b7ccf4d3e2051bf17333724543ad"
    ):
        raise ValueError(
            "expected v0.3.48 checkpoint, validation features and timing data"
        )
    groups = read(capture, "features", receipt["requests"])
    measurements = json.loads(raw.read_bytes())
    if [m["token_ids"] for m in measurements] != receipt["output_ids"]:
        raise ValueError("different direct trajectories")

    encoder = (
        load_file(bundle / "token_fit.safetensors")["encoder"].float().numpy().copy()
    )
    head = load_file(bundle / "readout.safetensors")
    weights = (
        encoder,
        head["rows"].float().numpy().copy(),
        head["bias"].numpy().copy(),
        np.array(json.loads((bundle / "ids.json").read_bytes())),
    )
    score(groups[0][0], *weights)
    passes = []
    order = range(len(measurements))
    for indices in (order, reversed(order)):
        timings = []
        different = 0
        for i in indices:
            for pos in measurements[i]["eligible_positions"]:
                start = perf_counter_ns()
                candidate = score(groups[i][pos], *weights)
                timings.append(perf_counter_ns() - start)
                different += candidate != measurements[i]["calls"][pos]["candidate"]
        passes.append(dict(**summarize(timings), differing_nominations=different))
    return passes


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--capture", type=Path, required=True)
    p.add_argument("--release", type=Path, required=True)
    print(json.dumps(run(**vars(p.parse_args())), indent=2))
