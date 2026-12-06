"""Replay trained heads on CPU with the actual CUDA-pack embeddings and fixed MLX states."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
from feature_readout import FeatureReadout, pinned
from feature_target_alignment import INDEX, MODELS, SHARD, target_weights

# The MLX benchmark owns the direct feature format and verified-prefix copy policy.
sys.path.insert(
    0, str(Path(__file__).resolve().parents[3] / "mlx/benchmarks/qwen4-35b")
)
from direct_features import read
from trained_head_schedule import METADATA, route

TAIL = "3315b145530d4d108581dcf050880f5ca26caeb112b152fcb7886861a208adf9"
FRESH_META = "c33c98f02bec0c5fd310baef43e344f2ac8656d3fa587499f16556b96c8d22fc"
TAIL_REF = "af92e875cb48143f6274c50a240252f42cc92412e29de825c7a03d3f529ce0c8"


def predictions(model, indices, hidden, embeddings):
    out = []
    for start in range(0, len(indices), 32):
        ix = indices[start : start + 32]
        tokens, _ = model.propose(hidden[ix], embeddings[ix])
        out.extend(tokens.tolist())
    return out


def schedules(requests, groups, expected, actual, mask):
    changed = []
    offset = 0
    for i, (req, rows) in enumerate(zip(requests, groups, strict=True)):
        gold = rows["token"].tolist()
        stop = offset + len(gold) - 1
        left, lc = route(req, gold, expected[offset:stop], mask)
        right, rc = route(req, gold, actual[offset:stop], mask)
        if left != right:
            changed.append({"request": i, "mlx": lc, "cuda_pack": rc})
        offset = stop
    if offset != len(expected) or offset != len(actual):
        raise ValueError("capture did not consume every proposal")
    return changed


@torch.inference_mode()
def run(target, models, contrastive, references, output):
    torch.set_num_threads(1)
    _, weight = target_weights(target, "cpu")
    instances = {
        "tail": (
            contrastive / "tail-student" / (TAIL + ".json"),
            contrastive / "portable/reference.json",
            TAIL_REF,
        )
    }
    for key, (folder, manifest, ref_sha) in MODELS.items():
        instances["blended" if key == "frozen" else key] = (
            models / folder / (manifest + ".json"),
            references / (key + "-reference.json"),
            ref_sha,
        )
    result = {}
    for panel, folder, meta_sha in (
        ("chat64", models / "capture", METADATA),
        ("chat32", contrastive / "capture", FRESH_META),
    ):
        meta = json.loads(pinned(folder / "features.json", meta_sha))
        groups = read(folder, "features", meta["requests"])
        merged = np.concatenate(groups)
        hidden = torch.from_numpy(merged["hidden"].copy())
        original = torch.from_numpy(merged["embedding"].copy())
        active = weight[torch.from_numpy(merged["token"].astype("int64"))].float()
        diff = (original - active).abs().amax(1)
        indices = np.flatnonzero(merged["step"][1:] != 0)
        arms = {}
        for key, (manifest, ref, ref_sha) in instances.items():
            model = FeatureReadout(manifest, "cpu")
            expected = predictions(model, indices, hidden, original)
            actual = predictions(model, indices, hidden, active)
            if (
                panel == "chat64"
                and expected != json.loads(pinned(ref, ref_sha))["proposals"]
            ):
                raise ValueError("original features differ from the MLX reference")
            errors = [
                {"row": i, "mlx": a, "cuda_pack": b}
                for i, (a, b) in enumerate(zip(expected, actual, strict=True))
                if a != b
            ]
            arms[key] = {
                "manifest": manifest.stem,
                "mismatches": errors,
                "changed_schedules": schedules(
                    meta["requests"], groups, expected, actual, model.copy_mask
                ),
            }
        result[panel] = {
            "capture": meta["sha256"],
            "anchors": len(merged),
            "eligible": len(indices),
            "identical_embeddings": int((diff == 0).sum()),
            "max_embedding_error": float(diff.max()),
            "models": arms,
        }
    report = {
        "execution": "PyTorch CPU, batch 32, MLX hidden states; swap only the verified token embedding",
        "shard": SHARD,
        "index": INDEX,
        "panels": result,
    }
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("target", "models", "contrastive", "references", "output"):
        p.add_argument("--" + key, required=True, type=Path)
    run(**vars(p.parse_args()))
