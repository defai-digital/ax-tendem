"""Test whether the frozen BF16 student readout can express teacher-only labels."""

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
from compact_mtp import HERE, INDEX, digest
from compact_prepacked_study import archived
from direct_features import EOS
from feature_prefix_copy import PARENT
from feature_student import HEAD
from feature_witness import check, witnesses
from native_pair import write
from safetensors.torch import load_file


def run(target, parent, audit, repository, prior, recent, workflows, output):
    weight = parent / "token_fit.safetensors"
    index = target / "model.safetensors.index.json"
    if digest(weight) != PARENT or digest(index) != INDEX:
        raise ValueError("unexpected student or target")
    key = "language_model.lm_head.weight"
    shard = target / json.loads(index.read_bytes())["weight_map"][key]
    if digest(shard) != HEAD:
        raise ValueError("unexpected head")
    trace = json.loads((audit / "summary.json").read_bytes())["panels"]
    plans = {
        "historical": repository,
        "six_edits": prior,
        "eight_edits": recent,
        "workflows": workflows,
    }
    occurrences = {}
    for group, folder in plans.items():
        data = archived(audit / (group + ".json"), trace[group]["sha256"])
        cases = archived(folder / "plan.json", data["plan_sha256"])
        labels = []
        for c, fs, ms in zip(cases, data["student"], data["mtp"], strict=True):
            for offset, (f, m) in enumerate(
                zip(fs["anchors"], ms["anchors"], strict=True)
            ):
                if (
                    offset + 2 < c["request"]["max_new_tokens"]
                    and f["copy"] is None
                    and f["gold"] not in EOS
                    and m[2] == f["gold"]
                    and f["best"] != f["gold"]
                ):
                    labels.append(f["gold"])
        if len(labels) != trace[group]["counts"]["abstain"].get("mtp_only", 0):
            raise ValueError("position selection differs from audit")
        occurrences[group] = labels
    labels = np.array(
        sorted({i for ids in occurrences.values() for i in ids}), dtype=np.int32
    )
    if not len(labels):
        raise ValueError("no teacher-only examples")
    model = load_file(weight)
    decoder, bias = (mx.array(model[k].float().numpy()) for k in ("decoder", "bias"))
    head = mx.load(str(shard))[key]
    radius = json.loads((HERE / "feature-distill-results.json").read_bytes())[
        "representability"
    ]["coordinate_radius_train_p95"]
    coord, hit = witnesses(
        labels,
        head.astype(mx.float32) @ decoder.T,
        head.astype(mx.float32) @ bias,
        decoder,
        bias,
        head,
        radius,
    )
    coordinate_file = output.with_suffix(".npz")
    if coordinate_file == output:
        raise ValueError("use a JSON path for the witness report")
    np.savez_compressed(coordinate_file, token_ids=labels, coordinates=coord)
    with np.load(coordinate_file, allow_pickle=False) as saved:
        if not np.array_equal(saved["token_ids"], labels):
            raise ValueError("witness ID map changed")
        actual = np.asarray(check(mx.array(saved["coordinates"]), decoder, bias, head))
    if (
        not np.array_equal(actual == labels, hit)
        or np.max(np.linalg.norm(coord, axis=1)) > radius + 1e-4
    ):
        raise ValueError("witness readback or norm mismatch")
    valid = set(labels[hit].tolist())
    write(
        output,
        {
            "coordinate_sha256": digest(coordinate_file),
            "radius": radius,
            "unique_labels": labels.tolist(),
            "witness_top1": actual.tolist(),
            "panels": {
                k: {
                    "positions": len(ids),
                    "expressible_positions": sum(i in valid for i in ids),
                    "distinct": len(set(ids)),
                    "expressible_distinct": len(set(ids) & valid),
                }
                for k, ids in occurrences.items()
            },
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in (
        "target",
        "parent",
        "audit",
        "repository",
        "prior",
        "recent",
        "workflows",
        "output",
    ):
        p.add_argument("--" + k, type=Path, required=True)
    run(**vars(p.parse_args()))
