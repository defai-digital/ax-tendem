"""Export full and training-vocabulary readouts for the independent Qwen4 feature drafter."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from compact_mtp import INDEX, digest
from feature_prefix_copy import PARENT
from feature_student import HEAD
from native_pair import write
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from suffix_student import captures

VOCAB = 248320


def folded_rows(head_rows, decoder, bias):
    head_rows = head_rows.float()
    weights = (head_rows @ decoder.float().T).bfloat16()
    offsets = head_rows @ bias.float()
    if not torch.isfinite(weights).all() or not torch.isfinite(offsets).all():
        raise ValueError("nonfinite folded vocabulary weights")
    return weights.contiguous(), offsets.contiguous()


def run(target, parent, original, extra, output):
    index = target / "model.safetensors.index.json"
    key = "language_model.lm_head.weight"
    if digest(index) != INDEX or digest(parent / "token_fit.safetensors") != PARENT:
        raise ValueError("unexpected target or parent")
    shard = target / json.loads(index.read_bytes())["weight_map"][key]
    if digest(shard) != HEAD:
        raise ValueError("unexpected target vocabulary head")
    base = load_file(parent / "token_fit.safetensors")
    basis = hashlib.sha256()
    for key_name in ("decoder", "bias"):
        basis.update(
            base[key_name]
            .float()
            .contiguous()
            .numpy()
            .astype("<f4", copy=False)
            .tobytes()
        )
    groups = captures(original, "train") + captures(extra, "extra_train")
    seen = sorted(
        {i for req, ids in groups for i in req["token_ids"] + ids} | {248044, 248046}
    )
    shortlist = torch.tensor(seen, dtype=torch.long)
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(4)
    with (
        TemporaryDirectory(dir=output.parent) as tmp,
        safe_open(shard, framework="pt") as source,
    ):
        path = Path(tmp) / "models"
        path.mkdir()
        head = source.get_tensor(key)
        if head.shape != (VOCAB, 2048) or head.dtype != torch.bfloat16:
            raise ValueError("unexpected head layout")
        tiles, offsets = [], []
        for block in head.split(1024):
            w, b = folded_rows(block, base["decoder"], base["bias"])
            tiles.append(w)
            offsets.append(b)
        weights, biases = torch.cat(tiles), torch.cat(offsets)
        for name, ids in (("full", None), ("training", shortlist)):
            dest = path / name
            dest.mkdir()
            params = {"rows": weights, "bias": biases}
            if ids is not None:
                params = {"rows": weights[ids], "bias": biases[ids]}
                write(dest / "ids.json", ids.tolist())
            file = dest / "readout.safetensors"
            save_file(params, file)
            write(
                dest / "readout.json",
                {
                    "schema": "ax-tendem.qwen4-folded-readout.v1",
                    "parent": PARENT,
                    "basis": basis.hexdigest(),
                    "target_index": INDEX,
                    "target_head": HEAD,
                    "weights": digest(file),
                    "rows": len(params["bias"]),
                    "ids": digest(dest / "ids.json") if ids is not None else None,
                },
            )
        path.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("target", "parent", "original", "extra", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    run(**vars(parser.parse_args()))
