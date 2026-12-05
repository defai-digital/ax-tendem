"""Capture Qwen4's four state streams on the pinned mixed and Python trajectories."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from code_student import requests
from compact_mtp import digest, validate_target
from direct_features import ROW, prompts, read
from feature_basis import extra_plans
from native_pair import invoke, write

STREAM_ROW = np.dtype(ROW.descr + [("streams", "<f4", (4, 2048))])


def splits(original, extra, study):
    code = requests(study / "plan.json")
    mixed = extra_plans()
    return {
        "mixed-train": (original, "train", prompts("train")),
        "extra-train": (extra, "extra_train", mixed["extra_train"]),
        "code-train": (study / "rows", "train", code["train"]),
        "mixed-validation": (original, "validation", prompts("validation")),
        "code-validation": (study / "rows", "validation", code["validation"]),
        "confirmation": (extra, "confirmation", mixed["confirmation"]),
        "code-test": (study / "rows", "test", code["test"]),
    }


def pack(raw, reference, output):
    captured = np.memmap(raw, dtype=STREAM_ROW, mode="r")
    direct = np.memmap(reference, dtype=ROW, mode="r")
    if len(captured) != len(direct) or any(
        not np.array_equal(captured[key], direct[key]) for key in ROW.names
    ):
        raise ValueError("stream capture differs from the archived direct trajectory")
    bits = captured["streams"].view("<u4")
    if not np.isfinite(captured["streams"]).all() or (bits & 0xFFFF).any():
        raise ValueError("expected finite stream values exactly representable in BF16")
    (bits >> 16).astype("<u2").tofile(output)
    return {
        "reference": digest(reference),
        "streams": digest(output),
        "rows": len(direct),
    }


def stream_tensor(path, receipt, rows):
    if (
        receipt["rows"] != rows
        or path.stat().st_size != rows * 4 * 2048 * 2
        or digest(path) != receipt["streams"]
    ):
        raise ValueError("incomplete or changed stream capture")
    bits = np.memmap(path, dtype="<u2", shape=(rows, 4, 2048), mode="r")
    return (bits.astype("<u4") << 16).view("<f4")


def capture(engine, target, original, extra, study, output):
    validate_target(target)
    if output.exists():
        raise FileExistsError(output)
    receipt = {}
    with TemporaryDirectory(dir=output.parent) as temp:
        dest = Path(temp) / "streams"
        dest.mkdir()
        for name, (folder, split, plan) in splits(original, extra, study).items():
            read(folder, split, plan)
            record = json.loads((folder / f"{split}.json").read_bytes())
            raw = Path(temp) / "features.bin"
            results = invoke(engine, target, ["capture-streams", raw], plan, False)
            if [row["token_ids"] for row in results] != record["output_ids"]:
                raise ValueError(f"direct tokens changed on {name}")
            receipt[name] = pack(raw, folder / f"{split}.bin", dest / f"{name}.bf16")
            raw.unlink()
        write(dest / "receipt.json", receipt)
        dest.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("engine", "target", "original", "extra", "study", "output"):
        parser.add_argument("--" + argument, required=True, type=Path)
    capture(**vars(parser.parse_args()))
