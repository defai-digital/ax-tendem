"""Export the trained Qwen4 feature model and its margin for the buffered inference CLI."""

import argparse
import hashlib
import json
import math
import struct
from pathlib import Path
from tempfile import NamedTemporaryFile

from compact_mtp import digest


def export(bundle, margin, copy_mask=None):
    if copy_mask is not None and (
        type(copy_mask) is not int or not 0 <= copy_mask <= 255
    ):
        raise ValueError("copy mask must be an integer in [0, 255]")
    if not math.isfinite(margin) or margin < 0:
        raise ValueError("margin must be finite and nonnegative")
    try:
        margin = struct.unpack("!f", struct.pack("!f", margin))[0]
    except OverflowError as exc:
        raise ValueError("margin exceeds the runtime FP32 range") from exc
    student = json.loads((bundle / "student.json").read_bytes())
    readout = json.loads((bundle / "readout.json").read_bytes())
    files = {
        "encoder_sha256": "token_fit.safetensors",
        "readout_sha256": "readout.safetensors",
        "ids_sha256": "ids.json",
        "readout_config_sha256": "readout.json",
        "student_config_sha256": "student.json",
    }
    hashes = {key: digest(bundle / name) for key, name in files.items()}
    if (
        student["weights"]["token_fit"] != hashes["encoder_sha256"]
        or readout["weights"] != hashes["readout_sha256"]
        or readout["ids"] != hashes["ids_sha256"]
    ):
        raise ValueError("bundle contents disagree with the training metadata")
    raw = (
        json.dumps(
            {
                "schema": "ax-tendem.trained-feature.v1",
                "margin": margin,
                **hashes,
                **({"copy_mask": copy_mask} if copy_mask is not None else {}),
            },
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
        + "\n"
    ).encode()
    dest = bundle / (hashlib.sha256(raw).hexdigest() + ".json")
    if dest.exists():
        if dest.read_bytes() != raw:
            raise ValueError("existing deployment manifest differs")
    else:
        with NamedTemporaryFile(dir=bundle, delete=False) as f:
            temp = Path(f.name)
            try:
                f.write(raw)
                f.close()
                temp.replace(dest)
            finally:
                temp.unlink(missing_ok=True)
    return dest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--margin", type=float, required=True)
    parser.add_argument(
        "--copy-mask", type=int, help="suffix-copy buckets to admit (default 234)"
    )
    args = parser.parse_args()
    print(export(args.bundle, args.margin, args.copy_mask))
