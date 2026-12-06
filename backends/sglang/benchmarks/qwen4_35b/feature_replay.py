"""Compare AX proposals on pinned direct target captures across tensor runtimes."""

import argparse
import io
import json
from pathlib import Path

import numpy as np
from feature_readout import ENCODER, IDS, READOUT, FeatureReadout, pinned, read_manifest

CAPTURE = "5bf5f43775e7622a01774865040bbc1195717b077213417d2ec2492fa994257c"
REFERENCE = "55bdfda269d0831b0290f209c746fee268733ac7ba37e211be6e07b656f72f4f"
CHAT_CAPTURE = "5267e33c7fb4825105c7d54c4245d6fae9fb07a2556c3749a0b97e1eb2d0dc32"
ROW = np.dtype(
    [
        ("step", "<u4"),
        ("token", "<u4"),
        ("hidden", "<f4", 2048),
        ("embedding", "<f4", 2048),
    ]
)


def anchors(capture, capture_hash=CAPTURE):
    rows = np.frombuffer(pinned(capture, capture_hash), dtype=ROW)
    # Only anchors with a recorded successor in the same direct request.
    valid = rows["step"][1:] != 0
    return rows[:-1][valid], rows["token"][1:][valid]


def provenance(bundle, capture_hash=None):
    if bundle.is_dir():
        return {"capture": CAPTURE, "encoder": ENCODER, "readout": READOUT, "ids": IDS}
    config, _, _ = read_manifest(bundle)
    return {
        "capture": capture_hash if capture_hash is not None else CHAT_CAPTURE,
        "manifest": bundle.stem,
        "encoder": config["encoder_sha256"],
        "readout": config["readout_sha256"],
        "ids": config["ids_sha256"],
        "margin": config["margin"],
        "copy_mask": config["copy_mask"],
    }


def mlx_reference(bundle, rows, capture_hash=None):
    import mlx.core as mx

    info = provenance(bundle, capture_hash)
    folder = bundle if bundle.is_dir() else bundle.parent
    encoder = mx.load(
        io.BytesIO(pinned(folder / "token_fit.safetensors", info["encoder"])),
        format="safetensors",
    )["encoder"].astype(mx.float32)
    readout = mx.load(
        io.BytesIO(pinned(folder / "readout.safetensors", info["readout"])),
        format="safetensors",
    )
    ids = np.asarray(json.loads(pinned(folder / "ids.json", info["ids"])))
    threshold = info.get("margin", 1.5)
    proposals = []
    margins = []
    for row in rows:
        parts = [
            mx.fast.rms_norm(mx.array(row[k].copy()).reshape(1, 1, 2048), None, 1e-6)
            for k in ("hidden", "embedding")
        ]
        coord = (mx.concatenate(parts, axis=-1) @ encoder).astype(mx.bfloat16)
        scores = (coord @ readout["rows"].T).astype(mx.float32) + readout["bias"]
        values = np.asarray(scores).ravel()
        if not np.isfinite(values).all():
            raise ValueError("nonfinite reference readout")
        hi = np.partition(values, -2)[-2:]
        margin = float(hi[1] - hi[0])
        proposals.append(int(ids[values.argmax()]) if margin >= threshold else -1)
        margins.append(margin)
    return {
        **info,
        "mlx": mx.__version__,
        "proposals": proposals,
        "margins": margins,
    }


def reference_rows(reference, size, ids, threshold):
    expected = np.asarray(reference["proposals"])
    margins = np.asarray(reference["margins"])
    if (
        size < 1
        or expected.shape != (size,)
        or expected.dtype.kind not in "iu"
        or margins.shape != expected.shape
        or margins.dtype.kind not in "iuf"
        or not np.isfinite(margins).all()
        or (margins < 0).any()
        or not np.isin(expected, [-1, *ids]).all()
        or not np.array_equal(expected != -1, margins >= threshold)
    ):
        raise ValueError("invalid reference decisions or margins")
    return expected, margins


def replay(bundle, rows, gold, reference, device, batch_size, capture_hash=None):
    import torch

    info = provenance(bundle, capture_hash)
    if batch_size < 1 or any(reference.get(k) != v for k, v in info.items()):
        raise ValueError("invalid batch size or reference provenance")
    if bundle.is_file() and (
        not isinstance(reference.get("mlx"), str) or not reference["mlx"]
    ):
        raise ValueError("missing MLX version in trained reference")
    model = FeatureReadout(bundle, device)
    expected, margins = reference_rows(
        reference, len(rows), model.ids.tolist(), model.margin
    )
    got, gaps = [], []
    for start in range(0, len(rows), batch_size):
        chunk = rows[start : start + batch_size]
        hidden, embed = (
            torch.from_numpy(chunk[k].copy()).to(device)
            for k in ("hidden", "embedding")
        )
        token, gap = model.propose(hidden, embed)
        got.extend(token.tolist())
        gaps.extend(gap.tolist())
    if not np.isfinite(gaps).all():
        raise ValueError("nonfinite replay margins")
    actual = np.asarray(got)
    differences = np.flatnonzero(actual != expected)
    return {
        **(
            {**info, "mlx_reference_version": reference["mlx"]}
            if bundle.is_file()
            else {"capture": CAPTURE}
        ),
        "device": device,
        **(
            {
                "gpu": torch.cuda.get_device_name(device),
                "cuda_runtime": torch.version.cuda,
                "fp32_matmul_precision": torch.get_float32_matmul_precision(),
                "bf16_reduced_precision_reduction": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
            }
            if bundle.is_file() and device == "cuda"
            else {}
        ),
        "torch": torch.__version__,
        "batch": batch_size,
        "rows": len(rows),
        "correct_nonterminal_proposals": int(
            ((actual == gold) & ~np.isin(gold, (248044, 248046))).sum()
        ),
        "reference_proposals": int((expected >= 0).sum()),
        "actual_proposals": int((actual >= 0).sum()),
        "different": len(differences),
        "admission_differences": int(((actual >= 0) != (expected >= 0)).sum()),
        "max_margin_error": float(np.max(np.abs(margins - gaps))),
        "mismatches": [
            {
                "row": int(i),
                "expected": int(expected[i]),
                "actual": int(actual[i]),
                "mlx_margin": margins[i],
                "torch_margin": gaps[i],
            }
            for i in differences
        ],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--capture", type=Path, required=True)
    model = p.add_mutually_exclusive_group(required=True)
    model.add_argument("--bundle", type=Path, help="v0.3.28 calibrated directory")
    model.add_argument(
        "--manifest", type=Path, help="v0.3.33 trained manifest on the 64-chat capture"
    )
    p.add_argument(
        "--capture-sha256", help="pinned digest of an alternative trained-model capture"
    )
    p.add_argument("--output", type=Path, required=True)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--generate-mlx-reference", action="store_true")
    group.add_argument("--reference", type=Path)
    p.add_argument(
        "--reference-sha256", help="expected MLX reference digest for a trained bundle"
    )
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--batch-size", type=int, default=1)
    a = p.parse_args()
    bundle = a.manifest or a.bundle
    if a.manifest and not a.manifest.is_file():
        p.error("--manifest expects a content-addressed JSON file")
    if a.bundle and not a.bundle.is_dir():
        p.error("--bundle expects the v0.3.28 directory")
    if a.manifest and a.reference and not a.reference_sha256:
        p.error("trained model replay requires --reference-sha256")
    if a.reference_sha256 and not (a.manifest and a.reference):
        p.error("--reference-sha256 requires --manifest and --reference")
    if a.capture_sha256 is not None and not a.manifest:
        p.error("--capture-sha256 requires --manifest")
    capture_hash = a.capture_sha256 or (CHAT_CAPTURE if a.manifest else CAPTURE)
    rows, gold = anchors(a.capture, capture_hash)
    result = (
        mlx_reference(bundle, rows, capture_hash)
        if a.generate_mlx_reference
        else replay(
            bundle,
            rows,
            gold,
            json.loads(pinned(a.reference, a.reference_sha256 or REFERENCE)),
            a.device,
            a.batch_size,
            capture_hash,
        )
    )
    if a.manifest and a.reference:
        result["reference_sha256"] = a.reference_sha256
    a.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if a.reference and result["different"]:
        raise SystemExit("proposal mismatch; see output report")
