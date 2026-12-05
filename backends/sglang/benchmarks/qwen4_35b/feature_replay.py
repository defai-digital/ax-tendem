"""Compare AX proposals on the pinned v0.3.26 direct capture across tensor runtimes."""

import argparse
import io
import json
from pathlib import Path

import numpy as np
from feature_readout import ENCODER, IDS, READOUT, FeatureReadout, pinned

CAPTURE = "5bf5f43775e7622a01774865040bbc1195717b077213417d2ec2492fa994257c"
REFERENCE = "55bdfda269d0831b0290f209c746fee268733ac7ba37e211be6e07b656f72f4f"
ROW = np.dtype(
    [
        ("step", "<u4"),
        ("token", "<u4"),
        ("hidden", "<f4", 2048),
        ("embedding", "<f4", 2048),
    ]
)


def anchors(capture):
    rows = np.frombuffer(pinned(capture, CAPTURE), dtype=ROW)
    # Only anchors with a recorded successor in the same direct request.
    valid = rows["step"][1:] != 0
    return rows[:-1][valid], rows["token"][1:][valid]


def mlx_reference(bundle, rows):
    import mlx.core as mx

    # MLX reads BF16 weights natively. Authenticate the exact supplied files.
    encoder_file = bundle / "token_fit.safetensors"
    readout_file = bundle / "readout.safetensors"
    encoder = mx.load(io.BytesIO(pinned(encoder_file, ENCODER)), format="safetensors")[
        "encoder"
    ].astype(mx.float32)
    readout = mx.load(io.BytesIO(pinned(readout_file, READOUT)), format="safetensors")
    ids = np.asarray(json.loads(pinned(bundle / "ids.json", IDS)))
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
        proposals.append(int(ids[values.argmax()]) if margin >= 1.5 else -1)
        margins.append(margin)
    return {
        "capture": CAPTURE,
        "encoder": ENCODER,
        "readout": READOUT,
        "ids": IDS,
        "mlx": mx.__version__,
        "proposals": proposals,
        "margins": margins,
    }


def replay(bundle, rows, gold, reference, device, batch_size):
    import torch

    provenance = {
        "capture": CAPTURE,
        "encoder": ENCODER,
        "readout": READOUT,
        "ids": IDS,
    }
    if batch_size < 1 or any(reference.get(k) != v for k, v in provenance.items()):
        raise ValueError("invalid batch size or reference capture")
    expected = np.asarray(reference["proposals"])
    margins = np.asarray(reference["margins"])
    if (
        expected.shape != (len(rows),)
        or margins.shape != expected.shape
        or not np.isfinite(margins).all()
    ):
        raise ValueError("incomplete reference")
    model = FeatureReadout(bundle, device)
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
        "capture": CAPTURE,
        "device": device,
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
    p.add_argument("--bundle", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--generate-mlx-reference", action="store_true")
    group.add_argument("--reference", type=Path)
    p.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    p.add_argument("--batch-size", type=int, default=1)
    a = p.parse_args()
    rows, gold = anchors(a.capture)
    result = (
        mlx_reference(a.bundle, rows)
        if a.generate_mlx_reference
        else replay(
            a.bundle,
            rows,
            gold,
            json.loads(pinned(a.reference, REFERENCE)),
            a.device,
            a.batch_size,
        )
    )
    a.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if a.reference and result["different"]:
        raise SystemExit("proposal mismatch; see output report")
