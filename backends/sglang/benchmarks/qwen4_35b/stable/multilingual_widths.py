"""Measure stock and Tendem at physical widths four and eight on fixed multilingual requests."""

import argparse
import json
import os
import sys
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import panel
from stable.compare_drafters import check_quantized_artifacts
from stable.ple_placement import measure_lane

CALIBRATION = "508da1e60fb1a2cfc0d96ccf96555c31a3677635df66631a16a790da99fcfc10"
ORDER = (("stock", 8), ("ranked", 4), ("stock", 4), ("ranked", 8))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("target", "parent", "basis", "output", "calibration"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--quantized", type=Path)
    parser.add_argument("--bf16-target", action="store_true")
    parser.add_argument("--port", type=int, default=31465)
    a = parser.parse_args()
    panel.validate_artifacts(a)
    if a.quantized:
        check_quantized_artifacts(a.quantized)
    data = json.loads(a.calibration.read_bytes())
    if (
        panel.digest(a.calibration) != CALIBRATION
        or panel.digest(a.target / "tokenizer-compat/tokenizer.json")
        != data["tokenizer_sha256"]
    ):
        raise ValueError("unexpected validation requests or tokenizer")
    cases = [
        {"id": str(i), "domain": "multilingual", "request": r}
        for i, r in enumerate(data["validation"])
    ]
    a.paired_shortlist = None
    a.output.mkdir()
    for var in (
        "AX_TENDEM_VERIFY_TRACE",
        "AX_TENDEM_BOUNDED_QSA",
        "TENDEM_DRAFT_CALIB",
        "TENDEM_DRAFT_CHECK_W4A4",
    ):
        os.environ.pop(var, None)
    os.environ.update(
        AX_TENDEM_STABLE_HC="1",
        AX_TENDEM_STABLE_NVFP4_ROUTES="1",
        AX_TENDEM_ORDERED_NVFP4_REDUCE="1",
    )
    stock = a.parent
    for i, (lane, width) in enumerate((*ORDER, *reversed(ORDER))):
        quantized = bool(a.quantized) and lane == "ranked"
        a.parent = a.quantized if quantized else stock
        a.block_size = width
        os.environ.update(
            TENDEM_DRAFT_QUANT=str(int(quantized)),
            TENDEM_DRAFT_CHECK_QWEN35=str(int(quantized)),
        )
        panel.run(
            a,
            f"{lane}-{i}-w{width}",
            cases,
            measurement=partial(
                measure_lane, lane=lane, quantized=quantized, reverse=i >= len(ORDER)
            ),
            fp8_nomination=quantized,
        )


if __name__ == "__main__":
    main()
