"""Select Qwen4 discriminant rank using the predeclared three-panel cost screen."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from chat_scale_capture import chunks
from chat_scale_student import dataset, traces
from compact_mtp import digest
from confidence_student import replay
from discriminant_copy import copy_tags, with_mask
from discriminant_student import (
    MARGINS,
    balanced_weights,
    count_by_group,
    discriminant,
    subspaces,
)
from folded_comparators import SHORT_IDS
from native_pair import write
from safetensors.torch import load_file, save_file
from stream_capture import splits

PLAN = "34fa81d962ddba83a0ea26e96fac45b10fa401805c4e70cf92327df9a4c831b9"
FISHER = "8193138efebb6a4c309f87693ff3d7b482ad48da4edbd14bf959560f95cf78c4"
WIDE_IDS = "b611728e077f606dc8cc8bf25453fa1717dea4e053623f1451040d2783f8a736"
CONTROLS = ("standalone128", "nested128")
CANDIDATES = ("nested64", "nested256", "nested512")


def select_rank(grid):
    reference = {p: ms["16"]["scaled"] for p, ms in grid["standalone128"].items()}
    selected = {}
    for name, panels in grid.items():
        costs = {
            margin: sum(panels[p][margin]["scaled"] / t for p, t in reference.items())
            / len(reference)
            for margin in panels["chat"]
        }
        best = min(costs, key=lambda m: (costs[m], float(m)))
        selected[name] = {
            "margin": best,
            "cost": costs[best],
            "panels": {p: rows[best] for p, rows in panels.items()},
        }

    def passes(candidate, control):
        a, b = selected[candidate], selected[control]
        return (
            a["cost"] <= 0.99 * b["cost"]
            and all(
                row["scaled"] <= 1.01 * b["panels"][p]["scaled"]
                for p, row in a["panels"].items()
            )
            and a["panels"]["chat"]["added_anchor"]
            >= b["panels"]["chat"]["added_anchor"] - 0.02
        )

    winners = [
        name
        for name in CANDIDATES
        if all(passes(name, control) for control in CONTROLS)
    ]
    return selected, min(winners, key=lambda n: selected[n]["cost"], default=None)


def evaluate(panels, encoder, head, ids, old_ids):
    rank = encoder.shape[1]
    wide = set(ids.tolist())
    result = {}
    for panel, (data, tags) in panels.items():
        groups = with_mask(traces(data, encoder, head, ids), tags, 224)
        scores = {}
        for margin in MARGINS:
            row = replay(groups, margin)
            added = count_by_group(groups, margin, old_ids, wide, all_anchors=True)[
                "added"
            ]
            row["added_anchor"] = added["accepted"] / max(1, added["eligible"])
            row["constant"] = row["target_ms"] + 0.4 * row["drafted"]
            row["scaled"] = row["target_ms"] + 0.4 * rank / 128 * row["drafted"]
            scores[str(margin)] = row
        result[panel] = scores
    return result


def fit(protocol, plan, rows, original, extra, study, fisher, wide, released, output):
    if output.exists():
        raise FileExistsError(output)
    for file, expected in (
        (protocol, PLAN),
        (fisher, FISHER),
        (wide, WIDE_IDS),
        (released, SHORT_IDS),
    ):
        if digest(file) != expected:
            raise ValueError(f"unexpected training input {file}")
    torch.set_num_threads(4)
    old = splits(original, extra, study)
    req = chunks(plan)
    chat = dataset(
        [(rows / k, "features", rs) for k, rs in req.items() if k.startswith("train-")]
    )
    prior = dataset([old[k] for k in ("mixed-train", "extra-train", "code-train")])
    w = balanced_weights(len(chat["gold"]), len(prior["gold"]))
    x = torch.cat([chat["x"], prior["x"]])
    y = torch.cat([chat["gold"], prior["gold"]])
    del chat, prior
    ids = torch.tensor(json.loads(wide.read_bytes()))
    old_ids = set(json.loads(released.read_bytes()))
    lookup = torch.full((248077,), len(ids))
    lookup[ids] = torch.arange(len(ids))
    labels = lookup[y]
    basis = subspaces(x, labels, w, len(ids), 512)["fisher"]
    sources = {
        "chat": (rows / "val", "features", req["val"]),
        "code": old["code-validation"],
        "mixed": old["mixed-validation"],
    }
    panels = {key: (dataset([src]), copy_tags(src)) for key, src in sources.items()}
    grid = {}
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        dest = Path(tmp) / "models"
        dest.mkdir()
        for name in (*CONTROLS, *CANDIDATES):
            if name == "standalone128":
                head = load_file(fisher)
                encoder = head["encoder"]
            else:
                rank = int(name.removeprefix("nested"))
                encoder = basis[:, :rank].contiguous()
                head, _ = discriminant(x @ encoder.float(), labels, w, len(ids))
                save_file(
                    {"encoder": encoder, **head}, str(dest / f"{name}.safetensors")
                )
            grid[name] = evaluate(panels, encoder, head, ids, old_ids)
        results, selected = select_rank(grid)
        write(
            dest / "validation.json",
            {
                "plan_sha256": PLAN,
                "selected": selected,
                "results": results,
                "grid": grid,
            },
        )
        dest.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "protocol",
        "plan",
        "rows",
        "original",
        "extra",
        "study",
        "fisher",
        "wide",
        "released",
        "output",
    ):
        parser.add_argument("--" + name, type=Path, required=True)
    fit(**vars(parser.parse_args()))
