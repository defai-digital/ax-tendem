"""Fit token-class discriminants on verified states with the same serving rank and vocabulary."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from chat_scale_capture import chunks
from chat_scale_student import dataset, diagnose, traces
from compact_mtp import digest
from confidence_student import replay
from direct_features import EOS
from folded_comparators import SHORT_IDS
from native_pair import write
from safetensors.torch import load_file, save_file
from stream_capture import splits

RANK = 128
# Optimize each route's margin on the same validation panels and serving cost model.
MARGINS = (0, 0.25, 0.5, 1, 1.5, 2, 3, 4, 6, 8, 12, 16, 32)


def moments(x, labels, weights, classes):
    mass = torch.zeros(classes, dtype=x.dtype).index_add_(0, labels, weights)
    sums = torch.zeros(classes, x.shape[1], dtype=x.dtype)
    for i in range(0, len(x), 1024):
        sl = slice(i, i + 1024)
        sums.index_add_(0, labels[sl], x[sl] * weights[sl, None])
    return mass, sums


def balanced_weights(nchat, nprior):
    # Effective counts sum to the number of observed labels; the corpora get equal mass.
    total = nchat + nprior
    return torch.cat(
        [
            torch.full((nchat,), total / (2 * nchat)),
            torch.full((nprior,), total / (2 * nprior)),
        ]
    )


def cov(x, weights, center):
    total = torch.zeros(x.shape[1], x.shape[1], dtype=x.dtype)
    for batch, w in zip(x.split(1024), weights.split(1024), strict=True):
        values = (batch - center) * w.sqrt()[:, None]
        total.addmm_(values.T, values)
    return total / weights.sum()


def stabilized(c):
    c = (c + c.T) * 0.5
    c.diagonal().add_(0.1 * c.diagonal().mean().clamp_min(1.0e-6))
    return c


def subspaces(x, labels, weights, classes, rank):
    center = (weights @ x) / weights.sum()
    total = cov(x, weights, center)
    mass, sums = moments(x, labels, weights, classes + 1)
    # The last class pools outside-shortlist labels. It contributes to the total
    # covariance, but has no row in the exported vocabulary.
    counts = mass[:classes, None]
    means = (sums[:classes] - counts * center) / (counts + 8)
    chol = torch.linalg.cholesky(stabilized(total))
    between = (
        torch.linalg.solve_triangular(chol, means.T, upper=False) * counts.sqrt().T
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7351)
        u, _, _ = torch.svd_lowrank(between, q=rank + 16, niter=4)
        torch.manual_seed(7351)
        pca, _, _ = torch.svd_lowrank(total, q=rank + 16, niter=4)
    fisher = torch.linalg.solve_triangular(chol.T, u[:, :rank], upper=True)
    return {
        "fisher": fisher.bfloat16().contiguous(),
        "pca": pca[:, :rank].bfloat16().contiguous(),
    }


def discriminant(z, labels, weights, classes):
    mass, sums = moments(z, labels, weights, classes + 1)
    center = sums.sum(0) / mass.sum()
    means = sums / mass.clamp_min(1.0e-12)[:, None]
    # Remove the observed class means for the shared within-class covariance.
    residual = z - means[labels]
    within = stabilized(cov(residual, weights, torch.zeros_like(center)))
    delta = (sums[:classes] - mass[:classes, None] * center) / (
        mass[:classes, None] + 8
    )
    w = torch.linalg.solve(within, delta.T).T.contiguous()
    priors = ((mass[:classes] + 0.5) / (mass.sum() + 0.5 * (classes + 1))).log()
    bias = priors - (delta * w).sum(1) * 0.5 - w @ center
    if not torch.isfinite(w).all() or not torch.isfinite(bias).all():
        raise ValueError("nonfinite fitted readout")
    return {"rows": w.bfloat16(), "bias": bias}, priors


def combine(parent, fitted, amount):
    return {
        "rows": torch.lerp(
            parent["rows"].float(), fitted["rows"].float(), amount
        ).bfloat16(),
        "bias": torch.lerp(parent["bias"], fitted["bias"], amount),
    }


def count_by_group(groups, margin, old, wide, *, all_anchors=False):
    # Count actual visited proposals after draft hits advance the verifier cursor.
    totals = {
        key: {"eligible": 0, "proposed": 0, "accepted": 0, "proposed_added_id": 0}
        for key in ("existing", "added", "absent")
    }
    for cap, trace in groups:
        pos = 0
        while pos < len(trace):
            gold, copy, pred, gap = trace[pos]
            can = pos + 2 < cap
            admit = can and (copy is not None or gap >= margin)
            hit = (
                admit
                and gold not in EOS
                and gold == (copy if copy is not None else pred)
            )
            if can and copy is None and gold not in EOS:
                key = (
                    "existing" if gold in old else "added" if gold in wide else "absent"
                )
                totals[key]["eligible"] += 1
                totals[key]["proposed"] += int(admit)
                totals[key]["proposed_added_id"] += int(
                    admit and pred in wide and pred not in old
                )
                totals[key]["accepted"] += int(hit)
            pos += 1 if all_anchors else 1 + int(hit)
    return totals


def metrics(panel, enc, head, ids, old):
    groups = traces(panel, enc, head, ids)
    wide = set(ids.tolist())
    results = {}
    shared_ranks = diagnose(groups, ids, old)["by_vocabulary"]
    for margin in MARGINS:
        row = replay(groups, margin)
        row["same_anchor_ranks"] = shared_ranks
        row["estimated_ms"] = row["target_ms"] + 0.4 * row["drafted"]
        row["by_gold"] = count_by_group(groups, margin, old, wide)
        row["all_anchors"] = count_by_group(groups, margin, old, wide, all_anchors=True)
        results[str(margin)] = row
    return results


def select_margin(panels, baseline):
    def objective(m):
        return sum(
            row[m]["estimated_ms"] / baseline[key]["2"]["estimated_ms"]
            for key, row in panels.items()
        ) / len(panels)

    chosen = min(panels["chat"], key=lambda m: (objective(m), float(m)))
    return {
        "margin": float(chosen),
        "relative_cost": objective(chosen),
        "panels": {k: v[chosen] for k, v in panels.items()},
    }


def run(plan, rows, original, extra, study, trained, bundle, output):
    if output.exists():
        raise FileExistsError(output)
    source = trained / "models/chat1024-wide-7351"
    for file, expected in [
        (
            source / "token_fit.safetensors",
            "bd9fbfc1bc458422ed3ef0db408971c187ab14ed7e79a5bb68a40c1270fc3882",
        ),
        (
            source / "readout.safetensors",
            "9e3e3e60d0e0139b0018621b8248e66ac2f4fe47c63e8defc2cb2398819cf5d9",
        ),
        (
            source / "ids.json",
            "b611728e077f606dc8cc8bf25453fa1717dea4e053623f1451040d2783f8a736",
        ),
        (bundle / "ids.json", SHORT_IDS),
    ]:
        if digest(file) != expected:
            raise ValueError(f"unexpected release artifact {file}")
    old = splits(original, extra, study)
    req = chunks(plan)
    torch.set_num_threads(4)
    chat = dataset(
        [(rows / k, "features", req[k]) for k in req if k.startswith("train-")]
    )
    prior = dataset([old[k] for k in ("mixed-train", "extra-train", "code-train")])
    x = torch.cat([chat["x"], prior["x"]])
    y = torch.cat([chat["gold"], prior["gold"]])
    weights = balanced_weights(len(chat["gold"]), len(prior["gold"]))
    chat_count = len(chat["gold"])
    del chat, prior
    ids = torch.tensor(json.loads((source / "ids.json").read_bytes()))
    released = set(json.loads((bundle / "ids.json").read_bytes()))
    lookup = torch.full((248077,), len(ids))
    lookup[ids] = torch.arange(len(ids))
    labels = lookup[y]
    parent = load_file(source / "token_fit.safetensors")["encoder"]
    parent_head = load_file(source / "readout.safetensors")
    panels = {
        "chat": dataset([(rows / "val", "features", req["val"])]),
        "code": dataset([old["code-validation"]]),
        "mixed": dataset([old["mixed-validation"]]),
    }
    projections = subspaces(x, labels, weights, len(ids), RANK)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        dest = Path(tmp) / "models"
        dest.mkdir()
        report = {}

        def evaluate(name, enc, head):
            save_file({"encoder": enc, **head}, str(dest / (name + ".safetensors")))
            report[name] = {
                p: metrics(v, enc, head, ids, released) for p, v in panels.items()
            }
            print(name, flush=True)

        evaluate("parent", parent, parent_head)
        z = x @ parent.float()
        head, priors = discriminant(z, labels, weights, len(ids))
        # Break feature/label alignment while preserving class counts in each source.
        g = torch.Generator().manual_seed(7352)
        perm = torch.cat(
            [
                torch.randperm(chat_count, generator=g),
                chat_count + torch.randperm(len(x) - chat_count, generator=g),
            ]
        )
        shuffled, _ = discriminant(z, labels[perm], weights, len(ids))
        mean_z = weights @ z / weights.sum()
        for part in (0.25, 0.5, 1.0):
            evaluate(f"frozen-{part}", parent, combine(parent_head, head, part))
            evaluate(f"shuffled-{part}", parent, combine(parent_head, shuffled, part))
            # Same learned intercept and parent scale as the blend; replace the
            # discriminant's contextual term with its training-population mean.
            avg = head["bias"] + head["rows"].float() @ mean_z
            intercept = {"rows": torch.zeros_like(head["rows"]), "bias": avg}
            evaluate(f"intercept-{part}", parent, combine(parent_head, intercept, part))
        evaluate(
            "prior-only",
            parent,
            {"rows": torch.zeros_like(head["rows"]), "bias": priors},
        )
        for name, enc in projections.items():
            head, _ = discriminant(x @ enc.float(), labels, weights, len(ids))
            evaluate(name, enc, head)
        selection = {k: select_margin(v, report["parent"]) for k, v in report.items()}
        write(
            dest / "validation.json",
            {
                "source": digest(source / "token_fit.safetensors"),
                "total": len(x),
                "selection": selection,
                "metrics": report,
            },
        )
        dest.rename(output)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in (
        "plan",
        "rows",
        "original",
        "extra",
        "study",
        "trained",
        "bundle",
        "output",
    ):
        p.add_argument("--" + key, type=Path, required=True)
    run(**vars(p.parse_args()))
