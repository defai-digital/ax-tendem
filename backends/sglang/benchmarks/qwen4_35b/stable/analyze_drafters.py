"""Compare the independent Tendem and public draft launches with the same target."""

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paired.analyze import estimate, totals


def throughput_factors(pairs):
    """Split HTTP throughput into tokens/verification and HTTP ns/verification."""
    a, b = zip(*pairs, strict=True)
    n1, ns1, v1 = totals(a)
    n0, ns0, v0 = totals(b)
    factors = {
        "paired_observations": len(pairs),
        "tokens_per_verification_ratio": (n1 / v1) / (n0 / v0),
        "http_ns_per_verification_ratio": (ns1 / v1) / (ns0 / v0),
        "throughput_ratio": (n1 / ns1) / (n0 / ns0),
    }
    if all("e2e_latency" in r["meta"] for pair in pairs for r in pair):
        # SGLang reports request creation through finish in seconds.
        for pair in pairs:
            for row in pair:
                latency = row["meta"]["e2e_latency"]
                if not math.isfinite(latency) or latency <= 0:
                    raise ValueError("invalid server request latency")
        server1, server0 = (
            sum(r["meta"]["e2e_latency"] for r in arm) for arm in (a, b)
        )
        factors["server_elapsed_per_verification_ratio"] = (server1 / v1) / (
            server0 / v0
        )
    return factors


def diagnose(cases, candidate, reference):
    by_domain = defaultdict(list)
    matched = []
    all_pairs = []
    per_request = []
    for (domain, request_id), arms in sorted(cases.items()):
        _, ns1, v1 = totals(arms[candidate])
        _, ns0, v0 = totals(arms[reference])
        repeats = len(arms[candidate])
        per_request.append(
            {
                "domain": domain,
                "id": request_id,
                "mean_extra_http_ms": (ns1 - ns0) / repeats / 1e6,
                "mean_extra_verifications": (v1 - v0) / repeats,
            }
        )
        for a, b in zip(arms[candidate], arms[reference], strict=True):
            pair = (a, b)
            all_pairs.append(pair)
            by_domain[domain].append(pair)
            if (
                a["token_ids"] == b["token_ids"]
                and a["meta"]["spec_verify_ct"] == b["meta"]["spec_verify_ct"]
            ):
                matched.append(pair)
    return {
        "all": throughput_factors(all_pairs),
        "by_domain": {k: throughput_factors(v) for k, v in by_domain.items()},
        "largest_http_increases": sorted(
            (r for r in per_request if r["mean_extra_http_ms"] > 0),
            key=lambda r: -r["mean_extra_http_ms"],
        )[:3],
        "same_output_and_round_count": throughput_factors(matched) if matched else None,
    }


def tokens_after_stop(row):
    """SGLang stores the one-based length through the first ignored stop."""
    finish = row["meta"].get("finish_reason")
    if not isinstance(finish, dict) or "ignored_stop" not in finish:
        return None
    marker = finish["ignored_stop"]
    if marker is None:
        return 0
    position = marker.get("position") if isinstance(marker, dict) else None
    length = len(row["token_ids"])
    if type(position) is not int or not 1 <= position <= length:
        raise ValueError("invalid ignored stop position")
    return length - position


def fixed_length_stops(cases, candidate, reference):
    """Describe entire fixed-length requests grouped by observed stop behavior."""
    grouped = defaultdict(lambda: defaultdict(list))
    for (domain, _), arms in cases.items():
        for a, b in zip(arms[candidate], arms[reference], strict=True):
            after = (tokens_after_stop(a), tokens_after_stop(b))
            if None in after:
                status = "unknown"
            elif all(after):
                status = "both"
            elif any(after):
                status = candidate if after[0] else reference
            else:
                status = "neither"
            for group in ("all", domain):
                grouped[group][status].append((a, b))
    results = {}
    for group, strata in grouped.items():
        results[group] = {}
        for status, pairs in strata.items():
            stats = {"paired_observations": len(pairs)}
            for lane, rows in zip(
                (candidate, reference), zip(*pairs, strict=True), strict=True
            ):
                n, ns, rounds = totals(rows)
                suffixes = [tokens_after_stop(r) for r in rows]
                stats[lane] = {
                    "tokens": n,
                    "http_ns": ns,
                    "verifications": rounds,
                    "tokens_after_first_ignored_stop": sum(suffixes)
                    if None not in suffixes
                    else None,
                }
            results[group][status] = stats
    return results


def fixed_length_routing(confirmation, holdout, candidate, reference):
    """Fit one arm per domain on confirmation and apply it to fixed-length holdout."""

    def elapsed(arms, lane):
        return sum(r["ns"] for r in arms[lane])

    domain_times = defaultdict(lambda: [0, 0])
    for (domain, _), arms in confirmation.items():
        for i, lane in enumerate((candidate, reference)):
            domain_times[domain][i] += elapsed(arms, lane)
    policy = {
        domain: candidate if a < b else reference
        for domain, (a, b) in domain_times.items()
    }
    public_ns = selected_ns = oracle_ns = 0
    for (domain, _), arms in holdout.items():
        ref = elapsed(arms, reference)
        public_ns += ref
        selected_ns += elapsed(arms, policy.get(domain, reference))
        oracle_ns += min(ref, elapsed(arms, candidate))
    return {
        "confirmation_choices": policy,
        "holdout_prompts": len(holdout),
        "holdout_throughput_gain_percent": 100 * (public_ns / selected_ns - 1),
        "holdout_hindsight_gain_percent": 100 * (public_ns / oracle_ns - 1),
    }


def analyze(directory, plans, direct_dir=None, variant="weightonly", breakdown=False):
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
    expected_cases = {
        (p.stem, c["domain"], c["id"])
        for p in plans
        for c in json.loads(p.read_text())["cases"]
    }
    variants = {"nominees": ("512", "1024"), "projection": ("fused", "original")}
    candidate, reference = variants.get(variant, ("ranked", "stock"))
    lanes = (candidate, reference)
    for index, lane in enumerate((candidate, reference, reference, candidate)):
        label = (
            f"ranked-{index}-{lane}"
            if variant in variants
            else f"{lane}-{index}-{variant}"
        )
        expected = {
            (*case, mode) for case in expected_cases for mode in ("natural", "fixed64")
        }
        for r in json.loads((directory / f"{label}.json").read_text()):
            expected.remove((r["panel"], r["domain"], r["id"], r["mode"]))
            if (
                r["arm"] != lane
                or r["ns"] <= 0
                or r["meta"]["spec_verify_ct"] <= 0
                or not r["token_ids"]
                or len(r["token_ids"]) != r["meta"]["completion_tokens"]
                or (r["mode"] == "fixed64" and len(r["token_ids"]) != 64)
            ):
                raise ValueError("invalid measured request")
            groups[r["panel"], r["mode"]][r["domain"], r["id"]][lane].append(r)
        if expected:
            raise ValueError("incomplete draft launch")
    direct = {}
    if direct_dir:
        for rep in range(2):
            expected = {
                (*case, mode)
                for case in expected_cases
                for mode in ("natural", "fixed64")
            }
            for r in json.loads((direct_dir / f"direct-{rep}-stable.json").read_text()):
                key = (r["panel"], r["domain"], r["id"], r["mode"])
                if (
                    key not in expected
                    or r["rep"] != rep
                    or r["arm"] != "direct"
                    or r["ns"] <= 0
                    or not r["token_ids"]
                    or len(r["token_ids"]) != r["meta"]["completion_tokens"]
                    or (r["mode"] == "fixed64" and len(r["token_ids"]) != 64)
                ):
                    raise ValueError("invalid direct control")
                expected.remove(key)
                direct[(rep, *key)] = r["token_ids"]
            if expected:
                raise ValueError("incomplete direct control")
    report = {}
    for (p, m), cases in groups.items():
        summary = estimate(cases, candidate, reference, 42)
        metrics = {}
        for lane in lanes:
            rows = [c for v in cases.values() for c in v[lane]]
            n, ns, rounds = totals(rows)
            metrics[lane] = {
                "tokens": n,
                "tps": n * 1e9 / ns,
                "rounds": rounds,
                "tokens_per_round": n / rounds,
                "equal_streams_across_launches": sum(
                    g[lane][0]["token_ids"] == g[lane][1]["token_ids"]
                    for g in cases.values()
                ),
            }
            if direct:
                metrics[lane]["exact_direct_matches"] = sum(
                    c["token_ids"] == direct[rep, p, domain, idx, m]
                    for (domain, idx), val in cases.items()
                    for rep, c in enumerate(val[lane])
                )
                metrics[lane]["requests"] = len(rows)
        if variant in variants:
            pairs = [
                pair
                for group in cases.values()
                for pair in zip(group[candidate], group[reference], strict=True)
            ]
            summary["paired_requests"] = len(pairs)
            summary["same_output"] = sum(
                a["token_ids"] == b["token_ids"] for a, b in pairs
            )
            summary["same_verify_count"] = sum(
                a["meta"]["spec_verify_ct"] == b["meta"]["spec_verify_ct"]
                for a, b in pairs
            )
        summary["metrics"] = metrics
        if breakdown:
            summary["throughput_factors"] = diagnose(cases, candidate, reference)
            if m == "fixed64":
                summary["continued_after_stop"] = fixed_length_stops(
                    cases, candidate, reference
                )
        per_launch = []
        for rep in range(2):
            rates = []
            for lane in lanes:
                count, ns, _ = totals([g[lane][rep] for g in cases.values()])
                rates.append(count / ns)
            per_launch.append(100 * (rates[0] / rates[1] - 1))
        summary["gain_by_launch_pair_percent"] = per_launch
        report.setdefault(p, {})[m] = summary
    if breakdown and variant == "combined":
        confirmation, holdout = "ranked-head-confirmation", "ranked-head-holdout"
        if (confirmation, "fixed64") in groups and (holdout, "fixed64") in groups:
            report[holdout]["fixed64"]["domain_routing"] = fixed_length_routing(
                groups[confirmation, "fixed64"],
                groups[holdout, "fixed64"],
                candidate,
                reference,
            )
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("directory", type=Path)
    cli.add_argument("plans", type=Path, nargs=2)
    cli.add_argument("--stable-direct", type=Path)
    cli.add_argument(
        "--breakdown",
        action="store_true",
        help="split throughput by domain and verification count",
    )
    cli.add_argument(
        "--variant",
        choices=("bf16", "weightonly", "fp8", "combined", "nominees", "projection"),
        default="weightonly",
    )
    args = cli.parse_args()
    print(
        json.dumps(
            analyze(
                args.directory,
                args.plans,
                args.stable_direct,
                args.variant,
                args.breakdown,
            ),
            indent=2,
        )
    )
