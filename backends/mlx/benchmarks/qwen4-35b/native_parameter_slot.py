"""Fit a Qwen4 tool drafter that transfers declared parameter positions across names."""

import argparse
import re
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

from compact_prepacked_study import archived
from native_pair import write
from native_tool_candidates import fragment_ids, simulate, transitions
from native_tool_panel import functions
from repository_edits import TOKENIZER
from suffix_precedence import RECEIPTS, SUFFIX
from suffix_student import digest
from toolcall_panel import SOURCE

TRAIN = "5e8d7a71cb1d7ef8678c83bbf92763c46472718daf5981726d519a4da83c6752"
POLICIES = ("disabled", "unanimous", "100", "80", "60")


def properties(tools):
    result = {}
    for tool in tools:
        fn = tool["function"]
        name = fn["name"]
        fields = list((fn["parameters"] or {}).get("properties", {}))
        # Duplicate declarations cannot identify a unique function.
        result[name] = fields if name not in result else None
    return result


def binding(text, fields):
    """Recover the active function and completed parameter headers from a verified prefix."""
    _, start, tail = text.rpartition("<tool_call>")
    if not start or not tail.startswith("\n<function="):
        return None
    name, end, body = tail[len("\n<function=") :].partition(">\n")
    if (
        not end
        or fields.get(name) is None
        or "</function>" in body
        or "</tool_call>" in body
    ):
        return None
    remaining = list(fields[name])
    used = []
    while body.startswith("<parameter="):
        key, end, value = body[len("<parameter=") :].partition(">\n")
        if not end:
            break
        if key not in remaining:
            return None
        used.append(remaining.index(key))
        remaining.remove(key)
        _, end, body = value.partition("\n</parameter>\n")
        if not end:
            return name, used, remaining, None
    return name, used, remaining, body


def fit(records):
    votes = [Counter(), Counter()]
    support = [0, 0]
    for tools, ids, tokenizer in records:
        fields = properties(tools)
        text = tokenizer.decode(ids, skip_special_tokens=False)
        local = [Counter(), Counter()]
        for match in re.finditer(r"(?m)^<parameter=[^<>\n]+>\n", text):
            # Read the new label at its verified boundary, before any later calls.
            prefix = text[: match.start()]
            state = binding(prefix, fields)
            key = match.group()[len("<parameter=") : -2]
            if state and state[3] == "" and key in state[2]:
                local[int(bool(state[1]))][state[2].index(key)] += 1
        for context, counts in enumerate(local):
            if counts:
                support[context] += 1
                for rank, n in counts.items():
                    votes[context][rank] += Fraction(n, counts.total())
    return votes, support


def header_prefixes(key, tokenizer):
    result = defaultdict(list)
    for lead in ("", "\n"):
        ids = tokenizer.encode(
            lead + "<parameter=" + key + ">\n", add_special_tokens=False
        )
        for n in range(1, len(ids)):
            part = tokenizer.decode(ids[:n], skip_special_tokens=False)
            partial = part.removeprefix(lead)
            if partial.startswith("<"):
                result[partial].append((ids[:n], ids[n]))
    return result


def candidates(state, ids, variants):
    if not state:
        return {}
    name, _, remaining, partial = state
    if not partial or not partial.startswith("<"):
        return {}
    result = {}
    for rank, key in enumerate(remaining):
        if not ("<parameter=" + key + ">\n").startswith(partial):
            continue
        # A matching string can have incompatible token boundaries in context.
        choices = {
            token
            for prefix, token in variants[name, key].get(partial, ())
            if ids[-len(prefix) :] == prefix
        }
        result[rank] = choices.pop() if len(choices) == 1 else None
    return result


def predict(policy, available, votes, support):
    if policy == "disabled" or not available:
        return None
    if policy == "unanimous":
        tokens = set(available.values())
        return tokens.pop() if len(tokens) == 1 else None
    if support < 2:
        return None
    mass = Counter()
    for rank, token in available.items():
        if token is not None:
            mass[token] += votes[rank]
    top = mass.most_common(2)
    if (
        top
        and top[0][1] > 0
        and (len(top) == 1 or top[0][1] > top[1][1])
        and 100 * top[0][1] >= int(policy) * support
    ):
        return top[0][0]
    return None


def evaluate(tools, tokenizer, req, ids, table, model, policies):
    cap, rows = transitions(req, ids, table, fragment_ids(tools, tokenizer))
    fields = properties(tools)
    variants = {
        (name, key): header_prefixes(key, tokenizer)
        for name, names in fields.items()
        for key in names or []
    }
    steps = {p: [] for p in policies}
    votes, support = model
    for pos, (base, width, schema, gold, copied) in enumerate(rows):
        if base is None and width >= 4:
            base = schema
        prefix = ids[: pos + 1]
        state = (
            binding(tokenizer.decode(prefix, skip_special_tokens=False), fields)
            if base is None
            else None
        )
        available = candidates(state, prefix, variants)
        context = int(bool(state and state[1]))
        for p in policies:
            token = predict(p, available, votes[context], support[context])
            steps[p].append((base, 1, token, gold, copied))
    return {p: simulate(cap, s, 1) for p, s in steps.items()}


def run(model, target, source, output):
    import json

    from transformers import AutoTokenizer

    if digest(source) != SOURCE or digest(target / "tokenizer.json") != TOKENIZER:
        raise ValueError("unexpected dataset or tokenizer")
    items = json.loads(source.read_bytes())
    tokenizer = AutoTokenizer.from_pretrained(target, local_files_only=True)
    table = {tuple(k): v for k, v in archived(model / "suffix.json", SUFFIX)["entries"]}
    train = archived(model / "train.json", TRAIN)
    fitted = fit(
        (functions(items[int(i)]), ids, tokenizer)
        for i, ids in zip(train["ids"], train["output_ids"], strict=True)
    )
    report = {}
    selected = "disabled"
    for split in ("validation", "test", "confirmation"):
        receipt = archived(model / (split + ".json"), RECEIPTS[split])
        policies = (
            POLICIES
            if split == "validation"
            else tuple(dict.fromkeys(("disabled", "unanimous", selected)))
        )
        totals = {p: Counter() for p in policies}
        for i, req, ids in zip(
            receipt["ids"], receipt["requests"], receipt["output_ids"], strict=True
        ):
            scores = evaluate(
                functions(items[int(i)]), tokenizer, req, ids, table, fitted, policies
            )
            for p, counts in scores.items():
                totals[p].update(counts)
        if split == "validation":
            selected = min(
                policies,
                key=lambda p: (
                    totals[p]["rounds"],
                    totals[p]["rejected"],
                    POLICIES.index(p),
                ),
            )
        report[split] = totals
    passed = all(
        report[s][selected]["rounds"] <= 0.99 * report[s]["disabled"]["rounds"]
        and report[s][selected]["extra"] > 0
        and report[s][selected]["extra_hit"] >= 0.8 * report[s][selected]["extra"]
        for s in ("test", "confirmation")
    )
    write(
        output,
        {
            "selected": selected,
            "passed": passed,
            "panels": report,
            "support": fitted[1],
            "rank_votes": [{k: str(v) for k, v in c.items()} for c in fitted[0]],
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("model", "target", "source", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    run(**vars(p.parse_args()))
