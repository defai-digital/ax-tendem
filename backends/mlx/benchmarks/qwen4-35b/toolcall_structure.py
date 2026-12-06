"""Score complete ToolACE bracket calls and Qwen native tool blocks without execution."""

import argparse
import ast
import json
import re
from collections import Counter
from decimal import Decimal
from pathlib import Path

from compact_mtp import digest
from native_tool_panel import functions, native_requests
from suffix_student import INDEX
from toolcall_panel import CONFIRMATION, SOURCE, load_plan


def unique(pairs):
    obj = {}
    for k, v in pairs:
        if k in obj:
            raise ValueError("duplicate argument or object key")
        obj[k] = v
    return obj


def invalid_constant(_):
    raise ValueError("expected a finite JSON number")


JSON = json.JSONDecoder(
    object_pairs_hook=unique, parse_float=Decimal, parse_constant=invalid_constant
)
SINGLE = re.compile(r"'(?:[^'\\\n]|\\.)*'")
IDENT = r"[\w.-]+"
NATIVE_TAG = re.compile(r"</?(?:tool_call|function|parameter)(?:[=>]|$)")


class Cursor:
    def __init__(self, text):
        self.text = text
        self.i = 0

    def space(self):
        while self.i < len(self.text) and self.text[self.i].isspace():
            self.i += 1

    def take(self, literal):
        self.space()
        if not self.text.startswith(literal, self.i):
            return False
        self.i += len(literal)
        return True

    def expect(self, literal):
        if not self.take(literal):
            raise ValueError("incomplete or unexpected tool syntax")

    def name(self, pattern):
        self.space()
        match = re.compile(pattern).match(self.text, self.i)
        if not match:
            raise ValueError("expected a name")
        self.i = match.end()
        return match.group().rstrip()

    def value(self):
        self.space()
        match = SINGLE.match(self.text, self.i)
        if match:
            self.i = match.end()
            return ast.literal_eval(match.group())
        value, self.i = JSON.raw_decode(self.text, self.i)
        return value


def bracket(cursor, schemas):
    calls = []
    cursor.expect("[")
    if cursor.take("]"):
        return calls
    while True:
        name = cursor.name(r"[^()\[\],=<>\r\n]+")
        if name not in schemas:
            raise ValueError("undeclared function")
        cursor.expect("(")
        pairs = []
        if not cursor.take(")"):
            while True:
                key = cursor.name(IDENT)
                cursor.expect("=")
                pairs.append((key, cursor.value()))
                if cursor.take(")"):
                    break
                cursor.expect(",")
        calls.append((name, unique(pairs)))
        if cursor.take("]"):
            return calls
        cursor.expect(",")


TYPES = {
    "integer": (int,),
    "number": (int, Decimal),
    "object": (dict,),
    "array": (list,),
    "boolean": (bool,),
    "null": (type(None),),
    "string": (str,),
}


def check_value(value, spec):
    kind = spec.get("type")
    if isinstance(kind, list):
        kinds = [
            t for t in kind if isinstance(t, str) and type(value) in TYPES.get(t, ())
        ]
        if not kinds:
            raise ValueError("no declared type matches the argument")
        kind = kinds[0]
    if not isinstance(kind, str) or type(value) not in TYPES.get(kind, ()):
        raise ValueError("unexpected argument type")
    if "enum" in spec and not any(typed(value) == typed(x) for x in spec["enum"]):
        raise ValueError("unexpected enum value")
    if kind == "array" and "items" in spec:
        for x in value:
            check_value(x, spec["items"])
    if kind == "object":
        props = spec.get("properties", {})
        if set(spec.get("required", [])) - value.keys():
            raise ValueError("missing required argument")
        for key, v in value.items():
            if key not in props:
                raise ValueError("undeclared argument")
            check_value(v, props[key])


class AmbiguousNativeValue(ValueError):
    """Multiple allowed types have the same Qwen wire representation."""


def native_value(raw, spec):
    if NATIVE_TAG.search(raw):
        raise ValueError("unexpected nested tool tag")
    if len(raw) >= 2 and raw.startswith("\n") and raw.endswith("\n"):
        raw = raw[1:-1]
    kind = spec.get("type")
    if isinstance(kind, list) and "string" in kind:
        candidates = [raw]
        try:
            parsed = JSON.decode(raw.strip())
        except ValueError:
            pass
        else:
            if not isinstance(parsed, str):
                candidates.append(parsed)
        valid = []
        for candidate in candidates:
            try:
                check_value(candidate, spec)
            except ValueError:
                continue
            valid.append(candidate)
        if not valid:
            raise ValueError("invalid native union argument")
        if len(valid) > 1:
            raise AmbiguousNativeValue("ambiguous native union argument")
        return valid[0]
    if kind == "string":
        return raw
    return JSON.decode(raw.strip())


def native(cursor, schemas):
    calls = []
    while cursor.take("<tool_call>"):
        cursor.expect("<function=")
        name = cursor.name(r"[^<>\r\n]+")
        cursor.expect(">")
        if name not in schemas:
            raise ValueError("undeclared function")
        properties = schemas[name].get("properties", {})
        pairs = []
        while cursor.take("<parameter="):
            key = cursor.name(IDENT)
            cursor.expect(">")
            end = cursor.text.find("</parameter>", cursor.i)
            if end < 0 or key not in properties:
                raise ValueError("incomplete or undeclared parameter")
            pairs.append(
                (key, native_value(cursor.text[cursor.i : end], properties[key]))
            )
            cursor.i = end + len("</parameter>")
        cursor.expect("</function>")
        cursor.expect("</tool_call>")
        calls.append((name, unique(pairs)))
    if not calls:
        raise ValueError("missing native call")
    return calls


def parse(text, schemas, style):
    cursor = Cursor(text)
    result = {"bracket": bracket, "native": native}[style](cursor, schemas)
    cursor.space()
    if cursor.i != len(text):
        raise ValueError("trailing content")
    for name, args in result:
        check_value(args, schemas[name])
    return result


def typed(value):
    if isinstance(value, list):
        return ("list", tuple(map(typed, value)))
    if isinstance(value, dict):
        return ("object", tuple(sorted((k, typed(v)) for k, v in value.items())))
    if type(value) in (Decimal, int):
        return ("number", value)
    return (type(value).__name__, value)


def call_blocks(text):
    """Isolate the first native call after optional narrative for a secondary metric."""
    pos = text.find("<tool_call>")
    if pos < 0 or NATIVE_TAG.search(text[:pos]):
        return text
    return text[pos:]


def status(reference, response, schemas, style):
    def signature(calls):
        return [(name, typed(args)) for name, args in calls]

    try:
        expected = parse(reference, schemas, "bracket")
    except (ValueError, SyntaxError):
        return "unsupported_reference"
    try:
        actual = parse(response, schemas, style)
    except AmbiguousNativeValue:
        return "ambiguous_response"
    except (ValueError, SyntaxError):
        return "invalid_response"
    return "match" if signature(expected) == signature(actual) else "different_calls"


def score(source, confirmation, receipt, original, target, output):
    from transformers import AutoTokenizer

    if (
        digest(original)
        != "a30609712c76a240d57cf91747d788f401badb8760e90d95978784555314072e"
    ):
        raise ValueError("expected the v0.3.39 confirmation direct run")
    if digest(source) != SOURCE:
        raise ValueError("unexpected ToolACE source")
    items = json.loads(source.read_bytes())
    cases = load_plan(confirmation, CONFIRMATION)
    rows = json.loads(receipt.read_bytes())
    if rows["source"] != SOURCE or rows["template"] != digest(
        target / "chat_template.jinja"
    ):
        raise ValueError("unexpected capture provenance")
    tk = AutoTokenizer.from_pretrained(target, local_files_only=True)
    expected, skipped = native_requests(cases, items, tk)
    if (
        rows["target_index"] != INDEX
        or rows["ids"] != [r["id"] for r in expected]
        or rows["skipped"] != skipped
        or rows["requests"] != [r["request"] for r in expected]
    ):
        raise ValueError("confirmation requests or target differ")
    original_rows = json.loads(original.read_bytes())
    before = {c["id"]: row for c, row in zip(cases, original_rows, strict=True)}
    refs = {c["id"]: c for c in cases}
    results = []
    for id_str, ids in zip(rows["ids"], rows["output_ids"], strict=True):
        i = int(id_str)
        schemas = {
            f["function"]["name"]: f["function"]["parameters"]
            for f in functions(items[i])
        }
        text = tk.decode(ids, skip_special_tokens=False)
        old = tk.decode(before[i]["token_ids"], skip_special_tokens=False)
        results.append(
            {
                "id": i,
                "bracket": status(refs[i]["reference"], old, schemas, "bracket"),
                "native": status(refs[i]["reference"], text, schemas, "native"),
                "native_after_preamble": status(
                    refs[i]["reference"], call_blocks(text), schemas, "native"
                ),
                "native_at_cap": len(ids) == 64,
            }
        )
    counts = {
        k: dict(Counter(row[k] for row in results))
        for k in ("bracket", "native", "native_after_preamble")
    }
    output.write_text(
        json.dumps(
            {
                "receipt": digest(receipt),
                "original": digest(original),
                "counts": counts,
                "rows": results,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "confirmation", "receipt", "original", "target", "output"):
        p.add_argument("--" + k, type=Path, required=True)
    score(**vars(p.parse_args()))
