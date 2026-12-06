"""Render one native Qwen tool request for the buffered --try-tool-suffix route."""

import argparse
import json
import sys
from pathlib import Path

from native_tool_candidates import fragment_ids


def render(tokenizer, messages, tools, cap):
    if not isinstance(messages, list) or not messages or not isinstance(tools, list):
        raise ValueError("expected messages and a list of function schemas")
    if type(cap) is not int or not 1 <= cap <= 128:
        raise ValueError("expected 1 to 128 output tokens")
    ids = tokenizer.apply_chat_template(
        messages,
        tools=tools,
        tokenize=True,
        enable_thinking=False,
        add_generation_prompt=True,
        return_dict=False,
    )
    if not ids or 248057 in ids or len(ids) + cap > 512:
        raise ValueError("this text-only serving route supports 512 total tokens")
    fragments = fragment_ids(tools, tokenizer)
    if (
        len(fragments) > 256
        or sum(map(len, fragments)) > 4096
        or any(not 1 <= len(f) <= 128 for f in fragments)
    ):
        raise ValueError("native tool fragments exceed runtime bounds")
    return {
        "token_ids": list(ids),
        "max_new_tokens": cap,
        "schema_fragments": fragments,
    }


if __name__ == "__main__":
    from transformers import AutoTokenizer

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target", type=Path, required=True)
    args = p.parse_args()
    payload = json.load(sys.stdin)
    tk = AutoTokenizer.from_pretrained(args.target, local_files_only=True)
    print(
        json.dumps(
            render(tk, payload["messages"], payload["tools"], payload["max_new_tokens"])
        )
    )
