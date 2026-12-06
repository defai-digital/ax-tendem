"""Render one native Qwen tool request for the buffered --try-tool-suffix route."""

import argparse
import json
import sys
from pathlib import Path

from native_tool_candidates import fragment_ids


def render(tokenizer, messages, tools, cap, *, context_limit=512):
    if not isinstance(messages, list) or not messages or not isinstance(tools, list):
        raise ValueError("expected messages and a list of function schemas")
    if type(cap) is not int or not 1 <= cap <= 128:
        raise ValueError("expected 1 to 128 output tokens")
    if type(context_limit) is not int or context_limit not in (512, 2048):
        raise ValueError("expected a 512- or 2048-token text build")
    ids = tokenizer.apply_chat_template(
        messages,
        tools=tools,
        tokenize=True,
        enable_thinking=False,
        add_generation_prompt=True,
        return_dict=False,
    )
    if not ids or len(ids) + cap > context_limit:
        raise ValueError(
            f"this text-only serving build supports {context_limit} total tokens"
        )
    if any(
        type(i) is not int
        or not 0 <= i <= 248076
        or i in (248053, 248054, 248056, 248057)
        for i in ids
    ):
        raise ValueError("expected text tokens without image or video placeholders")
    fragments = fragment_ids(tools, tokenizer)
    if (
        len(fragments) > 256
        or sum(map(len, fragments)) > 4096
        or any(not 1 <= len(f) <= 128 for f in fragments)
    ):
        raise ValueError("native tool fragments exceed runtime bounds")
    if any(
        type(i) is not int or not 0 <= i <= 248076 or i in (248044, 248046, 248057)
        for fragment in fragments
        for i in fragment
    ):
        raise ValueError("native tool fragment contains an invalid candidate ID")
    return {
        "token_ids": list(ids),
        "max_new_tokens": cap,
        "schema_fragments": fragments,
    }


if __name__ == "__main__":
    from transformers import AutoTokenizer

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--target", type=Path, required=True)
    p.add_argument("--context-limit", type=int, choices=(512, 2048), default=512)
    args = p.parse_args()
    payload = json.load(sys.stdin)
    tk = AutoTokenizer.from_pretrained(args.target, local_files_only=True)
    print(
        json.dumps(
            render(
                tk,
                payload["messages"],
                payload["tools"],
                payload["max_new_tokens"],
                context_limit=args.context_limit,
            )
        )
    )
