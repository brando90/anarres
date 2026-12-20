#!/usr/bin/env python3
"""Count exact prompt and supervised-training tokens with one frozen tokenizer."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def count_record(tokenizer, row: dict) -> dict:
    messages = row.get("messages")
    reference = row.get("reference")
    if not isinstance(messages, list) or not messages:
        raise ValueError("rendered record requires prompt messages")
    if not isinstance(reference, str) or not reference.strip():
        raise ValueError("rendered record requires a non-empty reference")
    prompt_tokens = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    training_tokens = tokenizer.apply_chat_template(
        [*messages, {"role": "assistant", "content": reference}],
        tokenize=True,
        add_generation_prompt=False,
        enable_thinking=False,
    )
    if len(training_tokens) < len(prompt_tokens):
        raise ValueError("training render is shorter than its prompt")
    return {
        "task_id": row["task_id"],
        "render_sha256": row["render_sha256"],
        "prompt_tokens": len(prompt_tokens),
        "completion_tokens": len(training_tokens) - len(prompt_tokens),
        "training_tokens": len(training_tokens),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rendered", type=Path, required=True)
    parser.add_argument("--tokenizer", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        from transformers import AutoTokenizer
    except ImportError as error:
        raise SystemExit(
            "transformers is required; run with a pinned environment that provides it"
        ) from error
    tokenizer_source = args.tokenizer
    tokenizer_revision = args.revision
    if args.local_files_only:
        from huggingface_hub import snapshot_download

        tokenizer_source = snapshot_download(
            repo_id=args.tokenizer,
            revision=args.revision,
            local_files_only=True,
        )
        tokenizer_revision = None
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_source,
        revision=tokenizer_revision,
        trust_remote_code=False,
        local_files_only=args.local_files_only,
    )
    identity = {"repository": args.tokenizer, "revision": args.revision}
    rows = []
    with args.rendered.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                raise ValueError(f"{args.rendered}:{line_number}: malformed JSON") from error
            rows.append({**count_record(tokenizer, row), "tokenizer_identity": identity})
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "tasks": len(rows),
                "training_tokens": sum(row["training_tokens"] for row in rows),
                "tokenizer": identity,
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
