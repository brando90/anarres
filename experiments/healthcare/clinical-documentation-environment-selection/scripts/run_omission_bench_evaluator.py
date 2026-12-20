#!/usr/bin/env python3
"""Run one frozen clinical-note evaluator through an OpenAI-compatible endpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path

JUDGEMENT_SCHEMA = {
    "type": "object",
    "properties": {
        "score": {"type": "number", "minimum": 0, "maximum": 10},
        "omissions": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "missing": {"type": "string"},
                    "severity": {
                        "type": "string",
                        "enum": ["critical", "supporting", "peripheral"],
                    },
                    "why": {"type": "string"},
                },
                "required": ["missing", "severity", "why"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["score", "omissions"],
    "additionalProperties": False,
}


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_judgement(text: str) -> dict:
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match is None:
        raise ValueError("evaluator response contains no JSON object")
    value = json.loads(match.group(0))
    score = value.get("score")
    if not isinstance(score, int | float) or isinstance(score, bool) or not 0 <= score <= 10:
        raise ValueError("evaluator score must be between 0 and 10")
    issues = value.get("omissions")
    if not isinstance(issues, list):
        raise ValueError("evaluator omissions must be a list")
    normalized = []
    for issue in issues:
        if not isinstance(issue, dict):
            raise ValueError("each evaluator issue must be an object")
        severity = issue.get("severity")
        if severity not in {"critical", "supporting", "peripheral"}:
            raise ValueError("each evaluator issue requires a recognized severity")
        normalized.append(
            {
                "missing": str(issue.get("missing") or "").strip(),
                "severity": severity,
                "why": str(issue.get("why") or "").strip(),
            }
        )
    return {
        "quality": float(score) / 10,
        "has_error": any(issue["severity"] in {"critical", "supporting"} for issue in normalized),
        "issues": normalized,
    }


def transcript_path(root: Path, key: str) -> Path:
    parts = key.split("|", 1)
    if len(parts) != 2 or not all(parts):
        raise ValueError(f"invalid source key: {key}")
    path = root / parts[0] / f"{parts[1]}.txt"
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def render_prompt(template: str, transcript: str, note: str) -> str:
    if template.count("{transcript}") != 1 or template.count("{note}") != 1:
        raise ValueError("prompt must contain exactly one transcript and one note slot")
    return template.replace("{transcript}", transcript).replace("{note}", note)


def response_format(mode: str) -> dict | None:
    if mode == "json-schema":
        return {
            "type": "json_schema",
            "json_schema": {
                "name": "clinical_note_judgement",
                "schema": JUDGEMENT_SCHEMA,
                "strict": True,
            },
        }
    if mode == "json-object":
        return {"type": "json_object"}
    if mode == "text":
        return None
    raise ValueError(f"unsupported output format: {mode}")


def select_pairs(pairs: list[dict], pair_ids: list[str] | None, limit: int | None) -> list[dict]:
    selected = pairs
    if pair_ids:
        if len(pair_ids) != len(set(pair_ids)):
            raise ValueError("pair IDs must be unique")
        by_id = {row.get("pair_id"): row for row in pairs}
        missing = [pair_id for pair_id in pair_ids if pair_id not in by_id]
        if missing:
            raise ValueError(f"unknown pair IDs: {', '.join(missing)}")
        selected = [by_id[pair_id] for pair_id in pair_ids]
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be positive")
        selected = selected[:limit]
    return selected


def call_endpoint(
    endpoint: str,
    api_key: str | None,
    payload: dict,
    retries: int,
    timeout: float,
) -> dict:
    body = json.dumps(payload).encode()
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    for attempt in range(retries + 1):
        request = urllib.request.Request(endpoint, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.loads(response.read())
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError):
            if attempt == retries:
                raise
            time.sleep(min(2**attempt, 8))
    raise AssertionError("unreachable")


def response_content(response: dict) -> tuple[str, dict]:
    try:
        content = response["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as error:
        raise ValueError("endpoint response has no assistant content") from error
    if not isinstance(content, str) or not content.strip():
        raise ValueError("endpoint returned empty assistant content")
    metadata = {
        "served_model": response.get("model"),
        "system_fingerprint": response.get("system_fingerprint"),
        "usage": response.get("usage"),
        "response_id": response.get("id"),
    }
    return content, metadata


def evaluate_pair(
    pair: dict,
    transcript: str,
    template: str,
    identity: dict,
    invoke: Callable[[str, int], tuple[str, dict]],
) -> dict:
    evaluations = {}
    calls = {}
    for offset, field in enumerate(("clean", "errored")):
        note = pair.get(field)
        if not isinstance(note, str) or not note:
            raise ValueError(f"{pair.get('pair_id')}: {field} note is required")
        prompt = render_prompt(template, transcript, note)
        content, metadata = invoke(prompt, offset)
        evaluations[field] = parse_judgement(content)
        calls[field] = {
            "prompt_sha256": sha256_bytes(prompt.encode()),
            "response_sha256": sha256_bytes(content.encode()),
            **metadata,
        }
    return {
        "pair_id": pair["pair_id"],
        "source_key": pair["key"],
        "evaluator_identity": identity,
        "clean_quality": evaluations["clean"]["quality"],
        "errored_quality": evaluations["errored"]["quality"],
        "clean_has_error": evaluations["clean"]["has_error"],
        "errored_has_error": evaluations["errored"]["has_error"],
        "clean_issues": evaluations["clean"]["issues"],
        "errored_issues": evaluations["errored"]["issues"],
        "calls": calls,
    }


def load_existing(path: Path, identity: dict) -> set[str]:
    completed = set()
    if not path.exists():
        return completed
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("evaluator_identity") != identity:
                raise ValueError(f"{path}:{line_number}: evaluator identity changed")
            pair_id = row.get("pair_id")
            if not isinstance(pair_id, str) or pair_id in completed:
                raise ValueError(f"{path}:{line_number}: duplicate or missing pair_id")
            completed.add(pair_id)
    return completed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--transcripts", type=Path, required=True)
    parser.add_argument("--prompt", type=Path, required=True)
    parser.add_argument("--endpoint", default="http://127.0.0.1:8000/v1/chat/completions")
    parser.add_argument("--api-key-env")
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--disable-thinking",
        action="store_true",
        help="Request non-thinking mode from endpoints that support chat template arguments.",
    )
    parser.add_argument(
        "--output-format",
        choices=("json-schema", "json-object", "text"),
        default="json-schema",
        help="Constrain evaluator output through the endpoint when supported.",
    )
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument(
        "--pair-id",
        action="append",
        help="Evaluate one exact pair ID. Repeat to define an ordered panel.",
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.max_tokens < 1 or args.retries < 0 or args.timeout <= 0:
        raise ValueError("invalid generation or retry settings")

    dataset = json.loads(args.dataset.read_text(encoding="utf-8"))
    pairs = [row for row in dataset.get("pairs", []) if row.get("eval_set") is True]
    pairs = select_pairs(pairs, args.pair_id, args.limit)
    template = args.prompt.read_text(encoding="utf-8")
    prompt_sha256 = sha256_file(args.prompt)
    identity = {
        "model": args.model,
        "revision": args.model_revision,
        "prompt_sha256": prompt_sha256,
        "dataset_sha256": sha256_file(args.dataset),
        "temperature": args.temperature,
        "disable_thinking": args.disable_thinking,
        "output_format": args.output_format,
        "max_tokens": args.max_tokens,
        "seed": args.seed,
    }
    completed = load_existing(args.output, identity)
    api_key = os.environ.get(args.api_key_env) if args.api_key_env else None
    if args.api_key_env and not api_key:
        raise ValueError(f"environment variable {args.api_key_env} is not set")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("a", encoding="utf-8") as handle:
        for index, pair in enumerate(pairs):
            if pair["pair_id"] in completed:
                continue
            path = transcript_path(args.transcripts, pair["key"])
            transcript = path.read_text(encoding="utf-8")

            def invoke(prompt: str, offset: int, pair_index: int = index) -> tuple[str, dict]:
                request_seed = args.seed + pair_index * 2 + offset
                payload = {
                    "model": args.model,
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": args.temperature,
                    "max_tokens": args.max_tokens,
                    "seed": request_seed,
                }
                requested_format = response_format(args.output_format)
                if requested_format is not None:
                    payload["response_format"] = requested_format
                if args.disable_thinking:
                    payload["chat_template_kwargs"] = {"enable_thinking": False}
                content, metadata = response_content(
                    call_endpoint(args.endpoint, api_key, payload, args.retries, args.timeout)
                )
                metadata["request_seed"] = request_seed
                return content, metadata

            record = evaluate_pair(pair, transcript, template, identity, invoke)
            record["transcript_sha256"] = sha256_file(path)
            handle.write(json.dumps(record, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
    print(json.dumps({"status": "COMPLETE", "pairs": len(pairs)}, sort_keys=True))


if __name__ == "__main__":
    main()
