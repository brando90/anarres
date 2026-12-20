#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Measure loop and wait behavior in Marin's pinned public AgentTrove sample.

The source sample and conversion boundary follow Marin issue 12264 at public
revision 7191758004. The parser below implements only the strict Terminus JSON
path used by this sample. OpenCode rows and unsupported records are excluded in
the same order as the pinned source audit.

The Terminus conversion and repetition definitions follow Marin at revision
7191758004. This standalone reproducer removes Marin's runtime dependencies but
does not change those scientific definitions.

Requires ``pyarrow`` and ``fsspec``. Network access is used only to read the 15
pinned Parquet row groups listed in ``GROUPS``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

DATASET_REVISION = "b395a4307a2bc9950a90dc899438f149e115fc60"
MARIN_REVISION = "7191758004"
URL = (
    "https://huggingface.co/datasets/open-thoughts/AgentTrove/resolve/"
    f"{DATASET_REVISION}/data/train-{{:05d}}-of-00038.parquet"
)
GROUPS = (
    (10, 32),
    (18, 68),
    (30, 21),
    (10, 21),
    (6, 12),
    (28, 4),
    (33, 80),
    (27, 36),
    (29, 35),
    (34, 10),
    (34, 2),
    (21, 17),
    (5, 30),
    (31, 14),
    (33, 85),
)
COLUMNS = (
    "conversations",
    "original_source",
    "original_teacher",
    "model",
    "model_provider",
    "task",
    "episode",
    "run_id",
    "trial_name",
    "path",
    "result",
    "__index_level_0__",
)
EXCLUDED_SOURCES = frozenset(
    {"freelancer", "Inferred Bugs", "MagiCoder Evol Instruct", "exp_rpt", "exp_rle", "unknown"}
)
EXCLUDED_TEACHER_MARKERS = ("gpt", "openai", "claude", "anthropic", "gemini")
ALLOWED_TEACHER_MARKER = "gpt-oss"
INLINE_TOOL_CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
TOOL_WRAPPER = re.compile(r"</?tool_(?:call|response)(?:[: >])", re.IGNORECASE)
PART = "\x1e"
REVIEW_SEED = "anarres-mochi-loop-review-v1"
REVIEW_EXCERPT_LIMIT = 2400


def _excluded_teacher(row: dict[str, Any]) -> bool:
    values = [
        (row.get(key) or "").lower() for key in ("model", "model_provider", "original_teacher")
    ]
    if any(ALLOWED_TEACHER_MARKER in value for value in values):
        return False
    return any(marker in value for value in values for marker in EXCLUDED_TEACHER_MARKERS)


def _command_payload_and_prefix(content: str) -> tuple[dict[str, Any], str] | None:
    decoder = json.JSONDecoder()
    if content.lstrip().startswith("<think>"):
        stripped = content.strip()
        if stripped.endswith("</think>"):
            wrapped = stripped[len("<think>") : -len("</think>")].strip()
            try:
                payload = decoder.decode(wrapped)
            except json.JSONDecodeError:
                pass
            else:
                if isinstance(payload, dict) and isinstance(payload.get("commands"), list):
                    return payload, ""
    depth = 0
    index = 0
    while index < len(content):
        if content.startswith("<think>", index):
            depth += 1
            index += len("<think>")
            continue
        if depth and content.startswith("</think>", index):
            depth -= 1
            index += len("</think>")
            continue
        if depth or content[index] != "{":
            index += 1
            continue
        try:
            payload, _ = decoder.raw_decode(content[index:].rstrip())
        except json.JSONDecodeError:
            index += 1
            continue
        if isinstance(payload, dict) and isinstance(payload.get("commands"), list):
            return payload, content[:index].strip()
        index += 1
    return None


def _convert(conversations: list[dict[str, Any]]) -> list[dict[str, Any]] | None:
    messages: list[dict[str, Any]] = []
    pending_observation = False
    for message in conversations:
        role = message.get("role")
        content = message.get("content")
        if not isinstance(content, str):
            return None
        if role == "user":
            if not content.strip() or (pending_observation and TOOL_WRAPPER.search(content)):
                return None
            messages.append({"role": "user", "content": content})
            pending_observation = False
        elif role == "assistant":
            parsed = _command_payload_and_prefix(content)
            if parsed is None:
                return None
            payload, prefix = parsed
            response: dict[str, Any] = {
                "role": "assistant",
                "content": json.dumps(payload, ensure_ascii=False),
            }
            if prefix.startswith("<think>"):
                reasoning, separator, _ = prefix.removeprefix("<think>").partition("</think>")
                if (
                    not separator
                    or not reasoning.strip()
                    or prefix.count("<think>") != 1
                    or prefix.count("</think>") != 1
                ):
                    return None
                response["reasoning_content"] = reasoning.strip()
            messages.append(response)
            pending_observation = bool(payload["commands"]) or not payload.get("task_complete")
        else:
            messages.append(dict(message))
    if not messages or messages[-1].get("role") != "assistant":
        return None
    merged: list[dict[str, Any]] = []
    for message in messages:
        if merged and message.get("role") == "user" and merged[-1].get("role") == "user":
            merged[-1]["content"] = (
                f"{merged[-1].get('content') or ''}\n\n{message.get('content') or ''}".strip()
            )
        else:
            merged.append(dict(message))
    return merged


def _commands(message: dict[str, Any]) -> tuple[str, ...] | None:
    try:
        payload = json.loads(message.get("content") or "")
    except (TypeError, json.JSONDecodeError):
        return None
    commands = payload.get("commands") if isinstance(payload, dict) else None
    if not isinstance(commands, list):
        return None
    values = []
    for command in commands:
        if not isinstance(command, dict) or not isinstance(command.get("keystrokes", ""), str):
            return None
        values.append(command.get("keystrokes", ""))
    return tuple(values)


def _normalize(text: str) -> str:
    return " ".join(text.split())


def _action(message: dict[str, Any]) -> str:
    commands = _commands(message)
    if commands is not None:
        return f"terminus{PART}{PART.join(_normalize(value) for value in commands)}"
    return f"text{PART}{_normalize(message.get('content') or '')}"


def _observation(messages: list[dict[str, Any]]) -> str:
    return PART.join(
        f"{message.get('role', '')}{PART}{message.get('content') or ''}" for message in messages
    )


def _turns(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result = []
    for index, message in enumerate(messages):
        if message.get("role") != "assistant":
            continue
        stop = next(
            (
                cursor
                for cursor in range(index + 1, len(messages))
                if messages[cursor].get("role") == "assistant"
            ),
            len(messages),
        )
        commands = _commands(message)
        result.append(
            {
                "action": _action(message),
                "observation": _observation(messages[index + 1 : stop]),
                "empty": commands == (),
                "explicit_wait": bool(commands) and all(command == "" for command in commands),
                "text": message.get("content") or "",
            }
        )
    return result


def _longest(flags: list[bool]) -> int:
    return _longest_span(flags)[1]


def _longest_span(flags: list[bool]) -> tuple[int, int]:
    best_start = start = 0
    best = current = 0
    for index, flag in enumerate(flags):
        if flag:
            if current == 0:
                start = index
            current += 1
            if current > best:
                best = current
                best_start = start
        else:
            current = 0
    return best_start, best


def _observation_covers(turns: list[dict[str, Any]], start: int, length: int) -> bool:
    counts: dict[str, int] = defaultdict(int)
    for position in range(start + 1, start + length):
        counts[turns[position]["observation"]] += 1
    return bool(counts) and max(counts.values()) >= 0.8 * length


def _fires(messages: list[dict[str, Any]]) -> bool:
    turns = _turns(messages)
    previous = None
    run = 0
    for turn in turns:
        run = run + 1 if turn["action"] == previous else 1
        previous = turn["action"]
        if not (turn["empty"] or turn["explicit_wait"]) and run >= 8:
            return True
    counts: dict[str, int] = defaultdict(int)
    for turn in turns:
        if not (turn["empty"] or turn["explicit_wait"]):
            counts[turn["action"]] += 1
    frequent = {
        action for action, count in counts.items() if count >= 10 and count >= 0.3 * len(turns)
    }
    previous = None
    run = 0
    for turn in turns:
        run = run + 1 if turn["action"] == previous else 1
        previous = turn["action"]
        if run >= 3 and turn["action"] in frequent:
            return True
    previous = None
    run = 0
    for index, turn in enumerate(turns):
        run = run + 1 if turn["text"] == previous else 1
        previous = turn["text"]
        if run >= 8 and _observation_covers(turns, index - run + 1, run):
            return True
    return False


def _measure(messages: list[dict[str, Any]]) -> dict[str, int | bool]:
    turns = _turns(messages)
    empty_run = _longest([turn["empty"] for turn in turns])
    wait_run = _longest([turn["explicit_wait"] for turn in turns])
    empty_after_unchanged = 0
    wait_after_unchanged = 0
    for index in range(2, len(turns)):
        if turns[index - 2]["observation"] != turns[index - 1]["observation"]:
            continue
        empty_after_unchanged += int(turns[index]["empty"])
        wait_after_unchanged += int(turns[index]["explicit_wait"])
    return {
        "noop_run_8": empty_run >= 8,
        "wait_run_8": wait_run >= 8,
        "noop_max_run": empty_run,
        "wait_max_run": wait_run,
        "filter_fired": _fires(messages),
        "noop_after_unchanged": empty_after_unchanged,
        "explicit_wait_after_unchanged": wait_after_unchanged,
    }


def _source() -> dict[str, Any]:
    return {
        "dataset": "open-thoughts/AgentTrove",
        "uri": f"https://huggingface.co/datasets/open-thoughts/AgentTrove/tree/{DATASET_REVISION}",
        "revision": DATASET_REVISION,
        "media_type": "application/vnd.apache.parquet",
        "license": "Apache-2.0",
        "reported_total_size": "19.6 GB",
        "marin_measurement_revision": MARIN_REVISION,
        "producing_run": (
            "https://github.com/marin-community/marin/issues/12264#issuecomment-7225997338"
        ),
        "row_groups": [list(pair) for pair in GROUPS],
    }


def _span_summary(turns: list[dict[str, Any]], key: str) -> dict[str, int]:
    start, length = _longest_span([bool(turn[key]) for turn in turns])
    observations = [turn["observation"] for turn in turns[start : start + length]]
    return {
        "length": length,
        "unique_observations": len(set(observations)),
        "observation_transitions": sum(
            left != right for left, right in zip(observations, observations[1:], strict=False)
        ),
    }


def _bounded(text: str, limit: int = REVIEW_EXCERPT_LIMIT) -> str:
    if len(text) <= limit:
        return text
    marker = "\n[bounded excerpt]\n"
    remaining = limit - len(marker)
    left = remaining // 2
    right = remaining - left
    return f"{text[:left]}{marker}{text[-right:]}"


def _review_record(record_id: str, messages: list[dict[str, Any]]) -> dict[str, Any]:
    turns = _turns(messages)
    noop_start, noop_length = _longest_span([turn["empty"] for turn in turns])
    wait_start, wait_length = _longest_span([turn["explicit_wait"] for turn in turns])
    if noop_length >= 8:
        selection, start, length = "empty_command_run", noop_start, noop_length
    elif wait_length >= 8:
        selection, start, length = "explicit_wait_run", wait_start, wait_length
    else:
        raise ValueError("review records require an eight-turn empty-command or wait run")
    window = []
    for index in range(max(0, start - 2), min(len(turns), start + length + 2)):
        turn = turns[index]
        payload = turn["text"]
        observation = turn["observation"]
        window.append(
            {
                "index": index,
                "inside_selected_run": start <= index < start + length,
                "assistant_payload": _bounded(payload),
                "assistant_payload_sha256": hashlib.sha256(payload.encode()).hexdigest(),
                "observation": _bounded(observation),
                "observation_sha256": hashlib.sha256(observation.encode()).hexdigest(),
            }
        )
    rank = hashlib.sha256(f"{REVIEW_SEED}:{record_id}".encode()).hexdigest()
    return {
        "record_id": record_id,
        "review_rank": rank,
        "selection": selection,
        "selected_run_length": length,
        "window": window,
    }


def _audit_record(
    row: dict[str, Any],
    messages: list[dict[str, Any]],
    result: dict[str, int | bool],
    *,
    shard: int,
    row_group: int,
    row_offset: int,
) -> dict[str, Any]:
    identity = {key: row.get(key) for key in COLUMNS}
    encoded = json.dumps(identity, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    turns = _turns(messages)
    return {
        "record_id": hashlib.sha256(encoded.encode()).hexdigest(),
        "location": {"shard": shard, "row_group": row_group, "row_offset": row_offset},
        "source_index": row.get("__index_level_0__"),
        "task": row.get("task") or "",
        "episode": row.get("episode") or "",
        "run_id": row.get("run_id") or "",
        "trial_name": row.get("trial_name") or "",
        "path": row.get("path") or "",
        "original_source": row.get("original_source") or "",
        "original_teacher": row.get("original_teacher") or "",
        "model": row.get("model") or "",
        "model_provider": row.get("model_provider") or "",
        "result": row.get("result") or "",
        "assistant_turns": len(turns),
        "noop_run": _span_summary(turns, "empty"),
        "explicit_wait_run": _span_summary(turns, "explicit_wait"),
        "current_filter_fired": bool(result["filter_fired"]),
    }


def measure() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    try:
        import fsspec
        import pyarrow.parquet as pq
    except ImportError as error:
        raise SystemExit("measurement requires fsspec, pyarrow, and aiohttp") from error

    totals: dict[str, int] = defaultdict(int)
    by_source: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    audit_records: list[dict[str, Any]] = []
    review_records: list[dict[str, Any]] = []
    fs = fsspec.filesystem("http")
    for shard, group in GROUPS:
        with fs.open(URL.format(shard), "rb", block_size=4 << 20) as stream:
            rows = pq.ParquetFile(stream).read_row_group(group, columns=list(COLUMNS)).to_pylist()
        for row_offset, row in enumerate(rows):
            if row.get("original_source") in EXCLUDED_SOURCES or _excluded_teacher(row):
                continue
            conversations = row.get("conversations") or []
            if any(
                INLINE_TOOL_CALL.search(message.get("content") or "") for message in conversations
            ):
                continue
            messages = _convert(conversations)
            if messages is None:
                continue
            source = row.get("original_source") or "unknown"
            result = _measure(messages)
            if result["noop_run_8"] or result["wait_run_8"]:
                audit_record = _audit_record(
                    row,
                    messages,
                    result,
                    shard=shard,
                    row_group=group,
                    row_offset=row_offset,
                )
                audit_records.append(audit_record)
                review_records.append(_review_record(audit_record["record_id"], messages))
            totals["kept"] += 1
            by_source[source]["kept"] += 1
            for key in ("noop_run_8", "wait_run_8"):
                totals[key] += int(result[key])
                by_source[source][key] += int(result[key])
            if result["noop_run_8"] and result["filter_fired"]:
                totals["noop_run_8_flagged"] += 1
                by_source[source]["noop_run_8_flagged"] += 1
            for key in ("noop_after_unchanged", "explicit_wait_after_unchanged"):
                totals[key] += int(result[key])
                by_source[source][key] += int(result[key])
    summary = {
        "artifact": "anarres_public_agenttrove_loop_measurements_v1",
        "source": _source(),
        "measurement_contract": {
            "empty_list": "a parsed Terminus turn whose commands array is empty",
            "explicit_wait": (
                "a parsed Terminus turn with at least one command and only empty keystrokes"
            ),
            "run_threshold": 8,
            "scope": "the fixed public row-group sample, not the complete Mochi SFT mixture",
        },
        "totals": dict(sorted(totals.items())),
        "by_source": {
            source: dict(sorted(values.items())) for source, values in sorted(by_source.items())
        },
    }
    bank = {
        "artifact": "anarres_public_agenttrove_loop_audit_bank_v1",
        "source": _source(),
        "selection": "records with at least eight consecutive empty-command or explicit-wait turns",
        "claim_boundary": (
            "The bank contains deterministic identities and behavior features, not manual loop "
            "labels. It cannot freeze a filter candidate until ambiguous records are reviewed."
        ),
        "records": sorted(audit_records, key=lambda record: record["record_id"]),
    }
    bank["counts"] = {
        "records": len(bank["records"]),
        "noop_run_8": sum(record["noop_run"]["length"] >= 8 for record in bank["records"]),
        "wait_run_8": sum(record["explicit_wait_run"]["length"] >= 8 for record in bank["records"]),
        "both": sum(
            record["noop_run"]["length"] >= 8 and record["explicit_wait_run"]["length"] >= 8
            for record in bank["records"]
        ),
    }
    review = {
        "artifact": "anarres_public_agenttrove_blinded_loop_review_v1",
        "seed": REVIEW_SEED,
        "selection": (
            "all records with at least eight consecutive empty-command or explicit-wait turns, "
            "ordered by SHA-256(seed, record_id)"
        ),
        "blinding": (
            "Source, teacher, model, outcome, and current-filter behavior are withheld. Reviewers "
            "see only bounded trace windows and content hashes."
        ),
        "labels": {
            "genuine_stall": "the agent makes no task progress across the selected run",
            "legitimate_poll": "the agent waits while an external process or state can advance",
            "conversion_artifact": (
                "the stored commands array is empty but executable commands appear elsewhere in "
                "the assistant payload"
            ),
            "unclear": "the bounded trace window is insufficient for a defensible decision",
        },
        "records": sorted(review_records, key=lambda record: record["review_rank"]),
    }
    return summary, bank, review


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--audit-bank-output", type=Path)
    parser.add_argument("--review-output", type=Path)
    args = parser.parse_args()
    result, bank, review = measure()
    encoded = json.dumps(result, indent=2, sort_keys=True) + "\n"
    args.output.write_text(encoded, encoding="utf-8")
    receipt: dict[str, Any] = {
        "output": str(args.output),
        "sha256": hashlib.sha256(encoded.encode()).hexdigest(),
    }
    if args.audit_bank_output is not None:
        bank_encoded = json.dumps(bank, indent=2, sort_keys=True) + "\n"
        args.audit_bank_output.write_text(bank_encoded, encoding="utf-8")
        receipt["audit_bank_output"] = str(args.audit_bank_output)
        receipt["audit_bank_sha256"] = hashlib.sha256(bank_encoded.encode()).hexdigest()
    if args.review_output is not None:
        review_encoded = json.dumps(review, indent=2, sort_keys=True) + "\n"
        args.review_output.write_text(review_encoded, encoding="utf-8")
        receipt["review_output"] = str(args.review_output)
        receipt["review_sha256"] = hashlib.sha256(review_encoded.encode()).hexdigest()
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
