#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Audit Marin's loop rules on pinned public Nemotron and Open-SWE traces.

The two Open-SWE inputs are the complete first 2,500-row shards cited in the
public Marin audit. Marin did not publish a membership list for its 1,998-row
Nemotron sample, so this reproducer defines a separate deterministic sample:
the first 1,998 records in file order that pass Marin's strict Terminus
conversion in ``dataset_adapters/code.parquet``. Results from that sample are
an independent cross-source check, not a reproduction of the unpublished
Nemotron memberships.

Requires ``duckdb``. The input files are public Parquet files downloaded from
the pinned Hugging Face revisions recorded below.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

import measure_public_loop_sources as agenttrove

MARIN_REVISION = "719175800443d6ef07057f8ad0ae746103694142"
NEMOTRON_REVISION = "a1667c4ffdadea02a89bffe4f1bb7ca2ff19f8d9"
OPEN_SWE_REVISION = "f967cba3312573981a47fd7a7b80029b53909b5f"
PART = "\x1e"

SOURCES = {
    "nemotron": {
        "dataset": "nvidia/Nemotron-Terminal-Corpus",
        "path": "dataset_adapters/code.parquet",
        "revision": NEMOTRON_REVISION,
        "sha256": "739d3e13f14d10001832d0c49718a99f51ba1b5848df3e14b68189861bd99874",
        "rows": 1998,
    },
    "openhands": {
        "dataset": "nvidia/Open-SWE-Traces",
        "path": "data/openhands/qwen36_27b/swe-rebench-v2/train-00000-of-00012.parquet",
        "revision": OPEN_SWE_REVISION,
        "sha256": "0540cb6a5dd5b130a34c7447b4becabb5af37c586a3f4261f83b85b52251ddb3",
        "rows": 2500,
    },
    "sweagent": {
        "dataset": "nvidia/Open-SWE-Traces",
        "path": "data/sweagent/qwen36_27b/swe-rebench-v2/train-00000-of-00015.parquet",
        "revision": OPEN_SWE_REVISION,
        "sha256": "38a26467bcc063f72b97ac12f774755b4eb1d06014edfb73675841eb4f43cfa6",
        "rows": 2500,
    },
}

RUN_LENGTH = 8
FREQUENT_COUNT = 10
FREQUENT_SHARE = 0.3
MESSAGE_RUN_LENGTH = 8
MESSAGE_OBSERVATION_SHARE = 0.8
RULES = ("run8", "frequent", "terminus8")
WAIT_COMMANDS = ("sleep", "ps", "wait", "jobs")
SHELL_OPERATORS = {"&&", "||", ";", "|", "&", ">", "<", ">>"}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _verify_file(path: Path, source: Mapping[str, Any]) -> None:
    observed = _sha256(path)
    if observed != source["sha256"]:
        raise ValueError(f"{path} has SHA-256 {observed}, expected {source['sha256']}")


def _canonical_arguments(arguments: Any) -> str:
    if arguments is None:
        return ""
    if isinstance(arguments, str):
        try:
            parsed = json.loads(arguments)
        except ValueError:
            return arguments.strip()
    else:
        parsed = arguments
    try:
        return json.dumps(
            parsed, sort_keys=True, separators=(",", ":"), ensure_ascii=False, default=str
        )
    except (TypeError, ValueError):
        return str(parsed)


def _normalize(text: str) -> str:
    return " ".join(text.split())


def _commands(content: Any) -> tuple[str, ...] | None:
    if not isinstance(content, str) or not content.strip():
        return None
    try:
        payload = json.loads(content)
    except ValueError:
        return None
    if not isinstance(payload, dict) or not isinstance(payload.get("commands"), list):
        return None
    values = []
    for command in payload["commands"]:
        if not isinstance(command, dict) or not isinstance(command.get("keystrokes", ""), str):
            return None
        values.append(command.get("keystrokes", ""))
    return tuple(values)


def _tool_calls(message: Mapping[str, Any]) -> list[str]:
    identities = []
    for call in message.get("tool_calls") or []:
        if not isinstance(call, Mapping):
            continue
        function = call.get("function") if isinstance(call.get("function"), Mapping) else {}
        name = call.get("name") or function.get("name") or ""
        arguments = call.get("arguments", function.get("arguments"))
        identities.append(f"tool{PART}{name}{PART}{_canonical_arguments(arguments)}")
    return identities


def _action(message: Mapping[str, Any]) -> str:
    commands = _commands(message.get("content"))
    if commands is not None:
        return f"terminus{PART}{PART.join(_normalize(value) for value in commands)}"
    calls = _tool_calls(message)
    if calls:
        return PART.join(calls)
    content = message.get("content")
    text = content if isinstance(content, str) else json.dumps(content, sort_keys=True, default=str)
    return f"text{PART}{_normalize(text or '')}"


def _wait_only(message: Mapping[str, Any]) -> bool:
    commands = _commands(message.get("content"))
    if commands is not None:
        return all(value == "" for value in commands)
    calls = _tool_calls(message)
    return bool(calls) and all(_wait_shell_call(call) for call in calls)


def _wait_shell_call(identity: str) -> bool:
    arguments = identity.partition(PART)[2].partition(PART)[2]
    try:
        parsed = json.loads(arguments)
    except ValueError:
        return False
    command = parsed.get("command") if isinstance(parsed, Mapping) else None
    if not isinstance(command, str):
        return False
    words = command.split()
    return (
        bool(words)
        and words[0] in WAIT_COMMANDS
        and not any(word in SHELL_OPERATORS for word in words[1:])
    )


def _observation(messages: Iterable[Mapping[str, Any]]) -> str:
    parts = []
    for message in messages:
        content = message.get("content")
        if not isinstance(content, str):
            content = (
                json.dumps(content, sort_keys=True, separators=(",", ":"), default=str)
                if content
                else ""
            )
        parts.append(f"{message.get('role', '')}{PART}{content}")
    return PART.join(parts)


def _turns(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    turns = []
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
        turns.append(
            {
                "action": _action(message),
                "observation": _observation(messages[index + 1 : stop]),
                "wait": _wait_only(message),
                "text": message.get("content") or "",
            }
        )
    return turns


def _observation_covers(turns: Sequence[Mapping[str, Any]], start: int, length: int) -> bool:
    counts: dict[str, int] = defaultdict(int)
    for position in range(start + 1, start + length):
        counts[str(turns[position]["observation"])] += 1
    return bool(counts) and max(counts.values()) >= MESSAGE_OBSERVATION_SHARE * length


def _fire_rules(messages: Sequence[Mapping[str, Any]]) -> list[str]:
    turns = _turns(messages)
    fired: list[str] = []
    seen: set[str] = set()
    previous = None
    run = 0
    for turn in turns:
        run = run + 1 if turn["action"] == previous else 1
        previous = turn["action"]
        if not turn["wait"] and run >= RUN_LENGTH and "run8" not in seen:
            seen.add("run8")
            fired.append("run8")
    counts: dict[str, int] = defaultdict(int)
    for turn in turns:
        if not turn["wait"]:
            counts[str(turn["action"])] += 1
    frequent = {
        action
        for action, count in counts.items()
        if count >= FREQUENT_COUNT and count >= FREQUENT_SHARE * len(turns)
    }
    previous = None
    run = 0
    for turn in turns:
        run = run + 1 if turn["action"] == previous else 1
        previous = turn["action"]
        if run >= 3 and turn["action"] in frequent and "frequent" not in seen:
            seen.add("frequent")
            fired.append("frequent")
    previous = None
    run = 0
    for index, turn in enumerate(turns):
        run = run + 1 if turn["text"] == previous else 1
        previous = turn["text"]
        if (
            run >= MESSAGE_RUN_LENGTH
            and _observation_covers(turns, index - run + 1, run)
            and "terminus8" not in seen
        ):
            seen.add("terminus8")
            fired.append("terminus8")
    return fired


def _audit_messages(messages: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    turns = _turns(messages)
    rules = _fire_rules(messages)
    return {
        "rules": rules,
        "assistant_turns": len(turns),
        "distinct_actions": len({turn["action"] for turn in turns}),
        "empty_assistant_content": sum(not turn["text"] for turn in turns),
    }


def _rows(connection: Any, query: str, batch_size: int = 16) -> Iterable[tuple[Any, ...]]:
    cursor = connection.execute(query)
    while batch := cursor.fetchmany(batch_size):
        yield from batch


def _audit_nemotron(connection: Any, path: Path) -> dict[str, Any]:
    target = int(SOURCES["nemotron"]["rows"])
    kept = scanned = rejected = 0
    fires = {rule: 0 for rule in RULES}
    fired_records = []
    query = f"select conversations from read_parquet('{path.as_posix()}')"
    for (conversations,) in _rows(connection, query):
        scanned += 1
        if any(
            agenttrove.INLINE_TOOL_CALL.search(message.get("content") or "")
            for message in conversations
        ):
            rejected += 1
            continue
        messages = agenttrove._convert(conversations)
        if messages is None:
            rejected += 1
            continue
        result = _audit_messages(messages)
        kept += 1
        for rule in result["rules"]:
            fires[rule] += 1
        if result["rules"]:
            fired_records.append({"accepted_index": kept - 1, **result})
        if kept == target:
            break
    if kept != target:
        raise ValueError(f"only {kept} Nemotron records passed conversion; expected {target}")
    return {
        "sample_records": kept,
        "source_rows_scanned": scanned,
        "source_rows_rejected": rejected,
        "fires": fires,
        "fired_records": fired_records,
    }


def _audit_open_swe(connection: Any, path: Path, source: Mapping[str, Any]) -> dict[str, Any]:
    count = 0
    fires = {rule: 0 for rule in RULES}
    fired_records = []
    query = f"select trajectory_id, messages from read_parquet('{path.as_posix()}')"
    for trajectory_id, messages in _rows(connection, query):
        count += 1
        result = _audit_messages(messages)
        for rule in result["rules"]:
            fires[rule] += 1
        if result["rules"]:
            fired_records.append(
                {
                    "trajectory_id_sha256": hashlib.sha256(str(trajectory_id).encode()).hexdigest(),
                    **result,
                }
            )
    if count != source["rows"]:
        raise ValueError(f"{path} contains {count} records; expected {source['rows']}")
    return {
        "sample_records": count,
        "fires": fires,
        "fired_records": fired_records,
    }


def measure(nemotron: Path, openhands: Path, sweagent: Path) -> dict[str, Any]:
    try:
        import duckdb
    except ImportError as error:
        raise SystemExit("measurement requires duckdb") from error
    paths = {"nemotron": nemotron, "openhands": openhands, "sweagent": sweagent}
    for name, path in paths.items():
        _verify_file(path, SOURCES[name])
    connection = duckdb.connect(":memory:")
    results = {
        "nemotron": _audit_nemotron(connection, nemotron),
        "openhands": _audit_open_swe(connection, openhands, SOURCES["openhands"]),
        "sweagent": _audit_open_swe(connection, sweagent, SOURCES["sweagent"]),
    }
    return {
        "artifact": "anarres_public_cross_source_loop_measurements_v1",
        "marin_revision": MARIN_REVISION,
        "rules": {
            "run8": "same non-wait action identity for at least eight consecutive turns",
            "frequent": (
                "one non-wait action occurs at least ten times and 30% of turns, "
                "including a run of three"
            ),
            "terminus8": (
                "identical assistant content for eight turns with one observation "
                "covering at least 80%"
            ),
        },
        "sources": SOURCES,
        "sample_contract": {
            "openhands": "the complete pinned first 2,500-row swe-rebench-v2 shard",
            "sweagent": "the complete pinned first 2,500-row swe-rebench-v2 shard",
            "nemotron": (
                "the first 1,998 records in file order that pass Marin's strict "
                "Terminus conversion in the "
                "pinned dataset_adapters/code.parquet file"
            ),
        },
        "results": results,
        "claim_boundary": (
            "The Open-SWE memberships reproduce the public shard boundary. Marin did not "
            "publish its Nemotron membership list, so the deterministic Nemotron sample is "
            "an independent audit and is not claimed to reproduce Marin's 1,998 records. "
            "Rule fires are behavioral screens, not manual loop labels."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--nemotron", type=Path, required=True)
    parser.add_argument("--openhands", type=Path, required=True)
    parser.add_argument("--sweagent", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = measure(args.nemotron, args.openhands, args.sweagent)
    encoded = json.dumps(result, indent=2, sort_keys=True) + "\n"
    args.output.write_text(encoded, encoding="utf-8")
    print(
        json.dumps(
            {"output": str(args.output), "sha256": hashlib.sha256(encoded.encode()).hexdigest()}
        )
    )


if __name__ == "__main__":
    main()
