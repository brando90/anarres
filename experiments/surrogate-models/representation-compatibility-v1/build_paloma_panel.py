#!/usr/bin/env python3
"""Build the frozen text panel without committing benchmark content."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import heapq
import json
from collections.abc import Iterable
from pathlib import Path
from typing import Any


def selection_digest(seed: int, source: str, example_id: str) -> str:
    value = f"{seed}\0{source}\0{example_id}".encode()
    return hashlib.sha256(value).hexdigest()


def select_examples(
    examples: Iterable[dict[str, Any]], *, source: str, seed: int, count: int
) -> list[dict[str, Any]]:
    ranked = heapq.nsmallest(
        count,
        examples,
        key=lambda row: (selection_digest(seed, source, row["example_id"]), row["example_id"]),
    )
    if len(ranked) < count:
        raise ValueError(f"{source} contains {len(ranked)} examples; {count} are required")
    return ranked


def iter_token_windows(
    root: Path,
    source: str,
    split: str,
    *,
    tokenizer: Any,
    tokens_per_window: int,
) -> Iterable[dict[str, Any]]:
    paths = sorted((root / source / split).glob("*.jsonl.gz"))
    if not paths:
        raise FileNotFoundError(f"no {split} shards found for {source}")
    buffered: list[int] = []
    window_index = 0
    eos_token_id = tokenizer.eos_token_id
    for path in paths:
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                text = row.get("text")
                if not isinstance(text, str) or not text.strip():
                    continue
                token_ids = tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]
                buffered.extend(token_ids)
                if eos_token_id is not None:
                    buffered.append(eos_token_id)
                while len(buffered) >= tokens_per_window:
                    window = buffered[:tokens_per_window]
                    del buffered[:tokens_per_window]
                    token_digest = hashlib.sha256(
                        json.dumps(window, separators=(",", ":")).encode()
                    ).hexdigest()
                    yield {
                        "example_id": (
                            f"{source}/{split}:window-{window_index:08d}:{token_digest}"
                        ),
                        "token_ids": window,
                    }
                    window_index += 1


def build(
    protocol_path: Path, dataset_root: Path, output_path: Path, receipt_path: Path
) -> dict[str, object]:
    protocol = json.loads(protocol_path.read_text())
    dataset = protocol["dataset"]
    runtime = protocol["runtime"]
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        runtime["tokenizer_repository"], revision=runtime["tokenizer_revision"]
    )
    count = int(dataset["windows_per_source_per_partition"])
    tokens_per_window = int(dataset["tokens_per_window"])
    seeds = dataset["partition_seeds"]
    panel: list[dict[str, Any]] = []
    for source in dataset["sources"]:
        fit = select_examples(
            iter_token_windows(
                dataset_root,
                source,
                dataset["fit_split"],
                tokenizer=tokenizer,
                tokens_per_window=tokens_per_window,
            ),
            source=source,
            seed=seeds["fit"],
            count=count,
        )
        layer_selection = select_examples(
            iter_token_windows(
                dataset_root,
                source,
                dataset["heldout_split"],
                tokenizer=tokenizer,
                tokens_per_window=tokens_per_window,
            ),
            source=source,
            seed=seeds["layer_selection"],
            count=count,
        )
        fit_ids = {row["example_id"] for row in fit}
        if any(row["example_id"] in fit_ids for row in layer_selection):
            raise ValueError("fit and held-out partitions overlap")
        layer_ids = {row["example_id"] for row in layer_selection}
        score = select_examples(
            (
                row
                for row in iter_token_windows(
                    dataset_root,
                    source,
                    dataset["heldout_split"],
                    tokenizer=tokenizer,
                    tokens_per_window=tokens_per_window,
                )
                if row["example_id"] not in layer_ids
            ),
            source=source,
            seed=seeds["score"],
            count=count,
        )
        for partition, rows in (
            ("fit", fit),
            ("layer_selection", layer_selection),
            ("score", score),
        ):
            for row in rows:
                panel.append({"partition": partition, "source_id": source, **row})

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as stream:
        for row in panel:
            stream.write(json.dumps(row, sort_keys=True) + "\n")
    panel_sha256 = hashlib.sha256(output_path.read_bytes()).hexdigest()
    receipt: dict[str, object] = {
        "artifact": "anarres_representation_panel_receipt_v1",
        "dataset_repository": dataset["repository"],
        "dataset_revision": dataset["revision"],
        "examples": len(panel),
        "sources": len(dataset["sources"]),
        "examples_per_source_per_partition": count,
        "tokens_per_example": tokens_per_window,
        "total_tokens": len(panel) * tokens_per_window,
        "tokenizer_repository": runtime["tokenizer_repository"],
        "tokenizer_revision": runtime["tokenizer_revision"],
        "panel_sha256": panel_sha256,
        "raw_text_released": False,
    }
    receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, default=Path(__file__).with_name("PROTOCOL.json"))
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--receipt", type=Path, required=True)
    args = parser.parse_args()
    build(args.protocol, args.dataset_root, args.output, args.receipt)


if __name__ == "__main__":
    main()
