#!/usr/bin/env python3
"""Download the pinned Paloma files and build the local representation panel."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

from huggingface_hub import snapshot_download
from huggingface_hub.errors import GatedRepoError


def _load_builder():
    path = Path(__file__).with_name("build_paloma_panel.py")
    spec = importlib.util.spec_from_file_location("build_paloma_panel", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("could not load the panel builder")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, default=Path(__file__).with_name("PROTOCOL.json"))
    parser.add_argument("--work-directory", type=Path, required=True)
    args = parser.parse_args()

    protocol = json.loads(args.protocol.read_text())
    dataset = protocol["dataset"]
    patterns = [
        f"{source}/{split}/*.jsonl.gz"
        for source in dataset["sources"]
        for split in (dataset["fit_split"], dataset["heldout_split"])
    ]
    try:
        dataset_root = Path(
            snapshot_download(
                repo_id=dataset["repository"],
                repo_type="dataset",
                revision=dataset["revision"],
                allow_patterns=patterns,
                local_dir=args.work_directory / "paloma",
            )
        )
    except GatedRepoError as error:
        raise SystemExit(
            "Paloma is gated by its publisher. Accept the dataset agreement at "
            "https://huggingface.co/datasets/allenai/paloma and authenticate with "
            "`hf auth login`, then rerun this command."
        ) from error
    builder = _load_builder()
    builder.build(
        args.protocol,
        dataset_root,
        args.work_directory / "panel.jsonl",
        args.work_directory / "panel.receipt.json",
    )


if __name__ == "__main__":
    main()
