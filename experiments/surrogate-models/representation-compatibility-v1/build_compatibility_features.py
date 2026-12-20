#!/usr/bin/env python3
"""Build held-out representation-compatibility features without reading outcomes."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
from fit_alignment import fit_map, score_map

DEPTHS = (0.25, 0.5, 0.75, 1.0)
RANKS = (64, 128, 256)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def layer_index(depth: float, layer_count: int) -> int:
    """Map a normalized depth to the layer ending that depth interval."""
    if not 0 < depth <= 1:
        raise ValueError("normalized depth must be in (0, 1]")
    if layer_count < 1:
        raise ValueError("layer count must be positive")
    return min(layer_count - 1, math.ceil(depth * layer_count) - 1)


def load_record(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as record:
        required = {"activations", "partition", "source_id", "example_id"}
        missing = required.difference(record.files)
        if missing:
            raise ValueError(f"{path} is missing arrays: {sorted(missing)}")
        result = {name: np.asarray(record[name]) for name in required}
    if result["activations"].ndim != 3:
        raise ValueError(f"{path} activations must have example, layer, and hidden axes")
    return result


def paired_order(donor: dict[str, np.ndarray], recipient: dict[str, np.ndarray]) -> np.ndarray:
    donor_keys = [
        (str(partition), str(source), str(example))
        for partition, source, example in zip(
            donor["partition"], donor["source_id"], donor["example_id"], strict=True
        )
    ]
    recipient_indices = {
        (str(partition), str(source), str(example)): index
        for index, (partition, source, example) in enumerate(
            zip(
                recipient["partition"],
                recipient["source_id"],
                recipient["example_id"],
                strict=True,
            )
        )
    }
    if set(donor_keys) != set(recipient_indices):
        raise ValueError("activation records do not contain identical panel examples")
    return np.asarray([recipient_indices[key] for key in donor_keys])


def source_macro_retrieval(
    fit,
    donor: np.ndarray,
    recipient: np.ndarray,
    source: np.ndarray,
) -> float:
    values = []
    for source_id in sorted(set(source.astype(str))):
        mask = source.astype(str) == source_id
        values.append(score_map(fit, donor[mask], recipient[mask])["retrieval_accuracy"])
    return float(np.mean(values))


def build_pair(donor_path: Path, recipient_path: Path, recipient_scale: str) -> dict[str, object]:
    donor_record = load_record(donor_path)
    recipient_record = load_record(recipient_path)
    order = paired_order(donor_record, recipient_record)
    donor = donor_record["activations"]
    recipient = recipient_record["activations"][order]
    partition = donor_record["partition"].astype(str)
    source = donor_record["source_id"].astype(str)
    fit_mask = partition == "fit"
    selection_mask = partition == "layer_selection"
    score_mask = partition == "score"
    if not fit_mask.any() or not selection_mask.any() or not score_mask.any():
        raise ValueError("fit, layer_selection, and score partitions must all be non-empty")

    candidates = []
    for donor_depth in DEPTHS:
        donor_layer = layer_index(donor_depth, donor.shape[1])
        donor_matrix = donor[:, donor_layer, :]
        for recipient_depth in DEPTHS:
            recipient_layer = layer_index(recipient_depth, recipient.shape[1])
            recipient_matrix = recipient[:, recipient_layer, :]
            for requested_rank in RANKS:
                fit = fit_map(donor_matrix[fit_mask], recipient_matrix[fit_mask], requested_rank)
                candidates.append(
                    {
                        "donor_depth": donor_depth,
                        "donor_layer": donor_layer,
                        "recipient_depth": recipient_depth,
                        "recipient_layer": recipient_layer,
                        "requested_rank": requested_rank,
                        "rank": int(fit.rotation.shape[0]),
                        "selection_source_macro_retrieval_accuracy": source_macro_retrieval(
                            fit,
                            donor_matrix[selection_mask],
                            recipient_matrix[selection_mask],
                            source[selection_mask],
                        ),
                        "fit": fit,
                        "donor_matrix": donor_matrix,
                        "recipient_matrix": recipient_matrix,
                    }
                )

    # Ties prefer the smaller map, then shallower recipient and donor depths.
    selected = min(
        candidates,
        key=lambda row: (
            -row["selection_source_macro_retrieval_accuracy"],
            row["rank"],
            row["recipient_depth"],
            row["donor_depth"],
        ),
    )
    per_source = {}
    for source_id in sorted(set(source[score_mask])):
        mask = score_mask & (source == source_id)
        per_source[source_id] = score_map(
            selected["fit"],
            selected["donor_matrix"][mask],
            selected["recipient_matrix"][mask],
        )

    return {
        "recipient_scale": recipient_scale,
        "donor_depth": selected["donor_depth"],
        "donor_layer": selected["donor_layer"],
        "recipient_depth": selected["recipient_depth"],
        "recipient_layer": selected["recipient_layer"],
        "rank": selected["rank"],
        "selection_source_macro_retrieval_accuracy": selected[
            "selection_source_macro_retrieval_accuracy"
        ],
        "score_sources": per_source,
    }


def build(donor: Path, recipients: list[tuple[str, Path]]) -> dict[str, object]:
    return {
        "artifact": "anarres_representation_compatibility_features_v1",
        "status": "outcome_blind features from frozen baseline checkpoints",
        "selection_rule": (
            "maximize source-macro retrieval on layer_selection; break ties toward lower "
            "rank, shallower recipient depth, then shallower donor depth"
        ),
        "donor_sha256": digest(donor),
        "recipients": {
            scale: {
                "recipient_sha256": digest(path),
                **build_pair(donor, path, scale),
            }
            for scale, path in recipients
        },
        "boundary": (
            "This artifact contains no treatment checkpoint, treatment outcome, or "
            "outcome-selected representation feature."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--donor", type=Path, required=True)
    parser.add_argument(
        "--recipient",
        action="append",
        nargs=2,
        metavar=("SCALE", "PATH"),
        required=True,
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = build(args.donor, [(scale, Path(path)) for scale, path in args.recipient])
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    summary = {"output": str(args.output), "recipients": sorted(result["recipients"])}
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
