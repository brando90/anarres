#!/usr/bin/env python3
"""Fit and score a low-rank orthogonal map between two activation records."""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class MapFit:
    donor_mean: np.ndarray
    recipient_mean: np.ndarray
    donor_basis: np.ndarray
    recipient_basis: np.ndarray
    rotation: np.ndarray
    scale: float


def _pca_basis(x: np.ndarray, rank: int) -> tuple[np.ndarray, np.ndarray]:
    mean = x.mean(axis=0)
    _, _, vt = np.linalg.svd(x - mean, full_matrices=False)
    return mean, vt[:rank].T


def fit_map(donor: np.ndarray, recipient: np.ndarray, rank: int) -> MapFit:
    if donor.ndim != 2 or recipient.ndim != 2 or donor.shape[0] != recipient.shape[0]:
        raise ValueError("donor and recipient must be paired two-dimensional matrices")
    rank = min(rank, donor.shape[0] - 1, donor.shape[1], recipient.shape[1])
    if rank < 1:
        raise ValueError("the fitted rank must be positive")

    donor_mean, donor_basis = _pca_basis(donor, rank)
    recipient_mean, recipient_basis = _pca_basis(recipient, rank)
    x = (donor - donor_mean) @ donor_basis
    y = (recipient - recipient_mean) @ recipient_basis
    u, _, vt = np.linalg.svd(x.T @ y, full_matrices=False)
    rotation = u @ vt
    rotated = x @ rotation
    denominator = float(np.sum(rotated * rotated))
    scale = float(np.sum(rotated * y) / denominator) if denominator else 1.0
    return MapFit(donor_mean, recipient_mean, donor_basis, recipient_basis, rotation, scale)


def transform(fit: MapFit, donor: np.ndarray) -> np.ndarray:
    low_rank = (donor - fit.donor_mean) @ fit.donor_basis
    return (low_rank @ fit.rotation) * fit.scale


def recipient_projection(fit: MapFit, recipient: np.ndarray) -> np.ndarray:
    return (recipient - fit.recipient_mean) @ fit.recipient_basis


def _row_normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(norms, 1e-12)


def score_map(fit: MapFit, donor: np.ndarray, recipient: np.ndarray) -> dict[str, float]:
    predicted = transform(fit, donor)
    observed = recipient_projection(fit, recipient)
    predicted_unit = _row_normalize(predicted)
    observed_unit = _row_normalize(observed)
    cosine = np.sum(predicted_unit * observed_unit, axis=1)
    similarities = predicted_unit @ observed_unit.T
    retrieval = np.argmax(similarities, axis=1) == np.arange(len(donor))
    error = np.linalg.norm(predicted - observed, axis=1)
    denominator = np.maximum(np.linalg.norm(observed, axis=1), 1e-12)
    return {
        "examples": int(len(donor)),
        "median_cosine_similarity": float(np.median(cosine)),
        "retrieval_accuracy": float(np.mean(retrieval)),
        "median_normalized_reconstruction_error": float(np.median(error / denominator)),
    }


def _load_record(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    with np.load(path, allow_pickle=False) as record:
        required = {"activations", "partition", "source_id", "example_id"}
        missing = required.difference(record.files)
        if missing:
            raise ValueError(f"{path} is missing arrays: {sorted(missing)}")
        names = ("activations", "partition", "source_id", "example_id")
        return tuple(np.asarray(record[name]) for name in names)  # type: ignore[return-value]


def _paired_indices(
    donor_partition: np.ndarray,
    donor_source: np.ndarray,
    donor_id: np.ndarray,
    recipient_partition: np.ndarray,
    recipient_source: np.ndarray,
    recipient_id: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    recipient_keys = {
        (str(partition), str(source), str(example)): index
        for index, (partition, source, example) in enumerate(
            zip(recipient_partition, recipient_source, recipient_id, strict=True)
        )
    }
    donor_indices: list[int] = []
    recipient_indices: list[int] = []
    for index, key in enumerate(zip(donor_partition, donor_source, donor_id, strict=True)):
        normalized = tuple(str(value) for value in key)
        if normalized in recipient_keys:
            donor_indices.append(index)
            recipient_indices.append(recipient_keys[normalized])
    if not donor_indices:
        raise ValueError("the records contain no paired examples")
    return np.asarray(donor_indices), np.asarray(recipient_indices)


def _select_layer(activations: np.ndarray, layer: int, label: str) -> np.ndarray:
    if activations.ndim == 2:
        if layer not in (-1, 0):
            raise ValueError(f"{label} has one activation matrix; layer {layer} is unavailable")
        return activations
    if activations.ndim != 3:
        raise ValueError(f"{label} activations must have two or three dimensions")
    try:
        return activations[:, layer, :]
    except IndexError as error:
        raise ValueError(f"{label} layer {layer} is unavailable") from error


def run(
    donor_path: Path,
    recipient_path: Path,
    output_path: Path,
    rank: int,
    donor_layer: int = -1,
    recipient_layer: int = -1,
) -> dict[str, object]:
    donor, donor_partition, donor_source, donor_id = _load_record(donor_path)
    recipient, recipient_partition, recipient_source, recipient_id = _load_record(recipient_path)
    donor_indices, recipient_indices = _paired_indices(
        donor_partition,
        donor_source,
        donor_id,
        recipient_partition,
        recipient_source,
        recipient_id,
    )
    donor = _select_layer(donor[donor_indices], donor_layer, "donor")
    recipient = _select_layer(recipient[recipient_indices], recipient_layer, "recipient")
    partition = donor_partition[donor_indices].astype(str)
    source = donor_source[donor_indices].astype(str)

    fit_mask = partition == "fit"
    score_mask = partition == "score"
    if not fit_mask.any() or not score_mask.any():
        raise ValueError("paired records require non-empty fit and score partitions")
    fit = fit_map(donor[fit_mask], recipient[fit_mask], rank)

    per_source = {}
    for source_id in sorted(set(source[score_mask])):
        mask = score_mask & (source == source_id)
        per_source[source_id] = score_map(fit, donor[mask], recipient[mask])
    result: dict[str, object] = {
        "artifact": "anarres_representation_alignment_result_v1",
        "donor_layer": donor_layer,
        "recipient_layer": recipient_layer,
        "rank": int(fit.rotation.shape[0]),
        "fit_examples": int(fit_mask.sum()),
        "score_examples": int(score_mask.sum()),
        "aggregate": score_map(fit, donor[score_mask], recipient[score_mask]),
        "sources": per_source,
    }
    output_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--donor", type=Path, required=True)
    parser.add_argument("--recipient", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rank", type=int, default=128)
    parser.add_argument("--donor-layer", type=int, default=-1)
    parser.add_argument("--recipient-layer", type=int, default=-1)
    args = parser.parse_args()
    run(args.donor, args.recipient, args.output, args.rank, args.donor_layer, args.recipient_layer)


if __name__ == "__main__":
    main()
