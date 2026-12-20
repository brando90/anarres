#!/usr/bin/env python3
"""Extract deterministic residual-stream summaries with Marin's Grug model."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from skyrl_train.models.grug_moe import GrugMoeForCausalLM
from transformers import AutoTokenizer


def load_panel(path: Path) -> list[dict[str, str]]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    required = {"partition", "source_id", "example_id", "text"}
    for index, row in enumerate(rows):
        missing = required.difference(row)
        if missing:
            raise ValueError(f"panel row {index} is missing {sorted(missing)}")
    return rows


def summarize_hidden_states(
    hidden_states: tuple[torch.Tensor, ...], attention_mask: torch.Tensor, final_tokens: int
) -> np.ndarray:
    summaries = []
    for state in hidden_states:
        rows = []
        for batch_index in range(state.shape[0]):
            length = int(attention_mask[batch_index].sum().item())
            start = max(0, length - final_tokens)
            rows.append(state[batch_index, start:length].float().mean(dim=0))
        summaries.append(torch.stack(rows).cpu())
    return torch.stack(summaries, dim=1).numpy()


def extract(
    *,
    model_id: str,
    revision: str,
    tokenizer_id: str,
    tokenizer_revision: str,
    panel_path: Path,
    output_path: Path,
    batch_size: int,
    maximum_tokens: int,
    final_tokens: int,
    verify_repeatability: bool,
) -> dict[str, object]:
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_id, revision=tokenizer_revision)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = (
        GrugMoeForCausalLM.from_pretrained(
            model_id,
            revision=revision,
            torch_dtype=torch.bfloat16,
            attn_implementation="eager",
        )
        .eval()
        .cuda()
    )
    rows = load_panel(panel_path)
    activation_batches = []
    first_summary = None
    with torch.inference_mode():
        for start in range(0, len(rows), batch_size):
            batch = rows[start : start + batch_size]
            tokens = tokenizer(
                [row["text"] for row in batch],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=maximum_tokens,
            )
            input_ids = tokens["input_ids"].cuda()
            attention_mask = tokens["attention_mask"].cuda()
            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=True,
                use_cache=False,
                return_dict=True,
                logits_to_keep=1,
            )
            if outputs.hidden_states is None:
                raise RuntimeError("the Grug runtime did not return hidden states")
            summary = summarize_hidden_states(outputs.hidden_states, attention_mask, final_tokens)
            if first_summary is None:
                first_summary = summary
                if verify_repeatability:
                    repeated = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        output_hidden_states=True,
                        use_cache=False,
                        return_dict=True,
                        logits_to_keep=1,
                    )
                    if repeated.hidden_states is None:
                        raise RuntimeError("the repeated Grug forward omitted hidden states")
                    repeated_summary = summarize_hidden_states(
                        repeated.hidden_states, attention_mask, final_tokens
                    )
                    if not np.array_equal(summary, repeated_summary):
                        maximum_difference = float(np.max(np.abs(summary - repeated_summary)))
                        raise RuntimeError(
                            "hidden-state extraction is not byte-deterministic; "
                            f"maximum absolute difference={maximum_difference}"
                        )
            activation_batches.append(summary)
    activations = np.concatenate(activation_batches, axis=0)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        activations=activations,
        partition=np.asarray([row["partition"] for row in rows]),
        source_id=np.asarray([row["source_id"] for row in rows]),
        example_id=np.asarray([row["example_id"] for row in rows]),
    )
    result: dict[str, object] = {
        "artifact": "anarres_grug_activation_record_v1",
        "model_id": model_id,
        "revision": revision,
        "tokenizer_id": tokenizer_id,
        "tokenizer_revision": tokenizer_revision,
        "panel_sha256": hashlib.sha256(panel_path.read_bytes()).hexdigest(),
        "examples": len(rows),
        "hidden_state_count": int(activations.shape[1]),
        "hidden_size": int(activations.shape[2]),
        "maximum_tokens": maximum_tokens,
        "final_tokens": final_tokens,
        "repeatability_check": "byte_exact" if verify_repeatability else "not_run",
        "output_sha256": hashlib.sha256(output_path.read_bytes()).hexdigest(),
    }
    output_path.with_suffix(".receipt.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--tokenizer", default="marin-community/marin-tokenizer")
    parser.add_argument("--tokenizer-revision", default="a5ca45f2feb6c959bd87b81689aa7279b5bdcaa2")
    parser.add_argument("--panel", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--maximum-tokens", type=int, default=512)
    parser.add_argument("--final-tokens", type=int, default=32)
    parser.add_argument("--skip-repeatability-check", action="store_true")
    args = parser.parse_args()
    extract(
        model_id=args.model,
        revision=args.revision,
        tokenizer_id=args.tokenizer,
        tokenizer_revision=args.tokenizer_revision,
        panel_path=args.panel,
        output_path=args.output,
        batch_size=args.batch_size,
        maximum_tokens=args.maximum_tokens,
        final_tokens=args.final_tokens,
        verify_repeatability=not args.skip_repeatability_check,
    )


if __name__ == "__main__":
    main()
