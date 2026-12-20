import gzip
import importlib.util
import json
import sys
from pathlib import Path

MODULE_PATH = Path(__file__).with_name("build_paloma_panel.py")
SPEC = importlib.util.spec_from_file_location("build_paloma_panel", MODULE_PATH)
assert SPEC and SPEC.loader
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


def test_selection_is_deterministic_and_seeded() -> None:
    examples = [{"example_id": str(index), "text": f"text {index}"} for index in range(50)]
    first = MODULE.select_examples(examples, source="source", seed=11, count=8)
    repeated = MODULE.select_examples(reversed(examples), source="source", seed=11, count=8)
    different = MODULE.select_examples(examples, source="source", seed=12, count=8)
    assert first == repeated
    assert first != different
    assert len({row["example_id"] for row in first}) == 8


class _IntegerTokenizer:
    eos_token_id = 99

    def __call__(self, text: str, **_kwargs: object) -> dict[str, list[int]]:
        return {"input_ids": [int(value) for value in text.split()]}


def test_token_windows_pack_short_documents_without_overlap(tmp_path: Path) -> None:
    source = tmp_path / "source" / "val"
    source.mkdir(parents=True)
    with gzip.open(source / "part.jsonl.gz", "wt", encoding="utf-8") as stream:
        for text in ("1 2", "3 4 5", "6 7 8", "9"):
            stream.write(json.dumps({"text": text}) + "\n")

    windows = list(
        MODULE.iter_token_windows(
            tmp_path,
            "source",
            "val",
            tokenizer=_IntegerTokenizer(),
            tokens_per_window=4,
        )
    )

    assert [row["token_ids"] for row in windows] == [
        [1, 2, 99, 3],
        [4, 5, 99, 6],
        [7, 8, 99, 9],
    ]
    assert len({row["example_id"] for row in windows}) == len(windows)
