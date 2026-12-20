import importlib.util
import unittest
from pathlib import Path

SCRIPT = Path(__file__).parents[1] / "scripts" / "count_rendered_tokens.py"
SPEC = importlib.util.spec_from_file_location("count_rendered_tokens", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


class FakeTokenizer:
    def apply_chat_template(self, messages, **kwargs):
        del kwargs
        return list(range(sum(len(row["content"].split()) + 1 for row in messages)))


class CountRenderedTokensTest(unittest.TestCase):
    def test_counts_frozen_prompt_and_training_render(self):
        row = {
            "task_id": "task:1",
            "render_sha256": "a" * 64,
            "messages": [
                {"role": "system", "content": "write a note"},
                {"role": "user", "content": "patient is well"},
            ],
            "reference": "normal exam",
        }
        result = MODULE.count_record(FakeTokenizer(), row)
        self.assertEqual(result["prompt_tokens"], 8)
        self.assertEqual(result["training_tokens"], 11)
        self.assertEqual(result["completion_tokens"], 3)
