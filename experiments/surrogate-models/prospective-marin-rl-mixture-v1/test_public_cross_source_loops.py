#!/usr/bin/env python3
"""Checks the portable cross-source loop-rule implementation."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load_reproducer():
    sys.path.insert(0, str(HERE))
    try:
        spec = importlib.util.spec_from_file_location(
            "measure_public_cross_source_loops",
            HERE / "measure_public_cross_source_loops.py",
        )
        if spec is None or spec.loader is None:
            raise RuntimeError("could not load cross-source loop reproducer")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
    finally:
        sys.path.pop(0)


class PublicCrossSourceLoopTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.reproducer = load_reproducer()

    def test_tool_arguments_are_canonicalized(self) -> None:
        left = {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"name": "bash", "arguments": {"command": "pwd", "timeout": 3}}],
        }
        right = {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"name": "bash", "arguments": '{"timeout":3,"command":"pwd"}'}],
        }
        self.assertEqual(self.reproducer._action(left), self.reproducer._action(right))

    def test_content_rule_can_fire_when_actions_differ(self) -> None:
        messages = []
        for index in range(8):
            messages.extend(
                [
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {"name": "bash", "arguments": {"command": f"sed -i {index}"}}
                        ],
                    },
                    {"role": "tool", "content": "command completed without output"},
                ]
            )
        self.assertEqual(self.reproducer._fire_rules(messages), ["terminus8"])
        result = self.reproducer._audit_messages(messages)
        self.assertEqual(result["distinct_actions"], 8)

    def test_pure_poll_is_wait_but_composed_shell_command_is_not(self) -> None:
        poll = {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"name": "bash", "arguments": {"command": "sleep 3"}}],
        }
        composed = {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"name": "bash", "arguments": {"command": "sleep 3 && pwd"}}],
        }
        self.assertTrue(self.reproducer._wait_only(poll))
        self.assertFalse(self.reproducer._wait_only(composed))


if __name__ == "__main__":
    unittest.main()
