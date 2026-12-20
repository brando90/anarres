import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).parents[1] / "scripts" / "wild_trace_study.py"
SPEC = importlib.util.spec_from_file_location("wild_trace_study", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def agent_step(function_name, *, error=False):
    return {
        "source": "agent",
        "message": "I will inspect the result.",
        "reasoning_content": "Check the evidence before acting.",
        "tool_calls": [{"function_name": function_name, "arguments": {}}],
        "observation": {
            "results": [
                {
                    "content": "error: failed" if error else "ok",
                    "extra": {"wild": {"error": error}},
                }
            ]
        },
        "extra": {"wild": {"kind": "agent"}},
    }


def test_tool_activity_uses_portable_categories():
    assert MODULE.tool_activity("github_search_code") == "search"
    assert MODULE.tool_activity("str_replace_editor") == "write"
    assert MODULE.tool_activity("browser_click") == "navigate"
    assert MODULE.tool_activity("unknown_vendor_tool") == "other"


def test_prefix_features_use_only_requested_landmark():
    steps = [
        agent_step("read_file"),
        agent_step("edit_file", error=True),
        agent_step("run_tests"),
        agent_step("send_message"),
        agent_step("delete_file"),
    ]
    first = MODULE.prefix_features(steps, 4)
    steps[-1]["message"] = "success reward verdict"
    second = MODULE.prefix_features(steps, 4)

    assert first == second
    assert first["activity_rate:read"] == 0.25
    assert first["activity_rate:write"] == 0.25
    assert first["activity_rate:test"] == 0.25
    assert first["activity_rate:communicate"] == 0.25


def test_demo_and_empty_steps_do_not_enter_landmark():
    demo = agent_step("read_file")
    demo["extra"]["wild"]["is_demo"] = True
    empty = {"source": "agent", "extra": {"wild": {"kind": "agent"}}}
    steps = [demo, empty, agent_step("read_file")]

    assert MODULE.annotatable_agent_steps(steps) == [steps[-1]]
