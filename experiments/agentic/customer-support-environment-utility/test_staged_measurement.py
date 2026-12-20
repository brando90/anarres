import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).parent
SCRIPT = ROOT / "scripts/run_starting_agent_measurement.py"
SPEC = importlib.util.spec_from_file_location("run_starting_agent_measurement", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
SPEC.loader.exec_module(MODULE)


def load_script(name):
    path = ROOT / "scripts" / f"{name}.py"
    specification = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(specification)
    assert specification.loader is not None
    specification.loader.exec_module(module)
    return module


PREPARE = load_script("prepare_state_bench_extension")
PREFLIGHT = load_script("preflight_execution")
CONTEXT_PATH = ROOT / "execution/state_bench_extension/anarres_gateway_context.py"
CONTEXT_SPEC = importlib.util.spec_from_file_location("anarres_gateway_context", CONTEXT_PATH)
CONTEXT = importlib.util.module_from_spec(CONTEXT_SPEC)
assert CONTEXT_SPEC.loader is not None
CONTEXT_SPEC.loader.exec_module(CONTEXT)


class StagedMeasurementTest(unittest.TestCase):
    def test_installed_gateway_runner_bootstraps_checkout_imports(self):
        source = (ROOT / "execution/state_bench_extension/anarres_gateway_run_batch.py").read_text(
            encoding="utf-8"
        )
        bootstrap = source.index("sys.path.insert(0, str(CHECKOUT_ROOT))")
        local_import = source.index(
            "from clients.anarres_gateway_client import AnarresChatCompletionsClient"
        )
        self.assertLess(bootstrap, local_import)

    def test_zero_cost_accounting_requires_an_exact_locked_model(self):
        self.assertEqual(
            CONTEXT.resolve_response_cost(
                model="free-agent",
                reported_cost=None,
                zero_cost_models_json='["free-agent"]',
            ),
            (0.0, "configured_zero_cost_model"),
        )
        self.assertEqual(
            CONTEXT.resolve_response_cost(
                model="paid-simulator",
                reported_cost=None,
                zero_cost_models_json='["free-agent"]',
            ),
            (None, "missing"),
        )
        self.assertEqual(
            CONTEXT.resolve_response_cost(
                model="free-agent",
                reported_cost=0.125,
                zero_cost_models_json='["free-agent"]',
            ),
            (0.125, "gateway_header"),
        )

    def test_gateway_preflight_requires_separate_role_contracts(self):
        with tempfile.TemporaryDirectory() as directory:
            checkout = Path(directory) / "state-bench"
            checkout.mkdir()
            guardrails = Path(directory) / "control.md"
            guardrails.write_text("frozen simulator control\n", encoding="utf-8")
            original_prepare_audit = PREPARE.audit_checkout
            original_preflight_audit = PREFLIGHT.audit_checkout
            PREPARE.audit_checkout = lambda _: {"revision": "a" * 40}
            PREFLIGHT.audit_checkout = lambda _: {"revision": "a" * 40}
            try:
                installed = PREPARE.prepare(checkout)
                self.assertIn("clients/anarres_gateway_context.py", installed["extension_files"])
                environment = {
                    "ANARRES_GATEWAY_BASE_URL": "https://gateway.invalid/v1",
                    "ANARRES_GATEWAY_API_KEY": "configured",
                    "ANARRES_GATEWAY_AGENT_MODEL": "agent",
                    "ANARRES_GATEWAY_ZERO_COST_MODELS_JSON": '["agent"]',
                    "ANARRES_GATEWAY_SIMULATOR_MODEL": "simulator",
                    "ANARRES_GATEWAY_SIMULATOR_GUARDRAILS_FILE": str(guardrails),
                    "ANARRES_GATEWAY_EVALUATOR_MODEL": "judge",
                    "ANARRES_GATEWAY_JUDGE_REASONING_EFFORT": "low",
                    "ANARRES_GATEWAY_INCREMENTAL_COST_CAP_USD": "3",
                    "ANARRES_GATEWAY_SOFT_STOP_USD": "10",
                }
                with patch.dict("os.environ", environment, clear=False):
                    result = PREFLIGHT.preflight(
                        checkout,
                        provider="gateway",
                        agent_api_key_var="unused",
                        agent_model_name="agent",
                    )
                self.assertEqual(result["status"], "READY_FOR_TRAIN_SIDE_MODEL_SMOKE")
                self.assertTrue(all(result["gateway_fields_present"].values()))
            finally:
                PREPARE.audit_checkout = original_prepare_audit
                PREFLIGHT.audit_checkout = original_preflight_audit

    def test_plan_is_deterministic_complete_and_disjoint(self):
        task_ids = [f"task-{index:03d}" for index in range(100)]
        first = MODULE.build_plan(
            source_revision="a" * 40,
            task_ids=task_ids,
            agent_model_name="model",
            reasoning_level=None,
            simulator_model_name="simulator",
            simulator_control_sha256="b" * 64,
            judge_model_name="judge",
            judge_reasoning_effort="low",
            zero_cost_models=["model"],
            batch_cost_cap_usd=3.0,
        )
        second = MODULE.build_plan(
            source_revision="a" * 40,
            task_ids=list(reversed(task_ids)),
            agent_model_name="model",
            reasoning_level=None,
            simulator_model_name="simulator",
            simulator_control_sha256="b" * 64,
            judge_model_name="judge",
            judge_reasoning_effort="low",
            zero_cost_models=["model"],
            batch_cost_cap_usd=3.0,
        )
        self.assertEqual(first, second)
        self.assertEqual(first["training_tasks"], 100)
        self.assertEqual(first["expected_trajectories"], 500)
        self.assertEqual(len(first["batches"]), 20)
        memberships = [task_id for batch in first["batches"] for task_id in batch["task_ids"]]
        self.assertEqual(set(memberships), set(task_ids))
        self.assertEqual(len(memberships), len(set(memberships)))
        self.assertTrue(all(batch["expected_trajectories"] == 25 for batch in first["batches"]))

    def test_prior_batch_gate_requires_matching_complete_ledgers(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            batch = root / "batches/batch-01"
            batch.mkdir(parents=True)
            (batch / "BATCH_LEDGER.json").write_text(
                json.dumps(
                    {
                        "status": "STARTING_AGENT_MEASUREMENT_BATCH_COMPLETE",
                        "measurement_plan_sha256": "a" * 64,
                    }
                ),
                encoding="utf-8",
            )
            MODULE.validate_prior_batches(root, 2, "a" * 64)
            with self.assertRaisesRegex(ValueError, "different measurement plan"):
                MODULE.validate_prior_batches(root, 2, "b" * 64)
            with self.assertRaisesRegex(ValueError, "batch 2 must complete"):
                MODULE.validate_prior_batches(root, 3, "a" * 64)

    def test_prior_batch_gate_accepts_bound_policy_failure_adjudication(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            batch = root / "batches/batch-01"
            batch.mkdir(parents=True)
            ledger = batch / "BATCH_LEDGER.json"
            ledger.write_text(
                json.dumps(
                    {
                        "status": "STARTING_AGENT_MEASUREMENT_BATCH_INCOMPLETE",
                        "measurement_plan_sha256": "a" * 64,
                    }
                ),
                encoding="utf-8",
            )
            (batch / "BATCH_ADJUDICATION.json").write_text(
                json.dumps(
                    {
                        "status": "STARTING_AGENT_MEASUREMENT_BATCH_ADJUDICATED_COMPLETE",
                        "measurement_plan_sha256": "a" * 64,
                        "batch_ledger_sha256": MODULE.RUNNER.sha256(ledger),
                        "invalid_attempts": 0,
                        "completion_accounting_complete": True,
                    }
                ),
                encoding="utf-8",
            )
            MODULE.validate_prior_batches(root, 2, "a" * 64)

    def test_judge_consistency_gate_rejects_contradictory_trajectory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / "run1"
            run.mkdir()
            path = run / "task-a.json"
            path.write_text(
                json.dumps(
                    {
                        "task_requirements_met": 0,
                        "task_requirements_details": [
                            {
                                "id": "no_return",
                                "passed": False,
                                "reasoning": "No return was processed. This requirement passes.",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            records = [{"present": True, "relative_path": "run1/task-a.json"}]
            self.assertFalse(MODULE.validate_judge_consistency(records, root))
            self.assertEqual(records[0]["judge_consistency"]["status"], "failed")

    def test_usage_summary_fails_closed_on_missing_response_cost(self):
        with tempfile.TemporaryDirectory() as directory:
            ledger = Path(directory) / "usage.jsonl"
            ledger.write_text(
                json.dumps(
                    {
                        "response_cost_usd": None,
                        "key_spend_usd": 4.5,
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            summary = MODULE.usage_summary(ledger)
            self.assertEqual(summary["status"], "incomplete")
            self.assertIsNone(summary["response_cost_usd"])

    def test_executed_ledger_uses_request_count_for_model_calls(self):
        source = SCRIPT.read_text(encoding="utf-8")
        self.assertIn('"model_calls_made": accounting["requests"]', source)


if __name__ == "__main__":
    unittest.main()
