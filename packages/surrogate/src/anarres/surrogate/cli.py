"""CLI for released cross-domain surrogate evidence and decision boundaries."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

from anarres.core import consume_adapter_invocation


class SurrogateCliError(ValueError):
    """Raised when released surrogate evidence cannot support a command."""


def adapter_descriptor() -> dict[str, Any]:
    return {
        "schema_version": "anarres.adapter-descriptor.v1",
        "name": "surrogate",
        "version": "0.2.0",
        "protocol_version": 2,
        "domain": "cross-domain-environment-utility",
        "executable": "anarres-surrogate",
        "profile_schema_versions": ["anarres.environment-profile-input.v1"],
        "capabilities": ["mochi-replay", "status", "verify"],
        "measurement_contracts": ["anarres.domain-aware-surrogate.v1"],
        "source_formats": [],
    }


def repository_root(explicit: Path | None = None) -> Path:
    starts = [explicit.resolve()] if explicit is not None else [Path.cwd().resolve()]
    for start in starts:
        for candidate in (start, *start.parents):
            if (candidate / "experiments/surrogate-models/README.md").is_file():
                return candidate
    raise SurrogateCliError(
        "Anarres repository not found. Run inside the repository or pass --repository"
    )


def read_object(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise SurrogateCliError(f"required surrogate record is missing: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise SurrogateCliError(f"expected a JSON object in {path}")
    return value


def load_module(path: Path) -> ModuleType:
    specification = importlib.util.spec_from_file_location("anarres_mochi_ftpo_replay", path)
    if specification is None or specification.loader is None:
        raise SurrogateCliError(f"cannot load replay implementation: {path}")
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def surrogate_root(repository: Path) -> Path:
    return repository / "experiments/surrogate-models"


def marin_root(repository: Path) -> Path:
    return surrogate_root(repository) / "prospective-marin-rl-mixture-v1"


def command_status(args: argparse.Namespace) -> dict[str, Any]:
    repository = repository_root(args.repository)
    root = surrogate_root(repository)
    contract = read_object(root / "DOMAIN_AWARE_SURROGATE_CONTRACT.json")
    results = read_object(root / "DOMAIN_RECORD_CONDITIONED_RESULTS.json")
    marin = marin_root(repository)
    readiness = read_object(marin / "MOCHI_DECISION_READINESS.json")
    replay = read_object(marin / "MOCHI_FTPO_RETROSPECTIVE_REPLAY.json")
    next_panel = read_object(marin / "NEXT_MOCHI_SFT_PANEL_PROPOSAL.json")
    return {
        "schema_version": "anarres.surrogate-status.v1",
        "stage": "retrospective_development_with_prospective_gate",
        "frozen_policy_status": contract["status"],
        "development_studies": results["conditions"]["retrieved_history_with_measurements"][
            "studies"
        ],
        "development_pairwise_ordering": results["conditions"][
            "retrieved_history_with_measurements"
        ]["study_macro_pairwise_ordering"],
        "development_normalized_regret": results["conditions"][
            "retrieved_history_with_measurements"
        ]["study_macro_normalized_regret"],
        "mochi_prediction_status": readiness["status"],
        "mochi_retrospective_decision": replay["policy_output"]["decision"],
        "mochi_numeric_prediction": replay["policy_output"]["numeric_prediction"],
        "mochi_next_panel_status": next_panel["status"],
        "mochi_next_panel_candidates": len(next_panel["candidates"]),
        "mochi_next_required_inputs": readiness["missing_before_prediction_freeze"],
    }


def command_mochi_replay(args: argparse.Namespace) -> dict[str, Any]:
    repository = repository_root(args.repository)
    return read_object(marin_root(repository) / "MOCHI_FTPO_RETROSPECTIVE_REPLAY.json")


def command_verify(args: argparse.Namespace) -> dict[str, Any]:
    repository = repository_root(args.repository)
    root = marin_root(repository)
    module = load_module(root / "build_mochi_ftpo_replay.py")
    expected = module.build()
    released = read_object(root / "MOCHI_FTPO_RETROSPECTIVE_REPLAY.json")
    if released != expected:
        raise SurrogateCliError("Mochi FTPO replay is stale")
    files = [
        "MOCHI_DECISION_READINESS.json",
        "MOCHI_FTPO_INPUTS.json",
        "MOCHI_FTPO_PROTECTED_LABELS.json",
        "MOCHI_FTPO_RETROSPECTIVE_REPLAY.json",
        "NEXT_MOCHI_SFT_PANEL_PROPOSAL.json",
    ]
    return {
        "schema_version": "anarres.surrogate-verification.v1",
        "valid": True,
        "artifacts": [{"path": name, "sha256": sha256(root / name)} for name in files],
    }


def print_human(result: dict[str, Any]) -> None:
    schema = result.get("schema_version")
    if schema == "anarres.surrogate-status.v1":
        print("Anarres surrogate")
        print(f"  Stage                 {result['stage']}")
        print(f"  Development studies   {result['development_studies']}")
        print(f"  Pairwise ordering      {result['development_pairwise_ordering']:.1%}")
        print(f"  Normalized regret      {result['development_normalized_regret']:.3f}")
        print(f"  Mochi status           {result['mochi_prediction_status']}")
        print("  Mochi forecast         unavailable; support gate requires abstention")
        print(
            f"  Next panel             {result['mochi_next_panel_candidates']} proposed candidates"
        )
        print("\nNext: anarres surrogate mochi-replay --repository .")
        return
    if schema == "anarres.surrogate-verification.v1":
        print("Surrogate evidence verified")
        print(f"  Artifacts              {len(result['artifacts'])}")
        return
    observed = result["observed_result"]
    policy = result["policy_output"]
    print("Mochi FTPO replay")
    print(f"  Evidence               {result['evidence_class']}")
    print(f"  Decision               {policy['decision']}")
    print(f"  Fallback               {policy['fallback']}")
    print("  Numeric forecast       unavailable")
    print(f"  Correctness change     {observed['trained_candidate_full_credit_change_pp']:+.2f} pp")
    print(f"  Exact-loop change      {observed['trained_candidate_exact_loop_change']:+d}")


def add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--repository", type=Path)
    parser.add_argument("--json", action="store_true")


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(
        prog="anarres surrogate",
        description="Inspect released surrogate evidence, support, and abstention boundaries.",
    )
    commands = result.add_subparsers(dest="command", required=True)
    status = commands.add_parser("status", help="Show released surrogate evidence and stage.")
    add_common(status)
    status.set_defaults(handler=command_status)
    replay = commands.add_parser(
        "mochi-replay", help="Inspect the retrospective Mochi FTPO abstention replay."
    )
    add_common(replay)
    replay.set_defaults(handler=command_mochi_replay)
    verify = commands.add_parser("verify", help="Validate released surrogate evidence.")
    add_common(verify)
    verify.set_defaults(handler=command_verify)
    return result


def main() -> None:
    raw_arguments = sys.argv[1:]
    if raw_arguments == ["--anarres-adapter-descriptor"]:
        print(json.dumps(adapter_descriptor(), indent=2, sort_keys=True))
        return
    try:
        raw_arguments = consume_adapter_invocation(raw_arguments, expected_name="surrogate")
        arguments = parser().parse_args(raw_arguments)
        output = arguments.handler(arguments)
        if arguments.json:
            print(json.dumps(output, indent=2, sort_keys=True))
        else:
            print_human(output)
    except (SurrogateCliError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
