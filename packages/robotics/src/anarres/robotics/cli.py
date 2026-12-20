"""Command-line entry point for the study-independent robotics adapter."""

from __future__ import annotations

import argparse
import json
import sys
from importlib import import_module
from importlib.metadata import entry_points
from pathlib import Path
from typing import Any

from anarres.core import EnvironmentSource, consume_adapter_invocation, load_source_manifest

from . import planning
from .contract import RoboticsContractError
from .drivers.base import installed_formats, load_driver

ADAPTER_VERSION = "0.6.0"
ADAPTER_COMMANDS = ("probe-source", "qualify-source")
STUDY_COMMAND_GROUP = "anarres.robotics.study_commands"
MEASUREMENT_CONTRACT_GROUP = "anarres.robotics.measurement_contracts"


def study_commands() -> dict[str, str]:
    """Map installed study command names to their handlers without importing them."""

    commands: dict[str, str] = {}
    for entry in entry_points(group=STUDY_COMMAND_GROUP):
        if entry.name in ADAPTER_COMMANDS:
            raise RoboticsContractError(f"study command {entry.name} shadows an adapter command")
        if commands.setdefault(entry.name, entry.value) != entry.value:
            raise RoboticsContractError(f"two studies register the command {entry.name}")
    return commands


def run_study_command(target: str, arguments: list[str]) -> None:
    module_name, _, attribute = target.partition(":")
    getattr(import_module(module_name), attribute)(arguments)


def adapter_descriptor() -> dict[str, Any]:
    """Describe the installed adapter without importing drivers or opening sources.

    `policy-probe` stays undeclared. This stage only plans probes, and RFC 0006
    requires a real native source and runner to pass conformance tests first.
    """

    return {
        "schema_version": "anarres.adapter-descriptor.v1",
        "name": "robotics",
        "version": ADAPTER_VERSION,
        "protocol_version": 2,
        "domain": "robotics",
        "executable": "anarres-robotics",
        "profile_schema_versions": ["anarres.environment-profile-input.v1"],
        "capabilities": sorted({"source-qualification", *study_commands()}),
        "measurement_contracts": sorted(
            {entry.name for entry in entry_points(group=MEASUREMENT_CONTRACT_GROUP)}
        ),
        "source_formats": installed_formats(),
    }


def load_source(manifest: Path) -> EnvironmentSource:
    descriptor = adapter_descriptor()
    return load_source_manifest(
        manifest,
        expected_adapter=descriptor["name"],
        expected_version=descriptor["version"],
        expected_domain=descriptor["domain"],
        accepted_formats=tuple(descriptor["source_formats"]),
    )


def command_qualify_source(args: argparse.Namespace) -> dict[str, Any]:
    """Validate a native source through its driver without running a policy."""

    source = load_source(args.manifest)
    driver = load_driver(source.native_format)
    description = driver.describe(source)
    return {
        "status": "qualified",
        "description": description.to_record(),
        "policy_probe_available": False,
        "training_started": False,
        "candidate_outcomes_opened": False,
    }


def command_probe_source(args: argparse.Namespace) -> dict[str, Any]:
    """Write the probe request and ordered plan. Launches no runner."""

    source = load_source(args.manifest)
    driver = load_driver(source.native_format)
    request = planning.build_request(
        source,
        driver.describe(source),
        driver,
        policy=args.policy,
        policy_revision=args.policy_revision,
        wall_clock_seconds=args.wall_clock_seconds,
    )
    return planning.write_plan(request, args.output.resolve())


def parser() -> argparse.ArgumentParser:
    studies = ", ".join(sorted(study_commands())) or "none installed"
    root = argparse.ArgumentParser(
        prog="anarres-robotics", description=__doc__, epilog=f"Study commands: {studies}"
    )
    commands = root.add_subparsers(dest="command", required=True)

    qualify_source = commands.add_parser(
        "qualify-source", help="Validate a native robotics source through its driver."
    )
    qualify_source.add_argument("--manifest", type=Path, required=True)
    qualify_source.add_argument("--json", action="store_true")
    qualify_source.set_defaults(handler=command_qualify_source)

    probe_source = commands.add_parser(
        "probe-source", help="Plan a starting-policy probe without running it."
    )
    probe_source.add_argument("--manifest", type=Path, required=True)
    probe_source.add_argument("--policy", required=True)
    probe_source.add_argument("--policy-revision", required=True)
    probe_source.add_argument("--output", type=Path, required=True)
    probe_source.add_argument(
        "--wall-clock-seconds",
        type=int,
        default=3600,
        help="Wall-clock limit recorded in the request for a later runner.",
    )
    probe_source.add_argument("--json", action="store_true")
    probe_source.set_defaults(handler=command_probe_source)
    return root


def print_result(value: dict[str, Any], as_json: bool) -> None:
    if as_json:
        print(json.dumps(value, indent=2, sort_keys=True))
        return
    for key, item in value.items():
        label = key.replace("_", " ").title()
        rendered = json.dumps(item, sort_keys=True) if isinstance(item, (dict, list)) else str(item)
        print(f"{label:<32} {rendered}")


def main() -> None:
    raw_arguments = sys.argv[1:]
    if raw_arguments == ["--anarres-adapter-descriptor"]:
        print(json.dumps(adapter_descriptor(), indent=2, sort_keys=True))
        return
    try:
        raw_arguments = consume_adapter_invocation(raw_arguments, expected_name="robotics")
        studies = study_commands()
        if raw_arguments and raw_arguments[0] in studies:
            run_study_command(studies[raw_arguments[0]], raw_arguments)
            return
        arguments = parser().parse_args(raw_arguments)
        output = arguments.handler(arguments)
        print_result(output, arguments.json)
    except (RoboticsContractError, ValueError, OSError, KeyError) as error:
        print(f"error: {error}", file=sys.stderr)
        raise SystemExit(1) from error


if __name__ == "__main__":
    main()
