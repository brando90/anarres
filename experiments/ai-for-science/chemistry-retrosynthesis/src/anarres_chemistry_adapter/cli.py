"""Anarres CLI entry point for the RetroEnv chemistry retrosynthesis subproject."""

from __future__ import annotations

import argparse
import json
import sys
import tomllib
from pathlib import Path
from typing import Any

from anarres.core import SourceManifestError, consume_adapter_invocation, load_source_manifest
from anarres.environments import write_profile_input

from .run_plan import verify_run_plan
from .source import (
    ADAPTER_NAME,
    ADAPTER_VERSION,
    DOMAIN_NAME,
    MEASUREMENT_CONTRACT_ID,
    SOURCE_FORMAT,
    STUDY_ROOT,
    ChemistrySourceError,
    assert_directory_excludes_heldout,
    assert_not_heldout,
    read_json,
    reject_mutable_revision,
    sha256_file,
)

DESCRIPTOR_FLAG = "--anarres-adapter-descriptor"
SUBPROJECT_REL = Path("experiments/ai-for-science/chemistry-retrosynthesis")
EXPECTED_MANIFEST_KEYS = frozenset(
    {
        "schema_version",
        "environment_id",
        "domain",
        "adapter",
        "adapter_version",
        "native_format",
        "source",
    }
)


def adapter_descriptor() -> dict[str, Any]:
    """Return the versioned Anarres adapter descriptor without reading data."""

    return {
        "schema_version": "anarres.adapter-descriptor.v1",
        "name": ADAPTER_NAME,
        "version": ADAPTER_VERSION,
        "protocol_version": 2,
        "domain": DOMAIN_NAME,
        "executable": "anarres-chemistry",
        "profile_schema_versions": ["anarres.environment-profile-input.v1"],
        "capabilities": [
            "profile",
            "retrospective",
            "source-qualification",
            "status",
            "verify",
        ],
        "measurement_contracts": [MEASUREMENT_CONTRACT_ID],
        "source_formats": [SOURCE_FORMAT],
    }


def _discover_study_root() -> Path:
    if (STUDY_ROOT / "SOURCE_AUDIT.json").is_file():
        return STUDY_ROOT
    cwd = Path.cwd()
    assert_not_heldout(cwd)
    resolved_cwd = cwd.resolve()
    candidates = (
        c for base in (resolved_cwd, *resolved_cwd.parents) for c in (base / SUBPROJECT_REL, base)
    )
    return next((c for c in candidates if (c / "SOURCE_AUDIT.json").is_file()), STUDY_ROOT)


def _study_root(explicit: Path | None = None) -> Path:
    if explicit is None:
        return _discover_study_root()
    assert_not_heldout(explicit)
    resolved = explicit.resolve()
    assert_not_heldout(resolved)
    candidate = resolved / SUBPROJECT_REL
    return candidate if candidate.is_dir() else resolved


def _status_from_docs(
    audit: dict[str, Any],
    live: dict[str, Any],
    retro: dict[str, Any],
    proto: dict[str, Any],
) -> dict[str, Any]:
    heldout_accessed = any(
        doc.get("heldout_accessed") is not False for doc in (audit, live, retro, proto)
    )
    return {
        "domain": DOMAIN_NAME,
        "heldout_accessed": heldout_accessed,
        "heldout_sealed_verified": audit["heldout_sealed_verified"],
        "live_qualification_passed": live["all_checks_passed"],
        "retrospective_checkpoints": retro["checkpoint_trajectory_summary"]["total_checkpoints"],
        "prospective_candidates": sorted(proto["candidates"]),
        "prospective_status": proto["status"],
    }


def _status_payload(study_dir: Path) -> dict[str, Any]:
    return _status_from_docs(
        read_json(study_dir / "SOURCE_AUDIT.json"),
        read_json(study_dir / "LIVE_QUALIFICATION.json"),
        read_json(study_dir / "RETROSPECTIVE_BRIDGE.json"),
        read_json(study_dir / "PROSPECTIVE_STUDY_PROTOCOL.json"),
    )


def _require_manifest_text(value: Any, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ChemistrySourceError(f"{field} must be non-empty text")
    return value.strip()


def _validate_remote_manifest(data: dict[str, Any]) -> dict[str, str]:
    source = data.get("source")
    if set(data) != EXPECTED_MANIFEST_KEYS or not isinstance(source, dict):
        raise ChemistrySourceError("environment source manifest has invalid structure")
    if set(source) != {"uri", "revision", "license"}:
        raise ChemistrySourceError("manifest source identity incomplete")
    expected = {
        "schema_version": "anarres.environment-source.v1",
        "adapter": ADAPTER_NAME,
        "adapter_version": ADAPTER_VERSION,
        "domain": DOMAIN_NAME,
        "native_format": SOURCE_FORMAT,
    }
    for key, required_val in expected.items():
        if _require_manifest_text(data[key], key) != required_val:
            raise ChemistrySourceError(f"manifest {key} mismatch")
    env_id = _require_manifest_text(data["environment_id"], "environment_id")
    uri = _require_manifest_text(source["uri"], "source.uri")
    revision = _require_manifest_text(source["revision"], "source.revision")
    license_id = _require_manifest_text(source["license"], "source.license")
    assert_not_heldout(uri)
    reject_mutable_revision(revision)
    return {
        "environment_id": env_id,
        "native_format": SOURCE_FORMAT,
        "source_uri": uri,
        "source_revision": revision,
        "source_license": license_id,
    }


def _read_manifest_toml(manifest_path: Path) -> dict[str, Any]:
    assert_not_heldout(manifest_path)
    if manifest_path.name != "anarres.toml" or not manifest_path.is_file():
        raise ChemistrySourceError(f"environment source manifest is missing: {manifest_path}")
    try:
        return tomllib.loads(manifest_path.read_text(encoding="utf-8"))
    except tomllib.TOMLDecodeError as error:
        raise ChemistrySourceError(f"invalid TOML in manifest: {error}") from error


def _validate_manifest_envelope(manifest_path: Path) -> dict[str, str]:
    data = _read_manifest_toml(manifest_path)
    source = data.get("source")
    raw_uri = source.get("uri") if isinstance(source, dict) else ""
    if isinstance(raw_uri, str) and "://" in raw_uri:
        return _validate_remote_manifest(data)
    try:
        loaded = load_source_manifest(
            manifest_path,
            expected_adapter=ADAPTER_NAME,
            expected_version=ADAPTER_VERSION,
            expected_domain=DOMAIN_NAME,
            accepted_formats=(SOURCE_FORMAT,),
        )
    except SourceManifestError as error:
        raise ChemistrySourceError(str(error)) from error
    reject_mutable_revision(loaded.revision)
    assert_directory_excludes_heldout(loaded.source)
    return {
        "environment_id": loaded.environment_id,
        "native_format": loaded.native_format,
        "source_uri": str(raw_uri).strip(),
        "source_revision": loaded.revision,
        "source_license": loaded.license,
    }


def _verify_pinned_curated_source(target_dir: Path, envelope: dict[str, str]) -> None:
    sources_path = target_dir / "SOURCES.json"
    if not sources_path.is_file():
        raise ChemistrySourceError("source qualification requires SOURCES.json")
    artifacts = read_json(sources_path).get("artifacts", [])
    curated = next((a for a in artifacts if a.get("id") == "LiteFold/RetroEnv-Curated"), None)
    if curated is None:
        raise ChemistrySourceError("SOURCES.json omits the qualified RetroEnv-Curated source")
    expected = {
        "environment_id": "litefold-retroenv-curated-v1",
        "source_uri": _require_manifest_text(curated.get("uri"), "source.uri"),
        "source_revision": _require_manifest_text(curated.get("revision"), "source.revision"),
        "source_license": _require_manifest_text(curated.get("license"), "source.license"),
    }
    actual = {key: envelope.get(key) for key in expected}
    actual["source_revision"] = envelope["source_revision"].removeprefix("hf:")
    if actual != expected:
        raise ChemistrySourceError(
            "manifest environment or source identity does not match SOURCES.json"
        )


def _qualify_payload(study_dir: Path, manifest_path: Path | None = None) -> dict[str, Any]:
    target_dir = study_dir
    envelope: dict[str, str] = {}
    if manifest_path is not None:
        assert_not_heldout(manifest_path)
        resolved_manifest = manifest_path.resolve()
        envelope = _validate_manifest_envelope(resolved_manifest)
        target_dir = resolved_manifest.parent
        _verify_pinned_curated_source(target_dir, envelope)
    audit = read_json(target_dir / "SOURCE_AUDIT.json")
    live = read_json(target_dir / "LIVE_QUALIFICATION.json")
    if audit.get("heldout_accessed") is not False or live.get("heldout_accessed") is not False:
        raise ChemistrySourceError("source qualification violated heldout boundary")
    if not audit.get("heldout_sealed_verified") or not audit.get("non_heldout_checksums_verified"):
        raise ChemistrySourceError("source audit checksum or sealed-split verification failed")
    if live.get("all_checks_passed") is not True:
        raise ChemistrySourceError("live CPU qualification checks did not pass")
    return {
        "status": "qualified",
        "heldout_accessed": False,
        **envelope,
        "source_audit": audit,
        "live_qualification": live,
    }


def _profile_path(directory: Path, filename: str) -> Path:
    if not isinstance(filename, str) or Path(filename).name != filename:
        raise ChemistrySourceError("profile_file must be a filename within its profile directory")
    path = directory / filename
    assert_not_heldout(path)
    if not path.resolve().is_relative_to(directory.resolve()):
        raise ChemistrySourceError("profile_file escapes its profile directory")
    return path


def _export_profiles(study_dir: Path, output_dir: Path, *, force: bool) -> dict[str, Any]:
    assert_not_heldout(output_dir)
    proto = read_json(study_dir / "PROSPECTIVE_STUDY_PROTOCOL.json")
    outputs: list[str] = []
    for name in sorted(proto["candidates"]):
        profile_name = proto["candidates"][name]["profile_file"]
        profile = read_json(_profile_path(study_dir / "PROSPECTIVE_PROFILES", profile_name))
        dest = _profile_path(output_dir, profile_name)
        write_profile_input(dest, profile, force=force)
        outputs.append(str(dest))
    return {
        "status": "exported",
        "profile_count": len(outputs),
        "outputs": outputs,
        "heldout_accessed": False,
    }


def _verify_candidate_profile(study_dir: Path, name: str, candidate: dict[str, Any]) -> str:
    profile_path = _profile_path(study_dir / "PROSPECTIVE_PROFILES", candidate["profile_file"])
    profile = read_json(profile_path)
    attrs = profile.get("attributes", {})
    coords = {item["name"]: item["value"] for item in profile.get("coordinates", [])}
    checks = (
        profile.get("schema_version") == "anarres.environment-profile-input.v1",
        profile.get("environment_id") == name,
        attrs.get("heldout_accessed") is False,
        attrs.get("task_count") == candidate["task_count"],
        attrs.get("membership_sha256") == candidate["membership_sha256"],
        coords == candidate["coordinates"],
    )
    if not all(checks):
        raise ChemistrySourceError(f"profile record {profile_path.name} failed consistency check")
    return f"sha256:{sha256_file(profile_path)}"


def _verify_payload(study_dir: Path) -> dict[str, Any]:
    manifest_file = study_dir / "anarres.toml"
    if manifest_file.is_file():
        envelope = _validate_manifest_envelope(manifest_file.resolve())
        _verify_pinned_curated_source(study_dir, envelope)
    audit = read_json(study_dir / "SOURCE_AUDIT.json")
    live = read_json(study_dir / "LIVE_QUALIFICATION.json")
    retro = read_json(study_dir / "RETROSPECTIVE_BRIDGE.json")
    proto = read_json(study_dir / "PROSPECTIVE_STUDY_PROTOCOL.json")
    expected_files = {name: item["profile_file"] for name, item in proto["candidates"].items()}
    invariants = (
        audit.get("heldout_accessed") is False,
        audit.get("heldout_sealed_verified") is True,
        audit.get("non_heldout_checksums_verified") is True,
        live.get("heldout_accessed") is False,
        live.get("all_checks_passed") is True,
        retro.get("heldout_accessed") is False,
        retro.get("evidence_status") == "retrospective_only",
        proto.get("heldout_accessed") is False,
        bool(proto["candidates"]),
        proto.get("profile_files") == expected_files,
    )
    if not all(invariants):
        raise ChemistrySourceError("study verification invariants failed")
    verify_run_plan(study_dir)
    digests = {
        candidate["profile_file"]: _verify_candidate_profile(study_dir, name, candidate)
        for name, candidate in sorted(proto["candidates"].items())
    }
    return {
        **_status_from_docs(audit, live, retro, proto),
        "status": "pass",
        "profile_digests": digests,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="anarres-chemistry")
    parser.add_argument("--repository", type=Path, default=None)
    parser.add_argument("--json", action="store_true", default=False)
    sub = parser.add_subparsers(dest="command", required=True)
    for cmd in ("status", "qualify-source", "profile", "retrospective", "verify"):
        subparser = sub.add_parser(cmd)
        subparser.add_argument("--repository", type=Path, default=argparse.SUPPRESS)
        subparser.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
        if cmd == "qualify-source":
            subparser.add_argument("--manifest", type=Path, default=None)
        if cmd == "profile":
            subparser.add_argument("--output-dir", type=Path, required=True)
            subparser.add_argument("--force", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    """Execute the Anarres chemistry adapter CLI."""

    raw_args = list(sys.argv[1:] if argv is None else argv)
    if raw_args == [DESCRIPTOR_FLAG]:
        print(json.dumps(adapter_descriptor(), indent=2, sort_keys=True))
        return 0
    try:
        args_list = consume_adapter_invocation(raw_args, expected_name=ADAPTER_NAME)
        parsed = _build_parser().parse_args(args_list)
        study_dir = _study_root(parsed.repository)
        handlers = {
            "status": lambda: _status_payload(study_dir),
            "qualify-source": lambda: _qualify_payload(study_dir, parsed.manifest),
            "profile": lambda: _export_profiles(study_dir, parsed.output_dir, force=parsed.force),
            "retrospective": lambda: read_json(study_dir / "RETROSPECTIVE_BRIDGE.json"),
            "verify": lambda: _verify_payload(study_dir),
        }
        print(json.dumps(handlers[parsed.command](), indent=2))
        return 0
    except FileExistsError as error:
        print(f"error: output already exists: {error}", file=sys.stderr)
        return 1
    except (ValueError, OSError, KeyError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
