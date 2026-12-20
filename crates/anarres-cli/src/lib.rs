use std::collections::{BTreeMap, BTreeSet};
use std::ffi::OsString;
use std::fs;
use std::fs::OpenOptions;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use clap::{Args, CommandFactory, Parser, Subcommand, ValueEnum};
use clap_complete::{Shell, generate};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

mod adapter;
mod pressure;
mod probe_bundle;
mod profile;
mod source;
mod ui;

use pressure::{BehavioralPressureReport, PRESSURE_INPUT_SCHEMA};
use profile::{
    PROFILE_INPUT_SCHEMA, PROFILE_SCHEMA, build_profile, parse_profile, parse_profile_input,
    profile_design_report, profile_human_summary, profile_qualification_json, record_schema,
};

const MANIFEST_SCHEMA: &str = "anarres.environment-manifest.v1";
const DEMO_PROBE: &str = include_str!("../../../examples/environment-processing/probe.json");
const DEMO_ALTERNATIVE_PROBE: &str =
    include_str!("../../../examples/environment-processing/probe-alternative.json");
const STATUSES: [&str; 4] = ["admitted", "reserve", "repair", "quarantine"];
static NEXT_TEMPORARY_FILE: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Parser)]
#[command(
    name = "anarres",
    version,
    about = "Measure, compare, and validate learning environments",
    long_about = "Measure, compare, and validate learning environments.\n\n\
        Built-in commands operate on versioned local records and write no network state.\n\
        Installed adapters run under their own documented contracts.",
    after_help = "Try the complete local workflow:\n  \
        anarres demo\n\n\
        Use your own environment:\n  \
        anarres adapter list\n  \
        anarres adapter doctor <name>\n  \
        anarres init <directory> --adapter <name> --revision <revision> --license <license>\n  \
        anarres inspect <directory>\n  \
        anarres qualify <directory>\n  \
        anarres probe <directory> --policy <id> --policy-revision <revision> --output <measurement>\n\n\
        Turn completed measurements into comparable records:\n  \
        anarres measure <measurement> --output <environment.json>\n  \
        anarres design <environment-a.json> <environment-b.json>\n\n\
        `inspect` reports whether qualification and policy probing are available for the installed adapter.",
    arg_required_else_help = true
)]
struct Cli {
    /// Control color output.
    #[arg(long, global = true, value_enum, default_value_t = ColorMode::Auto)]
    color: ColorMode,
    #[command(subcommand)]
    command: Command,
}

#[derive(Copy, Clone, Debug, Default, ValueEnum)]
enum ColorMode {
    #[default]
    Auto,
    Always,
    Never,
}

impl From<ColorMode> for anstream::ColorChoice {
    fn from(value: ColorMode) -> Self {
        match value {
            ColorMode::Auto => Self::Auto,
            ColorMode::Always => Self::Always,
            ColorMode::Never => Self::Never,
        }
    }
}

#[derive(Debug, Subcommand)]
enum Command {
    /// Run the bundled qualification, measurement, and validation workflow.
    Demo(DemoArgs),
    /// Connect a native environment directory to an installed adapter.
    Init(InitArgs),
    /// Inspect an environment source and its installed adapter.
    Inspect(InspectArgs),
    /// Qualify a native environment or check measured evidence.
    Qualify(InputArgs),
    /// Run a starting-policy probe through the source adapter.
    Probe(ProbeArgs),
    /// Normalize measurements into a content-addressed environment record.
    Measure(MeasureArgs),
    /// Compare measured candidates and audit panel compatibility.
    Design(DesignArgs),
    /// Check supported records and content integrity.
    Validate(ValidateArgs),
    /// Discover, inspect, and run installed domain adapters.
    Adapter(AdapterArgs),
    /// Generate a completion script for a supported shell.
    GenerateShellCompletion(CompletionArgs),
    /// Run an installed domain adapter by name.
    #[command(external_subcommand)]
    External(Vec<OsString>),
}

#[derive(Debug, Args)]
struct DemoArgs {
    /// Destination for the primary example environment record.
    #[arg(short, long, default_value = ".anarres/demo/environment.json")]
    output: PathBuf,
    /// Destination for the comparison environment record.
    #[arg(long)]
    comparison_output: Option<PathBuf>,
    /// Replace an existing output file.
    #[arg(long)]
    force: bool,
}

#[derive(Debug, Args)]
struct InitArgs {
    /// Directory containing the native environment files.
    source: PathBuf,
    /// Installed adapter that understands the native format.
    #[arg(long)]
    adapter: String,
    /// Stable environment identifier; defaults to the directory name.
    #[arg(long)]
    environment_id: Option<String>,
    /// Native format declared by the adapter; inferred when only one is supported.
    #[arg(long)]
    native_format: Option<String>,
    /// Immutable source revision, content digest, or version.
    #[arg(long)]
    revision: String,
    /// SPDX license identifier or documented usage terms.
    #[arg(long)]
    license: String,
    /// Replace an existing anarres.toml manifest.
    #[arg(long)]
    force: bool,
    /// Print a machine-readable report.
    #[arg(long)]
    json: bool,
}

#[derive(Debug, Args)]
struct InspectArgs {
    /// Environment source directory or anarres.toml manifest.
    input: PathBuf,
    /// Print a machine-readable report.
    #[arg(long)]
    json: bool,
}

#[derive(Debug, Args)]
struct ProbeArgs {
    /// Environment source directory or anarres.toml manifest.
    input: PathBuf,
    /// Starting-policy identifier or URI.
    #[arg(long)]
    policy: String,
    /// Immutable policy revision, checkpoint digest, or version.
    #[arg(long)]
    policy_revision: String,
    /// Destination for the adapter's measurement artifact.
    #[arg(short, long)]
    output: PathBuf,
    /// Let the adapter replace an existing output directory.
    #[arg(long)]
    force: bool,
    /// Additional arguments forwarded literally to the source adapter after `--`.
    #[arg(last = true, allow_hyphen_values = true)]
    adapter_arguments: Vec<OsString>,
}

#[derive(Debug, Args)]
struct AdapterArgs {
    #[command(subcommand)]
    command: AdapterCommand,
}

#[derive(Debug, Args)]
struct CompletionArgs {
    /// Shell to generate completions for.
    shell: Shell,
}

#[derive(Debug, Subcommand)]
enum AdapterCommand {
    /// List installed adapters found on PATH.
    List(AdapterListArgs),
    /// Validate an installed adapter and its protocol descriptor.
    Doctor(AdapterDoctorArgs),
    /// Run an installed adapter with explicit arguments.
    Run(AdapterRunArgs),
}

#[derive(Debug, Args)]
struct AdapterListArgs {
    /// Print a machine-readable report.
    #[arg(long)]
    json: bool,
}

#[derive(Debug, Args)]
struct AdapterDoctorArgs {
    /// Installed adapter name.
    name: String,
    /// Print a machine-readable report.
    #[arg(long)]
    json: bool,
}

#[derive(Debug, Args)]
#[command(trailing_var_arg = true, disable_help_flag = true)]
struct AdapterRunArgs {
    /// Installed adapter name.
    name: String,
    /// Arguments passed to the adapter.
    #[arg(num_args = 0.., allow_hyphen_values = true)]
    arguments: Vec<OsString>,
}

#[derive(Debug, Args)]
struct InputArgs {
    /// Environment source, measured evidence, or behavioral-pressure input.
    input: PathBuf,
    /// Print a machine-readable report.
    #[arg(long)]
    json: bool,
}

#[derive(Debug, Args)]
struct MeasureArgs {
    /// Probe-run directory, policy-probe JSON, or environment-profile input.
    input: PathBuf,
    /// Destination for the content-addressed environment record.
    #[arg(short, long)]
    output: PathBuf,
    /// Replace an existing output file.
    #[arg(long)]
    force: bool,
    /// Print the manifest to standard output after writing it.
    #[arg(long)]
    json: bool,
}

#[derive(Debug, Args)]
struct DesignArgs {
    /// Environment manifests or profiles in one candidate panel.
    #[arg(required = true, num_args = 2..)]
    manifests: Vec<PathBuf>,
    /// Print a machine-readable comparison report.
    #[arg(long)]
    json: bool,
}

#[derive(Debug, Args)]
struct ValidateArgs {
    /// Supported inputs, manifests, or profiles to validate.
    #[arg(required = true)]
    records: Vec<PathBuf>,
    /// Print a machine-readable validation report.
    #[arg(long)]
    json: bool,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct ProbeContract {
    group_size: u64,
    views: u64,
    temperature: f64,
    max_new_tokens: u64,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct ProbeGroup {
    task_id: String,
    oracle_passed: bool,
    noop_passed: bool,
    infrastructure_valid: bool,
    rewards: Vec<f64>,
    admitted_advantage_mass: f64,
    generated_action_tokens: u64,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct ProbeInput {
    environment_id: String,
    policy_id: String,
    policy_revision: String,
    source_license: String,
    source_revision: String,
    source_uri: String,
    probe_contract: ProbeContract,
    groups: Vec<ProbeGroup>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
struct Coordinates {
    rho_per_million_tokens: f64,
    effective_coverage: f64,
    total_admitted_advantage_mass: f64,
    generated_action_tokens: u64,
    prompt_count: u64,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct ProcessedGroup {
    task_id: String,
    status: String,
    reason: String,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct EnvironmentManifest {
    schema_version: String,
    environment_id: String,
    policy_id: String,
    policy_revision: String,
    source_license: String,
    source_revision: String,
    source_uri: String,
    probe_contract: ProbeContract,
    status_counts: BTreeMap<String, u64>,
    coordinates: Coordinates,
    groups: Vec<ProcessedGroup>,
    input_digest: String,
    manifest_digest: String,
}

#[derive(Debug)]
struct QualificationReport {
    environment_id: String,
    policy_id: String,
    status_counts: BTreeMap<String, u64>,
    groups: Vec<ProcessedGroup>,
    input_digest: String,
}

struct LoadedProbe {
    probe: ProbeInput,
    digest_input: Value,
    attempt_count: Option<u64>,
}

#[derive(Debug, Serialize)]
struct CandidateSummary {
    environment_id: String,
    path: String,
    rho_per_million_tokens: f64,
    effective_coverage: f64,
    generated_action_tokens: u64,
    admitted: u64,
    reserve: u64,
    repair: u64,
    quarantine: u64,
}

#[derive(Debug, Serialize)]
pub(crate) struct RangeSummary {
    pub(crate) minimum: f64,
    pub(crate) maximum: f64,
}

#[derive(Debug, Serialize)]
struct DesignReport {
    compatible: bool,
    policy_id: String,
    policy_revision: String,
    candidate_count: usize,
    issues: Vec<String>,
    rho_per_million_tokens: RangeSummary,
    effective_coverage: RangeSummary,
    candidates: Vec<CandidateSummary>,
}

#[derive(Debug, Serialize)]
struct ValidationResult {
    path: String,
    record_type: String,
    valid: bool,
    error: Option<String>,
}

pub fn run() -> i32 {
    let cli = Cli::parse();
    ui::configure(cli.color.into());
    match execute(cli.command) {
        Ok(code) => code,
        Err(error) => {
            ui::error(error);
            1
        }
    }
}

fn execute(command: Command) -> Result<i32, String> {
    match command {
        Command::Demo(args) => command_demo(args),
        Command::Init(args) => command_init(args),
        Command::Inspect(args) => command_inspect(args),
        Command::Qualify(args) => command_qualify(args),
        Command::Probe(args) => source::dispatch_probe(
            &args.input,
            &args.policy,
            &args.policy_revision,
            &args.output,
            args.force,
            &args.adapter_arguments,
        ),
        Command::Measure(args) => command_measure(args),
        Command::Design(args) => command_design(args),
        Command::Validate(args) => command_validate(args),
        Command::Adapter(args) => match args.command {
            AdapterCommand::List(args) => adapter::list(args.json),
            AdapterCommand::Doctor(args) => adapter::doctor(&args.name, args.json),
            AdapterCommand::Run(args) => adapter::run(&args.name, &args.arguments),
        },
        Command::GenerateShellCompletion(args) => {
            let mut command = Cli::command();
            generate(args.shell, &mut command, "anarres", &mut io::stdout());
            Ok(0)
        }
        Command::External(mut arguments) => {
            if arguments.is_empty() {
                return Err("missing adapter name".to_owned());
            }
            let name = arguments.remove(0).into_string().map_err(|_| {
                "adapter names must contain valid UTF-8 lowercase letters, digits, and hyphens"
                    .to_owned()
            })?;
            adapter::run(&name, &arguments)
        }
    }
}

fn command_init(args: InitArgs) -> Result<i32, String> {
    let report = source::initialize(
        &args.source,
        args.environment_id.as_deref(),
        &args.adapter,
        args.native_format.as_deref(),
        &args.revision,
        &args.license,
        args.force,
    )?;
    if args.json {
        print_json(&report)?;
    } else {
        ui::title("Environment source");
        ui::success("Initialized", &report.environment_id);
        ui::field("Domain", &report.domain);
        ui::field("Adapter", &report.adapter);
        ui::field("Adapter version", &report.adapter_version);
        ui::field("Native format", &report.native_format);
        ui::field("Manifest", &report.manifest);
        ui::next(&format!(
            "anarres inspect {}",
            shell_quote(Path::new(&report.manifest))
        ));
    }
    Ok(0)
}

fn command_demo(args: DemoArgs) -> Result<i32, String> {
    let comparison_output = args
        .comparison_output
        .unwrap_or_else(|| alternative_demo_path(&args.output));
    if args.output == comparison_output {
        return Err("demo output paths must be different".to_owned());
    }

    let (probe, report, manifest) = build_demo_candidate(DEMO_PROBE)?;
    let (_, _, alternative_manifest) = build_demo_candidate(DEMO_ALTERNATIVE_PROBE)?;
    check_demo_manifest_path(&args.output, &manifest, args.force)?;
    check_demo_manifest_path(&comparison_output, &alternative_manifest, args.force)?;
    ensure_local_anarres_ignore(&args.output, &comparison_output)?;
    write_demo_manifest(&args.output, &manifest, args.force)?;
    write_demo_manifest(&comparison_output, &alternative_manifest, args.force)?;

    for path in [&args.output, &comparison_output] {
        let validation = validate_record(path);
        if !validation.valid {
            return Err(validation
                .error
                .unwrap_or_else(|| format!("{} did not validate", path.display())));
        }
    }

    let panel_paths = vec![args.output.clone(), comparison_output.clone()];
    let panel = design_report(&panel_paths)?;

    ui::title("Anarres demo");
    ui::line(format_args!(
        "Repeated attempts from one starting policy are qualified, measured, and compared."
    ));
    ui::blank();
    ui::title("Input");
    ui::field("Starting policy", &report.policy_id);
    ui::field("Candidates", "2 synthetic alternatives");
    ui::field(
        "Task groups",
        format_args!("{} per candidate", probe.groups.len()),
    );
    ui::field(
        "Group size",
        format_args!("{} attempts", probe.probe_contract.group_size),
    );
    ui::field(
        "Measurements",
        "outcomes, admitted advantage mass, and generated tokens",
    );
    ui::field("Validity", "oracle, no-op, and infrastructure checks");

    ui::blank();
    ui::title("1. Qualify");
    ui::success("Qualified", &report.environment_id);
    ui::field("Admitted", count(&report.status_counts, "admitted"));
    ui::field("Reserve", count(&report.status_counts, "reserve"));
    ui::field("Repair", count(&report.status_counts, "repair"));
    ui::field("Quarantine", count(&report.status_counts, "quarantine"));

    ui::blank();
    ui::title("2. Measure");
    ui::success("Measured", &manifest.environment_id);
    ui::field(
        "Signal density",
        format_args!(
            "{:.4} advantage mass / million generated tokens",
            manifest.coordinates.rho_per_million_tokens
        ),
    );
    ui::field(
        "Effective coverage",
        format_args!("{:.4} (0 to 1)", manifest.coordinates.effective_coverage),
    );
    ui::field(
        "Evidence",
        format_args!(
            "{} eligible task groups, {} generated tokens",
            manifest.coordinates.prompt_count,
            format_integer(manifest.coordinates.generated_action_tokens)
        ),
    );

    ui::blank();
    ui::title("3. Compare");
    print_manifest_design_report(&panel);

    ui::blank();
    ui::title("Artifacts");
    ui::success("Wrote", args.output.display());
    ui::success("Wrote", comparison_output.display());
    ui::success("Validated", "2 content digests");
    ui::next(&format!(
        "anarres design {} {}",
        shell_quote(&args.output),
        shell_quote(&comparison_output)
    ));
    ui::muted("Use your data: anarres adapter list");
    Ok(0)
}

fn build_demo_candidate(
    source: &str,
) -> Result<(ProbeInput, QualificationReport, EnvironmentManifest), String> {
    let raw: Value =
        serde_json::from_str(source).map_err(|error| format!("invalid bundled input: {error}"))?;
    let probe = parse_probe(&raw)?;
    let report = qualify_probe(&probe, &raw)?;
    let manifest = build_manifest(&probe, &raw)?;
    Ok((probe, report, manifest))
}

fn write_demo_manifest(
    path: &Path,
    manifest: &EnvironmentManifest,
    force: bool,
) -> Result<(), String> {
    let output = serde_json::to_vec_pretty(manifest).map_err(|error| error.to_string())?;
    let mut stored_output = output.clone();
    stored_output.push(b'\n');
    if path.exists() && !force {
        let existing = fs::read(path)
            .map_err(|error| format!("could not read {}: {error}", path.display()))?;
        if existing != stored_output {
            return Err(format!(
                "{} already exists with different content\nhint: pass --force to replace it",
                path.display()
            ));
        }
        return Ok(());
    }
    write_atomic(path, &output, force)
}

fn check_demo_manifest_path(
    path: &Path,
    manifest: &EnvironmentManifest,
    force: bool,
) -> Result<(), String> {
    if !path.exists() || force {
        return Ok(());
    }
    let mut expected = serde_json::to_vec_pretty(manifest).map_err(|error| error.to_string())?;
    expected.push(b'\n');
    let existing =
        fs::read(path).map_err(|error| format!("could not read {}: {error}", path.display()))?;
    if existing == expected {
        Ok(())
    } else {
        Err(format!(
            "{} already exists with different content\nhint: pass --force to replace it",
            path.display()
        ))
    }
}

fn ensure_local_anarres_ignore(primary: &Path, comparison: &Path) -> Result<(), String> {
    let working_directory = Path::new(".anarres");
    if !primary.starts_with(working_directory) || !comparison.starts_with(working_directory) {
        return Ok(());
    }
    fs::create_dir_all(working_directory)
        .map_err(|error| format!("could not create .anarres: {error}"))?;
    let ignore = working_directory.join(".gitignore");
    if ignore.exists() {
        return Ok(());
    }
    let mut output = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&ignore)
        .map_err(|error| format!("could not create {}: {error}", ignore.display()))?;
    output
        .write_all(b"*\n")
        .map_err(|error| format!("could not write {}: {error}", ignore.display()))
}

fn shell_quote(path: &Path) -> String {
    let value = path.to_string_lossy();
    if !value.is_empty()
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b"/_-.,:=+@".contains(&byte))
    {
        value.into_owned()
    } else {
        format!("'{}'", value.replace('\'', "'\\''"))
    }
}

fn alternative_demo_path(output: &Path) -> PathBuf {
    let parent = output.parent().unwrap_or_else(|| Path::new("."));
    let stem = output
        .file_stem()
        .and_then(|value| value.to_str())
        .unwrap_or("environment");
    match output.extension().and_then(|value| value.to_str()) {
        Some(extension) => parent.join(format!("{stem}-alternative.{extension}")),
        None => parent.join(format!("{stem}-alternative")),
    }
}

fn command_qualify(args: InputArgs) -> Result<i32, String> {
    if source::locate(&args.input).is_some() {
        return source::dispatch_qualify(&args.input, args.json);
    }
    if probe_bundle::is_bundle(&args.input) {
        let loaded = load_probe(&args.input)?;
        let report = qualify_probe(&loaded.probe, &loaded.digest_input)?;
        if args.json {
            print_json(&json!({
                "environment_id": report.environment_id,
                "policy_id": report.policy_id,
                "status_counts": report.status_counts,
                "groups": report.groups,
                "input_digest": report.input_digest,
                "attempt_count": loaded.attempt_count,
            }))?;
        } else {
            print_probe_qualification(&report, loaded.attempt_count);
        }
        return Ok(0);
    }
    let raw = read_json(&args.input)?;
    match record_schema(&raw) {
        Some(PROFILE_INPUT_SCHEMA) => {
            let input = parse_profile_input(&raw)?;
            let report = profile_qualification_json(&input);
            if args.json {
                print_json(&report)?;
            } else {
                let ready = report["ready"].as_bool().unwrap_or(false);
                if ready {
                    ui::success("Qualified", &input.environment_id);
                } else {
                    ui::warning("Review", &input.environment_id);
                }
                ui::field("Domain", &input.domain);
                ui::field("Subject", &input.subject.id);
                ui::field("Ready", yes_no(ready));
                ui::blank();
                ui::title("Checks");
                ui::line(format_args!(
                    "{:<10} {:<10} {}",
                    "STATUS", "SEVERITY", "CHECK"
                ));
                for check in &input.qualification_checks {
                    ui::line(format_args!(
                        "{:<10} {:<10} {}",
                        check.status, check.severity, check.summary
                    ));
                }
            }
        }
        Some(PRESSURE_INPUT_SCHEMA) => {
            let input = pressure::parse_input(&raw)?;
            let report = pressure::build_report(&input, &raw)?;
            if args.json {
                print_json(&report)?;
            } else {
                print_pressure_report(&report);
            }
        }
        Some(schema) => return Err(format!("qualify does not accept schema_version {schema}")),
        None if looks_like_probe(&raw) => {
            let probe = parse_probe(&raw)?;
            let report = qualify_probe(&probe, &raw)?;
            if args.json {
                print_json(&json!({
                    "environment_id": report.environment_id,
                    "policy_id": report.policy_id,
                    "status_counts": report.status_counts,
                    "groups": report.groups,
                    "input_digest": report.input_digest,
                }))?;
            } else {
                print_probe_qualification(&report, None);
            }
        }
        None => {
            return Err("qualify could not recognize the input record type\n\
                 hint: pass a native source, probe run, policy probe, or environment profile input"
                .to_owned());
        }
    }
    Ok(0)
}

fn command_measure(args: MeasureArgs) -> Result<i32, String> {
    if source::locate(&args.input).is_some() {
        return Err(format!(
            "{} describes a native environment, not completed policy attempts\n\
             hint: run `anarres probe` first, then measure its probe-run output",
            args.input.display()
        ));
    }
    if probe_bundle::is_bundle(&args.input) {
        let loaded = load_probe(&args.input)?;
        let manifest = build_manifest(&loaded.probe, &loaded.digest_input)?;
        let output = serde_json::to_vec_pretty(&manifest).map_err(|error| error.to_string())?;
        write_atomic(&args.output, &output, args.force)?;
        if args.json {
            print_json(&manifest)?;
        } else {
            print_manifest_measurement(&manifest, &args.output, loaded.attempt_count);
        }
        return Ok(0);
    }
    let raw = read_json(&args.input)?;
    match record_schema(&raw) {
        Some(PROFILE_INPUT_SCHEMA) => {
            let input = parse_profile_input(&raw)?;
            let profile = build_profile(&input, &raw)?;
            let output = serde_json::to_vec_pretty(&profile).map_err(|error| error.to_string())?;
            write_atomic(&args.output, &output, args.force)?;
            if args.json {
                print_json(&profile)?;
            } else {
                profile_human_summary(&profile, &args.output);
            }
        }
        Some(schema) => return Err(format!("measure does not accept schema_version {schema}")),
        None if looks_like_probe(&raw) => {
            let probe = parse_probe(&raw)?;
            let manifest = build_manifest(&probe, &raw)?;
            let output = serde_json::to_vec_pretty(&manifest).map_err(|error| error.to_string())?;
            write_atomic(&args.output, &output, args.force)?;
            if args.json {
                print_json(&manifest)?;
            } else {
                print_manifest_measurement(&manifest, &args.output, None);
            }
        }
        None => {
            return Err("measure could not recognize the input record type\n\
                 hint: pass a completed probe run, policy probe, or environment profile input"
                .to_owned());
        }
    }
    Ok(0)
}

fn command_design(args: DesignArgs) -> Result<i32, String> {
    let inspected = args
        .manifests
        .iter()
        .map(|path| read_json(path).map(|raw| (path, raw)))
        .collect::<Result<Vec<_>, _>>()?;
    let kinds = inspected
        .iter()
        .map(|(_, raw)| record_kind(raw))
        .collect::<BTreeSet<_>>();
    if kinds.len() > 1 {
        let inputs = inspected
            .iter()
            .map(|(path, raw)| format!("{} ({})", path.display(), record_kind(raw)))
            .collect::<Vec<_>>()
            .join(", ");
        return Err(format!(
            "design inputs use different record types: {inputs}\n\
             hint: compare environment manifests with manifests or measured environment profiles with profiles"
        ));
    }
    let first = &inspected[0].1;
    if record_schema(first) == Some(PROFILE_INPUT_SCHEMA) {
        return Err(
            "design received environment profile inputs, which are measurements awaiting normalization\n\
             hint: run `anarres measure <profile-input> --output <profile.json>` for each candidate, then compare the resulting profiles"
                .to_owned(),
        );
    }
    if record_schema(first).is_none() {
        return Err("design could not recognize the input record type\n\
             hint: design accepts measured environment manifests or measured environment profiles"
            .to_owned());
    }
    if record_schema(first) == Some(PROFILE_SCHEMA) {
        let report = profile_design_report(&args.manifests)?;
        if args.json {
            print_json(&report)?;
        } else {
            if report.compatible {
                ui::success("Compatible", "candidate panel");
            } else {
                ui::warning("Review", "candidate panel");
            }
            ui::field("Domain", &report.domain);
            ui::field("Subject", &report.subject.id);
            ui::field(
                "Adapter",
                format_args!("{} @ {}", report.producer.id, report.producer.revision),
            );
            ui::field("Contract", &report.measurement_contract.id);
            ui::field("Candidates", report.candidate_count);
            ui::blank();
            ui::title("Candidates");
            ui::line(format_args!("{:<42} {:<8}", "ENVIRONMENT", "READY"));
            for candidate in &report.candidates {
                ui::line(format_args!(
                    "{:<42} {:<8}",
                    truncate(&candidate.environment_id, 42),
                    yes_no(candidate.ready)
                ));
            }
            ui::blank();
            ui::title("Coordinate ranges");
            for (name, span) in &report.coordinate_ranges {
                ui::field(
                    name,
                    format_args!("{:.4} to {:.4}", span.minimum, span.maximum),
                );
            }
            for issue in &report.issues {
                ui::warning("Issue", issue);
            }
        }
        return Ok(if report.compatible { 0 } else { 1 });
    }
    if let Some(schema) = record_schema(first) {
        if schema != MANIFEST_SCHEMA {
            return Err(format!("design does not accept schema_version {schema}"));
        }
    }
    let report = design_report(&args.manifests)?;
    if args.json {
        print_json(&report)?;
    } else {
        print_manifest_design_report(&report);
    }
    Ok(if report.compatible { 0 } else { 1 })
}

fn record_kind(raw: &Value) -> &'static str {
    match record_schema(raw) {
        Some(MANIFEST_SCHEMA) => "environment manifest",
        Some(PROFILE_INPUT_SCHEMA) => "environment profile input",
        Some(PROFILE_SCHEMA) => "environment profile",
        Some(PRESSURE_INPUT_SCHEMA) => "behavioral pressure input",
        Some(_) => "unsupported record",
        None => "unrecognized JSON",
    }
}

fn looks_like_probe(raw: &Value) -> bool {
    raw.get("environment_id").is_some()
        && raw.get("policy_id").is_some()
        && raw.get("probe_contract").is_some()
        && raw.get("groups").is_some()
}

fn command_inspect(args: InspectArgs) -> Result<i32, String> {
    let report = source::inspect(&args.input)?;
    let ready = report.source_valid;
    if args.json {
        print_json(&report)?;
    } else {
        ui::title("Environment source");
        if ready {
            ui::success("Connected", &report.environment_id);
        } else {
            ui::warning("Review", &report.environment_id);
        }
        ui::field("Domain", &report.domain);
        ui::field("Adapter", &report.adapter);
        ui::field("Adapter version", &report.required_adapter_version);
        ui::field("Native format", &report.native_format);
        ui::field("Source", &report.source_uri);
        ui::field("Revision", &report.source_revision);
        ui::field("License", &report.source_license);
        ui::field("Can qualify", yes_no(report.can_qualify));
        ui::field("Can probe", yes_no(report.can_probe));
        ui::field("Native files", "not checked until qualification");
        for issue in &report.issues {
            ui::warning("Issue", issue);
        }
        if report.qualification_ready {
            ui::next(&format!(
                "anarres qualify {}",
                shell_quote(Path::new(&report.manifest))
            ));
        } else if ready {
            ui::warning(
                "Next",
                "install an adapter release with source-qualification support",
            );
        }
    }
    Ok(if ready { 0 } else { 1 })
}

fn print_manifest_design_report(report: &DesignReport) {
    if report.compatible {
        ui::success("Compatible", "candidate panel");
    } else {
        ui::warning("Review", "candidate panel");
    }
    ui::field("Policy", &report.policy_id);
    ui::field("Revision", &report.policy_revision);
    ui::field("Candidates", report.candidate_count);
    ui::blank();
    ui::line(format_args!(
        "{:<24} {:>12} {:>10} {:>9} {:>8}",
        "ENVIRONMENT", "SIGNAL / 1M", "COVERAGE", "ADMITTED", "REPAIR"
    ));
    for candidate in &report.candidates {
        ui::line(format_args!(
            "{:<24} {:>12.4} {:>10.4} {:>9} {:>8}",
            truncate(&candidate.environment_id, 24),
            candidate.rho_per_million_tokens,
            candidate.effective_coverage,
            candidate.admitted,
            candidate.repair,
        ));
    }
    ui::blank();
    ui::field(
        "Signal span",
        format_args!(
            "{:.4} to {:.4}",
            report.rho_per_million_tokens.minimum, report.rho_per_million_tokens.maximum
        ),
    );
    ui::field(
        "Coverage",
        format_args!(
            "{:.4} to {:.4}",
            report.effective_coverage.minimum, report.effective_coverage.maximum
        ),
    );
    for issue in &report.issues {
        ui::warning("Issue", issue);
    }
}

fn command_validate(args: ValidateArgs) -> Result<i32, String> {
    let mut results = Vec::with_capacity(args.records.len());
    for path in &args.records {
        results.push(validate_record(path));
    }
    let valid = results.iter().all(|result| result.valid);

    if args.json {
        print_json(&json!({"valid": valid, "records": results}))?;
    } else {
        for result in &results {
            if result.valid {
                ui::success("Valid", &result.record_type);
                ui::field("Path", &result.path);
            } else {
                ui::warning("Invalid", &result.record_type);
                ui::field("Path", &result.path);
                if let Some(error) = &result.error {
                    ui::field("Error", error);
                }
            }
        }
    }
    Ok(if valid { 0 } else { 1 })
}

pub(crate) fn read_json(path: &Path) -> Result<Value, String> {
    let bytes =
        fs::read(path).map_err(|error| format!("could not read {}: {error}", path.display()))?;
    serde_json::from_slice(&bytes)
        .map_err(|error| format!("{} is not valid JSON: {error}", path.display()))
}

fn load_probe(path: &Path) -> Result<LoadedProbe, String> {
    if probe_bundle::is_bundle(path) {
        let loaded = probe_bundle::load(path)?;
        validate_probe(&loaded.probe)?;
        return Ok(LoadedProbe {
            probe: loaded.probe,
            digest_input: loaded.digest_input,
            attempt_count: Some(loaded.attempt_count),
        });
    }
    let raw = read_json(path)?;
    let probe = parse_probe(&raw)?;
    Ok(LoadedProbe {
        probe,
        digest_input: raw,
        attempt_count: None,
    })
}

fn parse_probe(raw: &Value) -> Result<ProbeInput, String> {
    let probe: ProbeInput = serde_json::from_value(raw.clone())
        .map_err(|error| format!("invalid probe input: {error}"))?;
    validate_probe(&probe)?;
    Ok(probe)
}

fn validate_probe(probe: &ProbeInput) -> Result<(), String> {
    require_text("environment_id", &probe.environment_id)?;
    require_text("policy_id", &probe.policy_id)?;
    require_text("policy_revision", &probe.policy_revision)?;
    require_text("source_license", &probe.source_license)?;
    require_text("source_revision", &probe.source_revision)?;
    require_text("source_uri", &probe.source_uri)?;
    if probe.probe_contract.group_size < 2 {
        return Err("probe_contract.group_size must be at least 2".into());
    }
    if probe.probe_contract.views == 0 || probe.probe_contract.max_new_tokens == 0 {
        return Err("probe views and max_new_tokens must be positive".into());
    }
    if !probe.probe_contract.temperature.is_finite() || probe.probe_contract.temperature < 0.0 {
        return Err("probe temperature must be finite and non-negative".into());
    }
    if probe.groups.is_empty() {
        return Err("probe input must contain a non-empty groups list".into());
    }
    let mut task_ids = BTreeSet::new();
    for group in &probe.groups {
        require_text("groups[].task_id", &group.task_id)?;
        if !task_ids.insert(&group.task_id) {
            return Err(format!("duplicate task_id: {}", group.task_id));
        }
        if group.generated_action_tokens == 0 && group.infrastructure_valid {
            return Err(format!(
                "infrastructure-valid group {} must have positive generated_action_tokens",
                group.task_id
            ));
        }
        if !group.admitted_advantage_mass.is_finite() || group.admitted_advantage_mass < 0.0 {
            return Err(format!(
                "group {} has invalid admitted_advantage_mass",
                group.task_id
            ));
        }
        if group.rewards.iter().any(|reward| !reward.is_finite()) {
            return Err(format!("group {} has a non-finite reward", group.task_id));
        }
        if group.infrastructure_valid
            && group.rewards.len() as u64 != probe.probe_contract.group_size
        {
            return Err(format!(
                "group {} has {} rewards; expected group_size {}",
                group.task_id,
                group.rewards.len(),
                probe.probe_contract.group_size
            ));
        }
    }
    Ok(())
}

pub(crate) fn require_text(field: &str, value: &str) -> Result<(), String> {
    if value.trim().is_empty() {
        Err(format!("{field} must not be empty"))
    } else {
        Ok(())
    }
}

fn qualify_probe(probe: &ProbeInput, raw: &Value) -> Result<QualificationReport, String> {
    let mut status_counts = BTreeMap::new();
    let mut groups = Vec::with_capacity(probe.groups.len());
    for group in &probe.groups {
        let (status, reason) = qualify_group(group);
        *status_counts.entry(status.to_owned()).or_insert(0) += 1;
        groups.push(ProcessedGroup {
            task_id: group.task_id.clone(),
            status: status.to_owned(),
            reason: reason.to_owned(),
        });
    }
    Ok(QualificationReport {
        environment_id: probe.environment_id.clone(),
        policy_id: probe.policy_id.clone(),
        status_counts,
        groups,
        input_digest: sha256_digest(raw)?,
    })
}

fn qualify_group(group: &ProbeGroup) -> (&'static str, &'static str) {
    if !group.infrastructure_valid {
        return ("repair", "infrastructure_invalid");
    }
    if !group.oracle_passed {
        return ("quarantine", "oracle_failed");
    }
    if group.noop_passed {
        return ("quarantine", "noop_accepted");
    }
    if group.rewards.is_empty() {
        return ("repair", "missing_rewards");
    }
    let first = group.rewards[0];
    if group.rewards.iter().all(|reward| *reward == first) {
        return ("reserve", "zero_reward_variance");
    }
    ("admitted", "mixed_valid_group")
}

fn compute_coordinates(
    probe: &ProbeInput,
    groups: &[ProcessedGroup],
) -> Result<Coordinates, String> {
    let measured: Vec<&ProbeGroup> = probe
        .groups
        .iter()
        .zip(groups)
        .filter_map(|(group, processed)| {
            matches!(processed.status.as_str(), "admitted" | "reserve").then_some(group)
        })
        .collect();
    if measured.is_empty() {
        return Err("probe produced no scientifically valid groups".into());
    }

    let total_mass: f64 = measured
        .iter()
        .map(|group| group.admitted_advantage_mass)
        .sum();
    let total_tokens: u64 = measured
        .iter()
        .map(|group| group.generated_action_tokens)
        .sum();
    let squared_mass: f64 = measured
        .iter()
        .map(|group| group.admitted_advantage_mass.powi(2))
        .sum();
    let rho = 1_000_000.0 * total_mass / total_tokens as f64;
    let coverage = if squared_mass == 0.0 {
        0.0
    } else {
        total_mass.powi(2) / squared_mass / measured.len() as f64
    };
    if !rho.is_finite() || !coverage.is_finite() {
        return Err("environment coordinates must be finite".into());
    }
    Ok(Coordinates {
        rho_per_million_tokens: rho,
        effective_coverage: coverage,
        total_admitted_advantage_mass: total_mass,
        generated_action_tokens: total_tokens,
        prompt_count: measured.len() as u64,
    })
}

fn build_manifest(probe: &ProbeInput, raw: &Value) -> Result<EnvironmentManifest, String> {
    let report = qualify_probe(probe, raw)?;
    let coordinates = compute_coordinates(probe, &report.groups)?;
    let mut manifest = EnvironmentManifest {
        schema_version: MANIFEST_SCHEMA.to_owned(),
        environment_id: probe.environment_id.clone(),
        policy_id: probe.policy_id.clone(),
        policy_revision: probe.policy_revision.clone(),
        source_license: probe.source_license.clone(),
        source_revision: probe.source_revision.clone(),
        source_uri: probe.source_uri.clone(),
        probe_contract: probe.probe_contract.clone(),
        status_counts: report.status_counts,
        coordinates,
        groups: report.groups,
        input_digest: report.input_digest,
        manifest_digest: String::new(),
    };
    let mut value = serde_json::to_value(&manifest).map_err(|error| error.to_string())?;
    value
        .as_object_mut()
        .ok_or_else(|| "manifest must serialize as an object".to_owned())?
        .remove("manifest_digest");
    manifest.manifest_digest = sha256_digest(&value)?;
    Ok(manifest)
}

fn parse_manifest(raw: &Value) -> Result<EnvironmentManifest, String> {
    let manifest: EnvironmentManifest = serde_json::from_value(raw.clone())
        .map_err(|error| format!("invalid environment manifest: {error}"))?;
    validate_manifest(&manifest, raw)?;
    Ok(manifest)
}

fn validate_manifest(manifest: &EnvironmentManifest, raw: &Value) -> Result<(), String> {
    if manifest.schema_version != MANIFEST_SCHEMA {
        return Err(format!(
            "unsupported schema_version: {}",
            manifest.schema_version
        ));
    }
    require_text("environment_id", &manifest.environment_id)?;
    require_text("policy_id", &manifest.policy_id)?;
    require_text("policy_revision", &manifest.policy_revision)?;
    if !is_digest(&manifest.input_digest) || !is_digest(&manifest.manifest_digest) {
        return Err("input_digest and manifest_digest must be prefixed SHA-256 digests".into());
    }
    if manifest.coordinates.generated_action_tokens == 0 || manifest.coordinates.prompt_count == 0 {
        return Err("manifest coordinates must describe at least one measured group".into());
    }
    if !manifest.coordinates.rho_per_million_tokens.is_finite()
        || manifest.coordinates.rho_per_million_tokens < 0.0
        || !manifest.coordinates.effective_coverage.is_finite()
        || !(0.0..=1.0).contains(&manifest.coordinates.effective_coverage)
    {
        return Err("manifest coordinates are outside their valid ranges".into());
    }

    let mut counts = BTreeMap::new();
    let mut measured = 0_u64;
    let mut task_ids = BTreeSet::new();
    for group in &manifest.groups {
        require_text("groups[].task_id", &group.task_id)?;
        require_text("groups[].reason", &group.reason)?;
        if !STATUSES.contains(&group.status.as_str()) {
            return Err(format!("unsupported group status: {}", group.status));
        }
        if !task_ids.insert(&group.task_id) {
            return Err(format!("duplicate task_id: {}", group.task_id));
        }
        *counts.entry(group.status.clone()).or_insert(0) += 1;
        if matches!(group.status.as_str(), "admitted" | "reserve") {
            measured += 1;
        }
    }
    if counts != manifest.status_counts {
        return Err("status_counts do not match the manifest groups".into());
    }
    if measured != manifest.coordinates.prompt_count {
        return Err("coordinates.prompt_count does not match admitted and reserve groups".into());
    }

    let mut unhashed = raw.clone();
    unhashed
        .as_object_mut()
        .ok_or_else(|| "environment manifest must be a JSON object".to_owned())?
        .remove("manifest_digest");
    let actual = sha256_digest(&unhashed)?;
    if actual != manifest.manifest_digest {
        return Err(format!(
            "manifest digest mismatch: recorded {}, computed {actual}",
            manifest.manifest_digest
        ));
    }
    Ok(())
}

fn design_report(paths: &[PathBuf]) -> Result<DesignReport, String> {
    let mut loaded = Vec::with_capacity(paths.len());
    for path in paths {
        let raw = read_json(path)?;
        loaded.push((path, parse_manifest(&raw)?));
    }
    let first = &loaded[0].1;
    let mut issues = Vec::new();
    let mut environment_ids = BTreeSet::new();
    let mut candidates = Vec::with_capacity(loaded.len());

    for (path, manifest) in &loaded {
        if manifest.policy_id != first.policy_id
            || manifest.policy_revision != first.policy_revision
        {
            issues.push(format!(
                "{} uses a different starting policy",
                manifest.environment_id
            ));
        }
        if manifest.probe_contract != first.probe_contract {
            issues.push(format!(
                "{} uses a different probe contract",
                manifest.environment_id
            ));
        }
        if !environment_ids.insert(&manifest.environment_id) {
            issues.push(format!(
                "duplicate environment_id: {}",
                manifest.environment_id
            ));
        }
        candidates.push(CandidateSummary {
            environment_id: manifest.environment_id.clone(),
            path: path.display().to_string(),
            rho_per_million_tokens: manifest.coordinates.rho_per_million_tokens,
            effective_coverage: manifest.coordinates.effective_coverage,
            generated_action_tokens: manifest.coordinates.generated_action_tokens,
            admitted: count(&manifest.status_counts, "admitted"),
            reserve: count(&manifest.status_counts, "reserve"),
            repair: count(&manifest.status_counts, "repair"),
            quarantine: count(&manifest.status_counts, "quarantine"),
        });
    }
    candidates.sort_by(|left, right| left.environment_id.cmp(&right.environment_id));

    Ok(DesignReport {
        compatible: issues.is_empty(),
        policy_id: first.policy_id.clone(),
        policy_revision: first.policy_revision.clone(),
        candidate_count: candidates.len(),
        rho_per_million_tokens: range(
            candidates
                .iter()
                .map(|candidate| candidate.rho_per_million_tokens),
        ),
        effective_coverage: range(
            candidates
                .iter()
                .map(|candidate| candidate.effective_coverage),
        ),
        issues,
        candidates,
    })
}

fn validate_record(path: &Path) -> ValidationResult {
    let path_text = path.display().to_string();
    if source::locate(path).is_some() {
        return match source::load(path) {
            Ok(_) => ValidationResult {
                path: path_text,
                record_type: "environment source".into(),
                valid: true,
                error: None,
            },
            Err(error) => ValidationResult {
                path: path_text,
                record_type: "environment source".into(),
                valid: false,
                error: Some(error),
            },
        };
    }
    if probe_bundle::is_bundle(path) {
        return match load_probe(path) {
            Ok(_) => ValidationResult {
                path: path_text,
                record_type: "probe run".into(),
                valid: true,
                error: None,
            },
            Err(error) => ValidationResult {
                path: path_text,
                record_type: "probe run".into(),
                valid: false,
                error: Some(error),
            },
        };
    }
    let raw = match read_json(path) {
        Ok(raw) => raw,
        Err(error) => {
            return ValidationResult {
                path: path_text,
                record_type: "unknown".into(),
                valid: false,
                error: Some(error),
            };
        }
    };
    let (record_type, result) = match record_schema(&raw) {
        Some(MANIFEST_SCHEMA) => ("environment manifest", parse_manifest(&raw).map(|_| ())),
        Some(PROFILE_INPUT_SCHEMA) => (
            "environment profile input",
            parse_profile_input(&raw).map(|_| ()),
        ),
        Some(PROFILE_SCHEMA) => ("environment profile", parse_profile(&raw).map(|_| ())),
        Some(PRESSURE_INPUT_SCHEMA) => (
            "behavioral pressure input",
            pressure::parse_input(&raw).map(|_| ()),
        ),
        Some(schema) => (
            "unsupported record",
            Err(format!("unsupported schema_version: {schema}")),
        ),
        None if looks_like_probe(&raw) => ("policy probe", parse_probe(&raw).map(|_| ())),
        None => (
            "unrecognized record",
            Err("unrecognized record type: missing a supported schema_version or policy-probe structure".to_owned()),
        ),
    };
    match result {
        Ok(()) => ValidationResult {
            path: path_text,
            record_type: record_type.into(),
            valid: true,
            error: None,
        },
        Err(error) => ValidationResult {
            path: path_text,
            record_type: record_type.into(),
            valid: false,
            error: Some(error),
        },
    }
}

pub(crate) fn range(values: impl Iterator<Item = f64>) -> RangeSummary {
    values.fold(
        RangeSummary {
            minimum: f64::INFINITY,
            maximum: f64::NEG_INFINITY,
        },
        |current, value| RangeSummary {
            minimum: current.minimum.min(value),
            maximum: current.maximum.max(value),
        },
    )
}

fn count(counts: &BTreeMap<String, u64>, status: &str) -> u64 {
    counts.get(status).copied().unwrap_or(0)
}

pub(crate) fn is_digest(value: &str) -> bool {
    value.len() == 71
        && value.starts_with("sha256:")
        && value[7..]
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

pub(crate) fn sha256_digest(value: &Value) -> Result<String, String> {
    let bytes = serde_json::to_vec(value).map_err(|error| error.to_string())?;
    let digest = Sha256::digest(bytes);
    Ok(format!("sha256:{digest:x}"))
}

fn write_atomic(path: &Path, content: &[u8], force: bool) -> Result<(), String> {
    if path.exists() && !force {
        return Err(format!(
            "{} already exists\nhint: pass --force to replace it",
            path.display()
        ));
    }
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|error| format!("could not create {}: {error}", parent.display()))?;
    }
    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| format!("invalid output path: {}", path.display()))?;
    let sequence = NEXT_TEMPORARY_FILE.fetch_add(1, Ordering::Relaxed);
    let temporary = path.with_file_name(format!(
        ".{file_name}.tmp-{}-{sequence}",
        std::process::id()
    ));
    let mut bytes = content.to_vec();
    bytes.push(b'\n');
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temporary)
        .map_err(|error| format!("could not create {}: {error}", temporary.display()))?;
    if let Err(error) = file.write_all(&bytes).and_then(|()| file.sync_all()) {
        let _ = fs::remove_file(&temporary);
        return Err(format!("could not write {}: {error}", temporary.display()));
    }
    drop(file);

    if force && path.exists() {
        fs::remove_file(path)
            .map_err(|error| format!("could not replace {}: {error}", path.display()))?;
    }
    if let Err(error) = fs::hard_link(&temporary, path) {
        let _ = fs::remove_file(&temporary);
        return Err(format!("could not publish {}: {error}", path.display()));
    }
    fs::remove_file(&temporary)
        .map_err(|error| format!("could not remove {}: {error}", temporary.display()))
}

fn print_json(value: &impl Serialize) -> Result<(), String> {
    let stdout = io::stdout();
    let mut output = stdout.lock();
    serde_json::to_writer_pretty(&mut output, value).map_err(|error| error.to_string())?;
    writeln!(output).map_err(|error| error.to_string())
}

fn print_group_exceptions(groups: &[ProcessedGroup]) {
    let exceptions: Vec<_> = groups
        .iter()
        .filter(|group| matches!(group.status.as_str(), "repair" | "quarantine"))
        .collect();
    if exceptions.is_empty() {
        return;
    }
    ui::blank();
    ui::title("Action required");
    for group in exceptions {
        ui::warning(
            &group.status,
            format_args!("{:<24} {}", group.task_id, group.reason.replace('_', " ")),
        );
    }
}

fn print_pressure_report(report: &BehavioralPressureReport) {
    if report.status == "qualified" {
        ui::success("Qualified", &report.environment_id);
    } else {
        ui::warning(
            "Qualified",
            format_args!("{} with limits", report.environment_id),
        );
    }
    ui::field("Policy", &report.policy_id);
    ui::field("Revision", &report.policy_revision);
    ui::field("Training records", report.data_quality.training_records);
    ui::field("Readout records", report.data_quality.readout_records);
    ui::field(
        "Readout disjoint",
        yes_no(report.data_quality.readout_identity_disjoint_from_training),
    );
    ui::field(
        "Negative control",
        yes_no(report.data_quality.negative_control_present),
    );
    ui::blank();
    ui::title("Behavioral pressure diagnostics");
    ui::line(format_args!(
        "{:<20} {:>8} {:>9} {:>10} {:>10} {:>7}",
        "TRAIT", "ROLE", "RATE", "REINF. GAP", "COND. COV.", "GROUPS"
    ));
    for diagnostic in &report.traits {
        let training_rate = diagnostic
            .training_trait_rate
            .map(|value| format!("{value:.3}"))
            .unwrap_or_else(|| "n/a".to_owned());
        let gap = diagnostic
            .pooled_reinforcement_gap
            .map(|value| format!("{value:+.3}"))
            .unwrap_or_else(|| "n/a".to_owned());
        let conditional = diagnostic
            .mean_within_group_trait_reinforcement_covariance
            .map(|value| format!("{value:+.3}"))
            .unwrap_or_else(|| "n/a".to_owned());
        let role = if diagnostic.role == "negative_control" {
            "control"
        } else {
            &diagnostic.role
        };
        ui::line(format_args!(
            "{:<20} {:>8} {:>9} {:>10} {:>10} {:>3}/{:<3}",
            truncate(&diagnostic.trait_id, 20),
            role,
            training_rate,
            gap,
            conditional,
            diagnostic.mixed_group_count,
            diagnostic.group_count,
        ));
        let precision = diagnostic
            .detector_validation
            .precision
            .map(|value| format!("{value:.3}"))
            .unwrap_or_else(|| "n/a".to_owned());
        let recall = diagnostic
            .detector_validation
            .recall
            .map(|value| format!("{value:.3}"))
            .unwrap_or_else(|| "n/a".to_owned());
        ui::muted(format_args!(
            "Detector {} · {} reviewed · precision {} · recall {}",
            diagnostic.detector_id,
            diagnostic.detector_validation.reviewed_examples,
            precision,
            recall,
        ));
        if diagnostic.possible_context_confounding {
            ui::warning(
                "Context",
                format_args!(
                    "{} changes sign after group conditioning",
                    diagnostic.trait_id
                ),
            );
        }
        if diagnostic.training_unresolved + diagnostic.readout_unresolved > 0 {
            ui::warning(
                "Labels",
                format_args!(
                    "{} excludes {} unresolved labels",
                    diagnostic.trait_id,
                    diagnostic.training_unresolved + diagnostic.readout_unresolved
                ),
            );
        }
    }
    ui::blank();
    ui::title("Interpretation boundary");
    ui::field("Diagnostic only", "yes");
    ui::field("Predicts drift", "no");
    ui::field("Gradient transfer", "not measured");
    ui::muted("Reinforcement gaps describe association under the recorded policy and contract.");
    ui::muted("Trait prediction requires downstream validation or a qualified dynamics model.");
}

fn print_probe_qualification(report: &QualificationReport, attempt_count: Option<u64>) {
    ui::success("Qualified", &report.environment_id);
    ui::field("Policy", &report.policy_id);
    ui::field("Admitted", count(&report.status_counts, "admitted"));
    ui::field("Reserve", count(&report.status_counts, "reserve"));
    ui::field("Repair", count(&report.status_counts, "repair"));
    ui::field("Quarantine", count(&report.status_counts, "quarantine"));
    if let Some(attempt_count) = attempt_count {
        ui::field("Attempts", attempt_count);
    }
    print_group_exceptions(&report.groups);
}

fn print_manifest_measurement(
    manifest: &EnvironmentManifest,
    output: &Path,
    attempt_count: Option<u64>,
) {
    ui::success("Measured", &manifest.environment_id);
    ui::field("Policy", &manifest.policy_id);
    ui::field(
        "Signal density",
        format_args!(
            "{:.4} advantage mass / million generated tokens",
            manifest.coordinates.rho_per_million_tokens
        ),
    );
    ui::field(
        "Effective coverage",
        format_args!("{:.4} (0 to 1)", manifest.coordinates.effective_coverage),
    );
    ui::field(
        "Evidence",
        format_args!(
            "{} eligible task groups, {} generated tokens",
            manifest.coordinates.prompt_count,
            format_integer(manifest.coordinates.generated_action_tokens)
        ),
    );
    if let Some(attempt_count) = attempt_count {
        ui::field("Attempts", attempt_count);
    }
    ui::field("Record", output.display());
    ui::muted(format_args!("Digest  {}", manifest.manifest_digest));
}

fn format_integer(value: u64) -> String {
    let digits = value.to_string();
    let mut formatted = String::with_capacity(digits.len() + digits.len() / 3);
    for (index, character) in digits.chars().enumerate() {
        if index > 0 && (digits.len() - index) % 3 == 0 {
            formatted.push(',');
        }
        formatted.push(character);
    }
    formatted
}

pub(crate) fn yes_no(value: bool) -> &'static str {
    if value { "yes" } else { "no" }
}

fn truncate(value: &str, width: usize) -> String {
    if value.chars().count() <= width {
        return value.to_owned();
    }
    let prefix: String = value.chars().take(width.saturating_sub(1)).collect();
    format!("{prefix}…")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> Value {
        serde_json::from_str(include_str!(
            "../../../examples/environment-processing/probe.json"
        ))
        .expect("fixture is valid JSON")
    }

    #[test]
    fn fixture_matches_reference_coordinates() {
        let raw = fixture();
        let probe = parse_probe(&raw).expect("fixture is a valid probe");
        let manifest = build_manifest(&probe, &raw).expect("manifest builds");
        assert_eq!(manifest.status_counts.get("admitted"), Some(&2));
        assert_eq!(manifest.status_counts.get("reserve"), Some(&1));
        assert_eq!(manifest.status_counts.get("repair"), Some(&1));
        assert_eq!(manifest.status_counts.get("quarantine"), Some(&1));
        assert_eq!(manifest.coordinates.generated_action_tokens, 4_200);
        assert!((manifest.coordinates.rho_per_million_tokens - 833.333_333).abs() < 1e-6);
        assert!((manifest.coordinates.effective_coverage - 0.653_333_333).abs() < 1e-6);
        assert_eq!(
            manifest.input_digest,
            "sha256:6d19bd63a87522223495bfe944d2c2520393ad50a2a45d5539189877631d3856"
        );
        assert_eq!(
            manifest.manifest_digest,
            "sha256:5471a6e0fb121640260770060a3b858f2e31100a66b73eb2210bd59603dd76d9"
        );
    }

    #[test]
    fn infrastructure_failure_is_not_reward_zero() {
        let raw = fixture();
        let probe = parse_probe(&raw).expect("fixture is a valid probe");
        let report = qualify_probe(&probe, &raw).expect("qualification succeeds");
        let failed = report
            .groups
            .iter()
            .find(|group| group.task_id == "math-demo-005")
            .expect("infrastructure fixture is present");
        assert_eq!(failed.status, "repair");
        assert_eq!(failed.reason, "infrastructure_invalid");
    }

    #[test]
    fn manifest_digest_detects_changes() {
        let raw = fixture();
        let probe = parse_probe(&raw).expect("fixture is a valid probe");
        let manifest = build_manifest(&probe, &raw).expect("manifest builds");
        let mut value = serde_json::to_value(manifest).expect("manifest serializes");
        value["coordinates"]["effective_coverage"] = json!(0.1);
        let error = parse_manifest(&value).expect_err("tampering must fail");
        assert!(error.contains("digest mismatch"));
    }

    #[test]
    fn duplicate_tasks_are_rejected() {
        let mut raw = fixture();
        let duplicate = raw["groups"][0].clone();
        raw["groups"].as_array_mut().unwrap().push(duplicate);
        let error = parse_probe(&raw).expect_err("duplicates must fail");
        assert!(error.contains("duplicate task_id"));
    }

    #[test]
    fn raw_attempt_bundle_derives_signal_in_rust() {
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../examples/environment-processing/probe-run");
        let loaded = load_probe(&path).expect("probe-run bundle loads");
        let manifest = build_manifest(&loaded.probe, &loaded.digest_input)
            .expect("raw attempts produce a manifest");
        assert_eq!(loaded.attempt_count, Some(20));
        assert_eq!(manifest.status_counts.get("admitted"), Some(&2));
        assert_eq!(manifest.status_counts.get("reserve"), Some(&1));
        assert_eq!(manifest.status_counts.get("repair"), Some(&1));
        assert_eq!(manifest.status_counts.get("quarantine"), Some(&1));
        assert_eq!(manifest.coordinates.generated_action_tokens, 4_200);
        assert!((manifest.coordinates.total_admitted_advantage_mass - 14.0 / 3.0).abs() < 1e-9);
        assert!((manifest.coordinates.rho_per_million_tokens - 1_111.111_111).abs() < 1e-6);
    }
}
