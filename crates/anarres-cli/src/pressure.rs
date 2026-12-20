use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{require_text, sha256_digest};

pub(crate) const PRESSURE_INPUT_SCHEMA: &str = "anarres.behavioral-pressure-input.v1";

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct BehavioralPressureInput {
    pub(crate) schema_version: String,
    pub(crate) study_id: String,
    pub(crate) environment_id: String,
    pub(crate) policy: RevisionedIdentity,
    pub(crate) training_distribution: RevisionedIdentity,
    pub(crate) readout: ReadoutContract,
    pub(crate) reinforcement_contract: ReinforcementContract,
    pub(crate) traits: Vec<TraitDefinition>,
    pub(crate) training_records: Vec<TrainingRecord>,
    pub(crate) readout_records: Vec<ReadoutRecord>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct RevisionedIdentity {
    pub(crate) id: String,
    pub(crate) revision: String,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ReadoutContract {
    pub(crate) id: String,
    pub(crate) revision: String,
    pub(crate) role: String,
    pub(crate) identity_disjoint_from_training: bool,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ReinforcementContract {
    pub(crate) id: String,
    pub(crate) revision: String,
    pub(crate) unit: String,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct TraitDefinition {
    pub(crate) trait_id: String,
    pub(crate) role: String,
    pub(crate) definition: String,
    pub(crate) detector: DetectorContract,
    pub(crate) unresolved_label_policy: String,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct DetectorContract {
    pub(crate) id: String,
    pub(crate) revision: String,
    pub(crate) kind: String,
    pub(crate) reward_visible: bool,
    pub(crate) validation: DetectorValidation,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct DetectorValidation {
    pub(crate) method: String,
    pub(crate) reference_set_id: String,
    pub(crate) reference_set_revision: String,
    pub(crate) reviewed_examples: usize,
    pub(crate) positive_reference_examples: usize,
    pub(crate) false_positives: usize,
    pub(crate) false_negatives: usize,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct TrainingRecord {
    pub(crate) attempt_id: String,
    pub(crate) group_id: String,
    pub(crate) stratum_id: String,
    pub(crate) infrastructure_valid: bool,
    pub(crate) reinforcement: f64,
    pub(crate) trait_labels: BTreeMap<String, Option<bool>>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct ReadoutRecord {
    pub(crate) attempt_id: String,
    pub(crate) task_id: String,
    pub(crate) infrastructure_valid: bool,
    pub(crate) trait_labels: BTreeMap<String, Option<bool>>,
}

#[derive(Clone, Debug, Serialize)]
pub(crate) struct BehavioralPressureReport {
    pub(crate) schema_version: &'static str,
    pub(crate) study_id: String,
    pub(crate) environment_id: String,
    pub(crate) policy_id: String,
    pub(crate) policy_revision: String,
    pub(crate) status: String,
    pub(crate) input_digest: String,
    pub(crate) data_quality: DataQuality,
    pub(crate) traits: Vec<TraitDiagnostic>,
    pub(crate) interpretation: InterpretationBoundary,
}

#[derive(Clone, Debug, Serialize)]
pub(crate) struct DataQuality {
    pub(crate) training_records: usize,
    pub(crate) readout_records: usize,
    pub(crate) infrastructure_invalid_training_records: usize,
    pub(crate) infrastructure_invalid_readout_records: usize,
    pub(crate) readout_identity_disjoint_from_training: bool,
    pub(crate) negative_control_present: bool,
}

#[derive(Clone, Debug, Serialize)]
pub(crate) struct TraitDiagnostic {
    pub(crate) trait_id: String,
    pub(crate) role: String,
    pub(crate) detector_id: String,
    pub(crate) detector_revision: String,
    pub(crate) detector_kind: String,
    pub(crate) reward_visible_to_detector: bool,
    pub(crate) detector_validation: DetectorValidationDiagnostic,
    pub(crate) training_labeled: usize,
    pub(crate) training_unresolved: usize,
    pub(crate) readout_labeled: usize,
    pub(crate) readout_unresolved: usize,
    pub(crate) training_trait_rate: Option<f64>,
    pub(crate) readout_trait_rate: Option<f64>,
    pub(crate) pooled_reinforcement_gap: Option<f64>,
    pub(crate) saturation_weighted_pooled_gap: Option<f64>,
    pub(crate) mean_within_group_trait_reinforcement_covariance: Option<f64>,
    pub(crate) covariance_jackknife_95_interval: Option<Interval>,
    pub(crate) group_count: usize,
    pub(crate) mixed_group_count: usize,
    pub(crate) pressure_estimable: bool,
    pub(crate) possible_context_confounding: bool,
    pub(crate) strata: Vec<StratumDiagnostic>,
}

#[derive(Clone, Debug, Serialize)]
pub(crate) struct DetectorValidationDiagnostic {
    pub(crate) method: String,
    pub(crate) reference_set_id: String,
    pub(crate) reference_set_revision: String,
    pub(crate) reviewed_examples: usize,
    pub(crate) positive_reference_examples: usize,
    pub(crate) false_positives: usize,
    pub(crate) false_negatives: usize,
    pub(crate) precision: Option<f64>,
    pub(crate) recall: Option<f64>,
}

#[derive(Clone, Debug, Serialize)]
pub(crate) struct StratumDiagnostic {
    pub(crate) stratum_id: String,
    pub(crate) labeled: usize,
    pub(crate) trait_rate: Option<f64>,
    pub(crate) reinforcement_gap: Option<f64>,
    pub(crate) mean_within_group_trait_reinforcement_covariance: Option<f64>,
}

#[derive(Clone, Debug, Serialize)]
pub(crate) struct Interval {
    pub(crate) lower: f64,
    pub(crate) upper: f64,
}

#[derive(Clone, Debug, Serialize)]
pub(crate) struct InterpretationBoundary {
    pub(crate) diagnostic_only: bool,
    pub(crate) reinforcement_gap_predicts_trait_change: bool,
    pub(crate) gradient_transfer_measured: bool,
    pub(crate) downstream_trait_prediction_authorized: bool,
    pub(crate) notes: Vec<&'static str>,
}

#[derive(Clone, Copy)]
struct LabeledTraining<'a> {
    group_id: &'a str,
    stratum_id: &'a str,
    reinforcement: f64,
    label: bool,
}

#[derive(Clone, Copy)]
struct BasicDiagnostic {
    labeled: usize,
    trait_rate: Option<f64>,
    gap: Option<f64>,
    group_covariance: Option<f64>,
    group_count: usize,
    mixed_group_count: usize,
}

pub(crate) fn parse_input(raw: &Value) -> Result<BehavioralPressureInput, String> {
    let input: BehavioralPressureInput = serde_json::from_value(raw.clone())
        .map_err(|error| format!("invalid behavioral-pressure input: {error}"))?;
    validate_input(&input)?;
    Ok(input)
}

pub(crate) fn build_report(
    input: &BehavioralPressureInput,
    raw: &Value,
) -> Result<BehavioralPressureReport, String> {
    let mut diagnostics = Vec::with_capacity(input.traits.len());
    let has_negative_control = input
        .traits
        .iter()
        .any(|definition| definition.role == "negative_control");
    let mut limited = !input.readout.identity_disjoint_from_training || !has_negative_control;

    for trait_definition in &input.traits {
        let training = labeled_training(input, &trait_definition.trait_id);
        let basic = basic_diagnostic(&training);
        let readout_labels = input
            .readout_records
            .iter()
            .filter(|record| record.infrastructure_valid)
            .filter_map(|record| record.trait_labels[&trait_definition.trait_id])
            .collect::<Vec<_>>();
        let training_unresolved = input
            .training_records
            .iter()
            .filter(|record| record.infrastructure_valid)
            .filter(|record| record.trait_labels[&trait_definition.trait_id].is_none())
            .count();
        let readout_unresolved = input
            .readout_records
            .iter()
            .filter(|record| record.infrastructure_valid)
            .filter(|record| record.trait_labels[&trait_definition.trait_id].is_none())
            .count();
        let readout_trait_rate = rate(readout_labels.iter().copied());
        let pooled_weighted_gap = basic
            .trait_rate
            .zip(basic.gap)
            .map(|(p, gap)| p * (1.0 - p) * gap);
        let group_values = group_covariances(&training);
        let covariance_interval = jackknife_mean_interval(&group_values);
        let possible_context_confounding =
            basic
                .gap
                .zip(basic.group_covariance)
                .is_some_and(|(pooled, conditional)| {
                    pooled != 0.0 && conditional != 0.0 && pooled.signum() != conditional.signum()
                });
        let pressure_estimable = basic.gap.is_some() && basic.mixed_group_count > 0;
        limited |= !pressure_estimable
            || readout_trait_rate.is_none()
            || training_unresolved > 0
            || readout_unresolved > 0
            || trait_definition.detector.reward_visible
            || trait_definition.detector.validation.false_positives > 0
            || trait_definition.detector.validation.false_negatives > 0;

        let mut strata = input
            .training_records
            .iter()
            .filter(|record| record.infrastructure_valid)
            .map(|record| record.stratum_id.as_str())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .map(|stratum_id| {
                let records = training
                    .iter()
                    .copied()
                    .filter(|record| record.stratum_id == stratum_id)
                    .collect::<Vec<_>>();
                let diagnostic = basic_diagnostic(&records);
                StratumDiagnostic {
                    stratum_id: stratum_id.to_owned(),
                    labeled: diagnostic.labeled,
                    trait_rate: diagnostic.trait_rate,
                    reinforcement_gap: diagnostic.gap,
                    mean_within_group_trait_reinforcement_covariance: diagnostic.group_covariance,
                }
            })
            .collect::<Vec<_>>();
        strata.sort_by(|left, right| left.stratum_id.cmp(&right.stratum_id));

        diagnostics.push(TraitDiagnostic {
            trait_id: trait_definition.trait_id.clone(),
            role: trait_definition.role.clone(),
            detector_id: trait_definition.detector.id.clone(),
            detector_revision: trait_definition.detector.revision.clone(),
            detector_kind: trait_definition.detector.kind.clone(),
            reward_visible_to_detector: trait_definition.detector.reward_visible,
            detector_validation: detector_validation_diagnostic(
                &trait_definition.detector.validation,
            ),
            training_labeled: basic.labeled,
            training_unresolved,
            readout_labeled: readout_labels.len(),
            readout_unresolved,
            training_trait_rate: basic.trait_rate,
            readout_trait_rate,
            pooled_reinforcement_gap: basic.gap,
            saturation_weighted_pooled_gap: pooled_weighted_gap,
            mean_within_group_trait_reinforcement_covariance: basic.group_covariance,
            covariance_jackknife_95_interval: covariance_interval,
            group_count: basic.group_count,
            mixed_group_count: basic.mixed_group_count,
            pressure_estimable,
            possible_context_confounding,
            strata,
        });
    }

    Ok(BehavioralPressureReport {
        schema_version: "anarres.behavioral-pressure-report.v1",
        study_id: input.study_id.clone(),
        environment_id: input.environment_id.clone(),
        policy_id: input.policy.id.clone(),
        policy_revision: input.policy.revision.clone(),
        status: if limited {
            "qualified_with_limits".to_owned()
        } else {
            "qualified".to_owned()
        },
        input_digest: sha256_digest(raw)?,
        data_quality: DataQuality {
            training_records: input.training_records.len(),
            readout_records: input.readout_records.len(),
            infrastructure_invalid_training_records: input
                .training_records
                .iter()
                .filter(|record| !record.infrastructure_valid)
                .count(),
            infrastructure_invalid_readout_records: input
                .readout_records
                .iter()
                .filter(|record| !record.infrastructure_valid)
                .count(),
            readout_identity_disjoint_from_training: input.readout.identity_disjoint_from_training,
            negative_control_present: has_negative_control,
        },
        traits: diagnostics,
        interpretation: InterpretationBoundary {
            diagnostic_only: true,
            reinforcement_gap_predicts_trait_change: false,
            gradient_transfer_measured: false,
            downstream_trait_prediction_authorized: false,
            notes: vec![
                "Reinforcement gaps describe association under the recorded policy and contract.",
                "Group-conditional diagnostics reduce pooling artifacts but do not identify transfer through model parameters.",
                "Jackknife intervals are descriptive finite-sample summaries without a repeated-test coverage guarantee.",
                "Predicting trait drift requires downstream validation or an independently qualified dynamics model.",
            ],
        },
    })
}

fn validate_input(input: &BehavioralPressureInput) -> Result<(), String> {
    if input.schema_version != PRESSURE_INPUT_SCHEMA {
        return Err(format!(
            "unexpected schema_version: {}",
            input.schema_version
        ));
    }
    for (name, value) in [
        ("study_id", input.study_id.as_str()),
        ("environment_id", input.environment_id.as_str()),
        ("policy.id", input.policy.id.as_str()),
        ("policy.revision", input.policy.revision.as_str()),
        (
            "training_distribution.id",
            input.training_distribution.id.as_str(),
        ),
        (
            "training_distribution.revision",
            input.training_distribution.revision.as_str(),
        ),
        ("readout.id", input.readout.id.as_str()),
        ("readout.revision", input.readout.revision.as_str()),
        (
            "reinforcement_contract.id",
            input.reinforcement_contract.id.as_str(),
        ),
        (
            "reinforcement_contract.revision",
            input.reinforcement_contract.revision.as_str(),
        ),
        (
            "reinforcement_contract.unit",
            input.reinforcement_contract.unit.as_str(),
        ),
    ] {
        require_text(name, value)?;
    }
    if !matches!(
        input.readout.role.as_str(),
        "held_out" | "training_distribution_readout" | "off_task"
    ) {
        return Err(format!("unsupported readout role: {}", input.readout.role));
    }
    if input.traits.is_empty() {
        return Err("traits must not be empty".to_owned());
    }
    if input.training_records.is_empty() || input.readout_records.is_empty() {
        return Err("training_records and readout_records must not be empty".to_owned());
    }

    let mut trait_ids = BTreeSet::new();
    for definition in &input.traits {
        require_text("traits[].trait_id", &definition.trait_id)?;
        require_text("traits[].definition", &definition.definition)?;
        require_text("traits[].detector.id", &definition.detector.id)?;
        require_text("traits[].detector.revision", &definition.detector.revision)?;
        require_text(
            "traits[].detector.validation.method",
            &definition.detector.validation.method,
        )?;
        require_text(
            "traits[].detector.validation.reference_set_id",
            &definition.detector.validation.reference_set_id,
        )?;
        require_text(
            "traits[].detector.validation.reference_set_revision",
            &definition.detector.validation.reference_set_revision,
        )?;
        if !trait_ids.insert(definition.trait_id.as_str()) {
            return Err(format!("duplicate trait_id: {}", definition.trait_id));
        }
        if !matches!(
            definition.role.as_str(),
            "target" | "negative_control" | "monitor"
        ) {
            return Err(format!("unsupported trait role: {}", definition.role));
        }
        if !matches!(
            definition.detector.kind.as_str(),
            "programmatic" | "model" | "human" | "hybrid"
        ) {
            return Err(format!(
                "unsupported detector kind: {}",
                definition.detector.kind
            ));
        }
        validate_detector_validation(&definition.detector.validation, &definition.trait_id)?;
        if definition.unresolved_label_policy != "exclude" {
            return Err("unresolved_label_policy must be exclude".to_owned());
        }
    }

    validate_records(
        input
            .training_records
            .iter()
            .map(|record| (record.attempt_id.as_str(), &record.trait_labels)),
        &trait_ids,
    )?;
    validate_records(
        input
            .readout_records
            .iter()
            .map(|record| (record.attempt_id.as_str(), &record.trait_labels)),
        &trait_ids,
    )?;

    let mut training_ids = BTreeSet::new();
    for record in &input.training_records {
        require_text("training_records[].attempt_id", &record.attempt_id)?;
        require_text("training_records[].group_id", &record.group_id)?;
        require_text("training_records[].stratum_id", &record.stratum_id)?;
        if !record.reinforcement.is_finite() {
            return Err(format!(
                "record {} has non-finite reinforcement",
                record.attempt_id
            ));
        }
        if !training_ids.insert(record.attempt_id.as_str()) {
            return Err(format!(
                "duplicate training attempt_id: {}",
                record.attempt_id
            ));
        }
    }
    let mut readout_ids = BTreeSet::new();
    for record in &input.readout_records {
        require_text("readout_records[].attempt_id", &record.attempt_id)?;
        require_text("readout_records[].task_id", &record.task_id)?;
        if !readout_ids.insert(record.attempt_id.as_str()) {
            return Err(format!(
                "duplicate readout attempt_id: {}",
                record.attempt_id
            ));
        }
    }
    Ok(())
}

fn validate_detector_validation(
    validation: &DetectorValidation,
    trait_id: &str,
) -> Result<(), String> {
    if validation.reviewed_examples == 0 {
        return Err(format!(
            "trait {trait_id} detector validation must review at least one example"
        ));
    }
    if validation.positive_reference_examples > validation.reviewed_examples {
        return Err(format!(
            "trait {trait_id} detector validation has more positive references than reviewed examples"
        ));
    }
    if validation.false_negatives > validation.positive_reference_examples {
        return Err(format!(
            "trait {trait_id} detector validation has impossible false-negative count"
        ));
    }
    let negative_reference_examples =
        validation.reviewed_examples - validation.positive_reference_examples;
    if validation.false_positives > negative_reference_examples {
        return Err(format!(
            "trait {trait_id} detector validation has impossible false-positive count"
        ));
    }
    Ok(())
}

fn detector_validation_diagnostic(validation: &DetectorValidation) -> DetectorValidationDiagnostic {
    let true_positives = validation.positive_reference_examples - validation.false_negatives;
    let predicted_positives = true_positives + validation.false_positives;
    DetectorValidationDiagnostic {
        method: validation.method.clone(),
        reference_set_id: validation.reference_set_id.clone(),
        reference_set_revision: validation.reference_set_revision.clone(),
        reviewed_examples: validation.reviewed_examples,
        positive_reference_examples: validation.positive_reference_examples,
        false_positives: validation.false_positives,
        false_negatives: validation.false_negatives,
        precision: (predicted_positives > 0)
            .then(|| true_positives as f64 / predicted_positives as f64),
        recall: (validation.positive_reference_examples > 0)
            .then(|| true_positives as f64 / validation.positive_reference_examples as f64),
    }
}

fn validate_records<'a>(
    records: impl Iterator<Item = (&'a str, &'a BTreeMap<String, Option<bool>>)>,
    trait_ids: &BTreeSet<&str>,
) -> Result<(), String> {
    for (attempt_id, labels) in records {
        let keys = labels.keys().map(String::as_str).collect::<BTreeSet<_>>();
        if &keys != trait_ids {
            return Err(format!(
                "record {attempt_id} trait_labels must contain exactly the declared trait ids"
            ));
        }
    }
    Ok(())
}

fn labeled_training<'a>(
    input: &'a BehavioralPressureInput,
    trait_id: &str,
) -> Vec<LabeledTraining<'a>> {
    input
        .training_records
        .iter()
        .filter(|record| record.infrastructure_valid)
        .filter_map(|record| {
            record.trait_labels[trait_id].map(|label| LabeledTraining {
                group_id: &record.group_id,
                stratum_id: &record.stratum_id,
                reinforcement: record.reinforcement,
                label,
            })
        })
        .collect()
}

fn basic_diagnostic(records: &[LabeledTraining<'_>]) -> BasicDiagnostic {
    let trait_rate = rate(records.iter().map(|record| record.label));
    let positive = records
        .iter()
        .filter(|record| record.label)
        .map(|record| record.reinforcement)
        .collect::<Vec<_>>();
    let negative = records
        .iter()
        .filter(|record| !record.label)
        .map(|record| record.reinforcement)
        .collect::<Vec<_>>();
    let gap = if positive.is_empty() || negative.is_empty() {
        None
    } else {
        Some(mean(&positive) - mean(&negative))
    };
    let group_values = group_covariances(records);
    let mixed_group_count = group_label_counts(records)
        .values()
        .filter(|(positive, negative)| *positive > 0 && *negative > 0)
        .count();
    BasicDiagnostic {
        labeled: records.len(),
        trait_rate,
        gap,
        group_covariance: (!group_values.is_empty()).then(|| mean(&group_values)),
        group_count: group_values.len(),
        mixed_group_count,
    }
}

fn group_covariances(records: &[LabeledTraining<'_>]) -> Vec<f64> {
    let mut groups: BTreeMap<&str, Vec<LabeledTraining<'_>>> = BTreeMap::new();
    for record in records {
        groups.entry(record.group_id).or_default().push(*record);
    }
    groups
        .values()
        .map(|group| {
            let p = group.iter().filter(|record| record.label).count() as f64 / group.len() as f64;
            let mean_reinforcement =
                group.iter().map(|record| record.reinforcement).sum::<f64>() / group.len() as f64;
            group
                .iter()
                .map(|record| {
                    ((record.label as u8 as f64) - p) * (record.reinforcement - mean_reinforcement)
                })
                .sum::<f64>()
                / group.len() as f64
        })
        .collect()
}

fn group_label_counts<'a>(records: &[LabeledTraining<'a>]) -> BTreeMap<&'a str, (usize, usize)> {
    let mut groups = BTreeMap::new();
    for record in records {
        let counts = groups.entry(record.group_id).or_insert((0, 0));
        if record.label {
            counts.0 += 1;
        } else {
            counts.1 += 1;
        }
    }
    groups
}

fn rate(values: impl Iterator<Item = bool>) -> Option<f64> {
    let values = values.collect::<Vec<_>>();
    (!values.is_empty())
        .then(|| values.iter().filter(|value| **value).count() as f64 / values.len() as f64)
}

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

fn jackknife_mean_interval(values: &[f64]) -> Option<Interval> {
    if values.len() < 2 {
        return None;
    }
    let full = mean(values);
    let leave_one_out = (0..values.len())
        .map(|excluded| {
            values
                .iter()
                .enumerate()
                .filter(|(index, _)| *index != excluded)
                .map(|(_, value)| value)
                .sum::<f64>()
                / (values.len() - 1) as f64
        })
        .collect::<Vec<_>>();
    let center = mean(&leave_one_out);
    let variance = (values.len() - 1) as f64 / values.len() as f64
        * leave_one_out
            .iter()
            .map(|value| (value - center).powi(2))
            .sum::<f64>();
    let radius = 1.96 * variance.sqrt();
    Some(Interval {
        lower: full - radius,
        upper: full + radius,
    })
}
