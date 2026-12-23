"""Build a separate preprocessing candidate against the supervisor's frozen package."""

import io
import logging
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.stats import norm

from .geo import IntakeError, open_source
from .pipeline import digest, mapping_columns, write_audit


COHORTS = {"GSE41998": "C1", "GSE20194": "C2", "GSE20271": "C3", "GSE32646": "C4"}
TARGETS = {"er_status": "ER", "pr_status": "PR", "her2_status": "HER2", "pcr_binary": "pCR"}
PROBE_LIST = Path(__file__).with_name("profiles") / "project_probes.txt"
REFERENCE = "TRACE-pCR-main/pCR_data_package/"
LOW_QUALITY = "low-quality array"
MISSING_OUTCOME = "pCR outcome missing"
REPEATED_PATIENT = "extra array from same patient (kept one)"
logger = logging.getLogger(__name__)


def resolve_matrix(folder, study):
    plain = folder / f"{study}_series_matrix.txt"
    compressed = plain.with_suffix(".txt.gz")
    present = [path for path in (plain, compressed) if path.is_file()]
    if len(present) != 1:
        raise IntakeError(f"Place exactly one Series Matrix for {study} in {folder}: {plain.name} or {compressed.name}.")
    return present[0]


def load_reference(path):
    with ZipFile(path) as archive:
        def read(name):
            try:
                with archive.open(REFERENCE + name) as handle:
                    return io.BytesIO(handle.read())
            except KeyError as exc:
                raise IntakeError(f"The supervisor ZIP is missing {REFERENCE}{name}.") from exc

        expression = pd.read_parquet(read("expression.parquet"))
        samples = pd.read_csv(read("samples.csv"), dtype="str", keep_default_na=False)
        exclusions = pd.read_csv(read("samples_all_with_exclusions.csv"), dtype="str", keep_default_na=False)
        mappings = pd.read_csv(read("label_mapping_report.csv"), dtype="str", keep_default_na=False)
    if list(expression.index) != samples["sample_id"].tolist() or not (
        expression.index.is_unique and expression.columns.is_unique
    ):
        raise IntakeError("Reference package has an inconsistent GSM index or duplicate probe IDs.")
    return expression, samples, exclusions, mappings


def source_identifiers(path, study, expected_sha):
    if digest(path) != expected_sha:
        raise IntakeError(f"{study} input changed after agent inspection. Repeat the run on a stable file.")
    with open_source(path) as matrix:
        if matrix.study_id != study:
            raise IntakeError(f"Expected {study} but the Series Matrix declares {matrix.study_id}.")
        return pd.DataFrame(matrix.characteristics).reindex(matrix.metadata_ids), matrix.platforms[0]


def build_sample_rows(study, metadata, validated, platform):
    if study == "GSE41998":
        patient = metadata["ch1/specimen name"].str.split("-").str[0]
        if patient.isna().any() or patient.str.strip().eq("").any():
            raise IntakeError("GSE41998 has missing specimen names. Resolve patient identity before excluding duplicates.")
        treatment = ("AC then " + metadata["ch1/treatment arm"]).mask(metadata["ch1/treatment arm"] == "none", "AC only")
    else:
        patient = pd.Series(metadata.index, index=metadata.index)
        treatment = {
            "GSE20194": lambda: metadata["ch1/treatment code"].replace("NA", pd.NA),
            "GSE20271": lambda: metadata["ch1/treatment received (1=fac, 2=t/fac)"].map({"1": "FAC", "2": "T/FAC"}),
            "GSE32646": lambda: "P-FEC",
        }[study]()
    validated = validated.reindex(metadata.index)
    samples = pd.DataFrame({
        "sample_id": metadata.index, "patient_id": patient,
        "cohort": COHORTS[study], "gse": study, "platform": platform,
    }, index=metadata.index)
    for target, column in TARGETS.items():
        samples[column] = validated[target].replace({"positive": "1", "negative": "0", "": pd.NA}).astype("Int64")
    samples["treatment"] = treatment
    return samples


def low_quality_flags(matrix):
    # Reference workflow: Spearman is Pearson on the within-array ranks.
    ranked = matrix.dropna().rank()
    z = (ranked - ranked.mean()) / ranked.std()
    corr = (z.T @ z).to_numpy(copy=True) / (len(z) - 1)
    np.fill_diagonal(corr, np.nan)
    valid_counts = np.isfinite(corr).sum(axis=1)
    if (valid_counts == 0).any():
        raise IntakeError("Cannot score array quality. At least two arrays with nonconstant observed ranks are required.")
    mean = np.nansum(corr, axis=1) / valid_counts
    center = np.median(mean)
    mad = 1.4826 * np.median(np.abs(mean - center))
    return pd.Series(mean - center < -4 * mad, index=matrix.columns)


def classify_exclusions(samples, low_quality):
    reason = pd.Series("", index=samples.index)
    reason.loc[samples["pCR"].isna()] = MISSING_OUTCOME
    reason.loc[reason.eq("") & low_quality.reindex(samples.index)] = LOW_QUALITY
    remaining = samples.loc[reason.eq(""), "patient_id"]
    reason.loc[remaining[remaining.duplicated()].index] = REPEATED_PATIENT
    return samples.assign(exclusion_reason=reason, include=reason.eq(""))


def summarize_relationship(matrix, cohorts):
    if len(set(cohorts)) < 2:
        return {"status": "not_applicable", "threshold": 0.95}
    probes = matrix.var().nlargest(min(2000, len(matrix.columns))).index
    with np.errstate(invalid="ignore", divide="ignore"):
        correlation = np.corrcoef(matrix.loc[:, probes].to_numpy())
    different = cohorts[:, None] != cohorts[None, :]
    if not np.isfinite(correlation[different]).all():
        return {"status": "unscorable", "maximum": None, "threshold": 0.95}
    correlation[~different] = -np.inf
    row, col = np.unravel_index(correlation.argmax(), correlation.shape)
    peak = float(correlation[row, col])
    return {
        "method": "Pearson on the top 2,000 variable probes, for overlap screening only",
        "maximum": peak, "sample_ids": [matrix.index[row], matrix.index[col]],
        "n_probes": len(probes), "threshold": 0.95, "status": "review" if peak > 0.95 else "below_threshold",
    }


def collect_cohort(study, path, folder, audit, probes):
    validated = pd.read_csv(folder / "samples.tsv", sep="\t", dtype="str", keep_default_na=False).set_index("sample_id")
    matrix = pd.read_csv(folder / "expression.tsv.gz", sep="\t", index_col="feature_id", float_precision="round_trip")
    if validated.index.tolist() != matrix.columns.tolist():
        raise IntakeError(f"{study} GSM order changed after the per-cohort export.")
    metadata, platform = source_identifiers(path, study, audit["input"]["sha256"])
    samples = build_sample_rows(study, metadata, validated, platform)
    samples = classify_exclusions(samples, low_quality_flags(matrix))
    if not probes.isin(matrix.index).all() or matrix.loc[probes].isna().any().any():
        raise IntakeError(f"{study} cannot supply the frozen reference probe list without missing values.")
    ranks = matrix.loc[probes].rank()
    normalized = pd.DataFrame(norm.ppf((ranks.to_numpy() - 0.5) / len(probes)).T.astype("float32"),
                              index=matrix.columns, columns=probes)
    report = []
    for target, column in TARGETS.items():
        raw = validated[mapping_columns(target)[0]].replace("", "<empty>")
        counts = pd.DataFrame({"raw": raw, "mapped": samples[column]}).groupby(["raw", "mapped"], dropna=False).size()
        for (value, mapped), count in counts.items():
            report.append({
                "gse": study, "label": column, "geo_field": audit["applied_mappings"][target]["source_field"].split("/", 1)[1],
                "raw_value": value, "mapped_to": float(mapped) if not pd.isna(mapped) else None, "n_samples": count,
            })
    return samples, normalized, report


def reference_matches(expected, actual):
    actual = actual.astype("str").fillna("").reset_index(drop=True)
    return expected.reset_index(drop=True).equals(actual)


async def preprocess(data_dir, reference, out, run_cohort, *, studies=None, sources=None):
    if out.exists():
        raise IntakeError(f"Output already exists: {out}. Choose a new directory.")
    studies = studies or list(COHORTS)
    unexpected = sorted(set(studies) - COHORTS.keys())
    if unexpected:
        raise IntakeError(f"Studies outside the reference project: {', '.join(unexpected)}.")
    if len(studies) != len(set(studies)):
        raise IntakeError("Select each project cohort at most once.")
    studies = [study for study in COHORTS if study in studies]
    if sources is not None and set(sources) != set(studies):
        raise IntakeError("Provide exactly one bound source per selected cohort.")
    paths = {study: sources[study] if sources is not None else resolve_matrix(data_dir, study) for study in studies}
    reference_tables = load_reference(reference) if reference is not None else None
    probes = pd.Index(PROBE_LIST.read_text(encoding="ascii").splitlines())
    if probes.empty or not probes.is_unique or "" in probes:
        raise IntakeError("The project probe list contains missing or duplicate identifiers.")
    out.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "producer": "TRACE-pCR Preprocessing", "reference": {"file": reference.name, "sha256": digest(reference)} if reference is not None else None,
        "probe_list_sha256": digest(PROBE_LIST),
        "cohorts": {}, "unselected_studies": sorted(set(COHORTS) - set(studies)),
        "cohort_statistics": {},
        "model_execution_authorized": False, "status": "READY_FOR_AUDIT", "review_requests": [],
    }
    with TemporaryDirectory(dir=out.parent) as temp:
        root = Path(temp)
        result = root / "candidate"
        audits = result / "cohort_audits"
        audits.mkdir(parents=True)
        samples, expression, mappings = [], [], []
        for study, path in paths.items():
            logger.info("Starting independent cohort validation: %s.", study)
            staged = root / study
            audit = await run_cohort(path, staged)
            write_audit(audits, audit, f"{study}.json")
            report["cohorts"][study] = {"status": audit["status"], "pcr_raw_counts": audit.get("pcr_raw_counts")}
            report.setdefault("cohort_questions", {})[study] = audit["review_requests"]
            checks = audit["checks"]
            outcome = audit["decision_summary"]["unresolved_outcome_samples"]
            stats = report["cohort_statistics"][study] = {
                "status": audit["status"], "gsm_alignment": checks.get("sample_ids_same_order_in_outputs"),
                "unresolved_at_intake": outcome,
            }
            logger.info("%s mapping validation: %s | applied=%d", study, audit["status"], len(audit.get("applied_mappings", {})))
            if audit["status"] == "BLOCK" or audit["study_id"] != study:
                report["status"] = "BLOCK"
                report["review_requests"].append(f"Resolve {study} integrity issues in its cohort audit.")
                break
            missing = sorted(TARGETS.keys() - audit["applied_mappings"].keys())
            if missing:
                report["status"] = "REVIEW"
                report["review_requests"].append(f"Verify {study} mappings before assembly: {', '.join(missing)}.")
                continue
            try:
                rows, matrix, mapping = collect_cohort(study, path, staged, audit, probes)
            except (IntakeError, KeyError) as exc:
                report["status"] = "BLOCK"
                report["review_requests"].append(f"Cannot assemble {study}. Check its source fields and probes. {exc}")
                break
            samples.append(rows)
            expression.append(matrix)
            mappings.extend(mapping)
            exclusions = rows.loc[~rows["include"], "exclusion_reason"].value_counts().to_dict()
            retained = rows.loc[rows["include"], "pCR"]
            stats.update(
                samples=len(retained), probes=len(matrix.columns), excluded=len(rows) - len(retained),
                exclusions=exclusions, repeated_patient_arrays=exclusions.get(REPEATED_PATIENT, 0),
                expression_missing_cells=0, unresolved_labels=int(retained.isna().sum()),
                labels={str(code): int(n) for code, n in retained.value_counts().items()},
            )
            logger.info("%s aligned to %d probes | arrays=%d exclusions=%s", study, len(matrix.columns), len(rows), exclusions)
        if len(samples) == len(paths):
            logger.info("Assembling %d independently validated cohorts.", len(paths))
            export_candidate(result, report, samples, expression, mappings, reference_tables, studies)
        from .handoff import IntakeManifest
        IntakeManifest.publish(result, report)
        write_audit(result, report)
        if out.exists():
            raise IntakeError(f"Output already exists: {out}. Choose a new directory.")
        result.rename(out)
    return report


def export_candidate(out, report, samples, expression, mappings, reference, studies):
    all_rows = pd.concat(samples)
    if not all_rows.index.is_unique:
        report.update(status="BLOCK", review_requests=["Resolve GSM identifiers reused across study inputs."])
        return
    keep = all_rows.loc[all_rows["include"]].drop(columns=["include", "exclusion_reason"])
    matrix = pd.concat(expression).loc[keep.index]
    matrix.index.name = "sample_id"
    if matrix.empty or not np.isfinite(matrix.to_numpy()).all():
        report.update(status="BLOCK", review_requests=["No eligible finite expression table remained after preprocessing."])
        return
    mapping_table = pd.DataFrame(mappings)
    checks = {"gsm_order_matches": matrix.index.tolist() == keep["sample_id"].tolist()}
    if reference is not None:
        original, ref_samples, ref_exclusions, ref_mappings = reference
        ref_samples = ref_samples.loc[ref_samples["gse"].isin(studies)]
        checks.update(
            samples_match_reference=reference_matches(ref_samples, keep),
            exclusions_match_reference=reference_matches(ref_exclusions.loc[ref_exclusions["gse"].isin(studies)], all_rows),
            label_mapping_report_matches_reference=reference_matches(ref_mappings.loc[ref_mappings["gse"].isin(studies)], mapping_table),
            expression_matches_reference=matrix.equals(original.loc[ref_samples["sample_id"]]),
        )
    overlap = summarize_relationship(matrix, keep["gse"].to_numpy())
    if not all(checks.values()):
        report["review_requests"].append("Candidate differs from the frozen reference. Inspect the failed parity checks.")
    if report["unselected_studies"]:
        report["review_requests"].append("Selected cohorts only. Supply and run all four inputs for a full project candidate.")
    if overlap["status"] == "unscorable":
        report["review_requests"].append("Cross-cohort correlation is undefined for at least one array.")
    if overlap["status"] == "review":
        report["review_requests"].append("Review the cross-cohort pair above the protocol correlation threshold.")
    report["status"] = "REVIEW" if report["review_requests"] else "READY_FOR_AUDIT"
    keep.to_csv(out / "samples.csv", index=False)
    all_rows.to_csv(out / "samples_all_with_exclusions.csv", index=False)
    matrix.to_parquet(out / "expression.parquet")
    mapping_table.to_csv(out / "label_mapping_report.csv", index=False)
    report.update(
        checks=checks, overlap=overlap, samples=len(keep), probes=len(matrix.columns), starting_arrays=len(all_rows),
        exclusion_counts=all_rows.loc[~all_rows["include"], "exclusion_reason"].value_counts().to_dict(),
        combined_statistics={
            "samples": len(keep), "probes": len(matrix.columns), "expression_missing_cells": 0,
            "unresolved_labels": int(keep["pCR"].isna().sum()),
            "labels": {str(code): int(n) for code, n in keep["pCR"].value_counts().items()},
            "excluded": len(all_rows) - len(keep),
            "exclusions": all_rows.loc[~all_rows["include"], "exclusion_reason"].value_counts().to_dict(),
            "repeated_patient_arrays": int(all_rows["exclusion_reason"].eq(REPEATED_PATIENT).sum()),
            "gsm_alignment": checks["gsm_order_matches"],
        },
        clinical_feature_columns=["ER", "PR", "HER2"],
        transformations=[
            "Review mappings per cohort; use the project's frozen probe list.",
            "Exclude missing pCR, then arrays below robust z=-4, then repeated patient arrays in metadata order.",
            "Apply an independent inverse-normal rank transform to each array; no learned cross-sample normalization.",
        ],
        files={name: {"sha256": digest(out / name)} for name in (
            "samples.csv", "samples_all_with_exclusions.csv", "expression.parquet", "label_mapping_report.csv"
        )},
    )
