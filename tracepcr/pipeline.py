"""Evidence-backed mapping, quality checks and audit handoff."""

import csv
import gzip
from functools import lru_cache
from copy import deepcopy
import hashlib
import json
import math
import os
import shutil
import zlib
from collections import Counter, defaultdict
from io import TextIOWrapper
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.error import HTTPError
from urllib.request import urlopen

from .catalog import authorized_rules, default_mapping, profile
from .geo import IntakeError, open_source, validate_ids


IDENTIFIERS = ["sample_id", "study_id"]
MISSING_EXPRESSION = {"", "na", "null", "nan"}
INPUT_ERRORS = (ValueError, csv.Error, EOFError, gzip.BadGzipFile, zlib.error)


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


@lru_cache(maxsize=4)
def _inspect_bundled(path, input_hash, profile_hash):
    """Cache only the four public inputs. Never retain uploads across sessions."""
    probes, gsms = set(), set()
    facts = inspect(path, probe_ids=probes, gsm_ids=gsms)
    if digest(path) != input_hash or facts["reviewed_profile_sha256"] != profile_hash:
        raise IntakeError("Study changed during inspection. Inspect the file again.")
    return facts, probes, gsms


def inspect_bound(path, *, probe_ids=None, gsm_ids=None):
    path = path.resolve()
    study = path.name.split("_")[0]
    public = Path(__file__).resolve().parent.parent / "data"
    if (path.parent == public and path.name == f"{study}_series_matrix.txt.gz"
            and study in {"GSE41998", "GSE20194", "GSE20271", "GSE32646"}):
        facts, probes, gsms = _inspect_bundled(path, digest(path), profile(study).get("sha256"))
        if probe_ids is not None:
            probe_ids.update(probes)
        if gsm_ids is not None:
            gsm_ids.update(gsms)
        return deepcopy(facts)
    return inspect(path, probe_ids=probe_ids, gsm_ids=gsm_ids)


def inspect(path, *, probe_ids=None, gsm_ids=None):
    """Intake metadata and aggregate codes. Avoid specimen or sample IDs in model context."""
    with open_source(path) as matrix:
        study_profile = profile(matrix.study_id)
        rules = authorized_rules(matrix.platforms, study_profile)
        if not rules:
            study_profile = {"sha256": study_profile.get("sha256")}
        fields = {key: len(values) for key, values in sorted(matrix.characteristics.items())}
        approved = default_mapping(fields, rules)
        record_probe = None if probe_ids is None else lambda row: probe_ids.add(row[0])
        features, missing = inspect_expression(matrix, record_probe)
        if gsm_ids is not None:
            gsm_ids.update(matrix.sample_ids)
        counts = {}
        outcome_codes = []
        unresolved_fields = []
        unresolved_outcome = None
        for target, field in approved.items():
            values = matrix.characteristics[field]
            allowed_codes = rules[target]["values"]
            known = Counter()
            for raw in values.values():
                token = raw.strip().casefold()
                code = raw if token in allowed_codes or token in {"0", "", "unknown"} else "<other code>"
                known[code] += 1
            counts[field] = dict(known, field_absent=len(matrix.metadata_ids) - len(values))
            if target == "pcr_binary":
                outcome_codes = sorted({v for v in values.values() if v.strip() and v.strip().casefold() not in allowed_codes and len(v) <= 32})
                unresolved_outcome = len(matrix.metadata_ids) - sum(
                    raw.strip().casefold() in allowed_codes for raw in values.values()
                )
            if len(values) != len(matrix.metadata_ids) or any(
                raw.strip().casefold() not in allowed_codes for raw in values.values()
            ):
                unresolved_fields.append(field)
        from .discovery import assess
        return {
            **({"discovery": assess(matrix)} if not rules else {}),
            "status": "INSPECTED", "format": matrix.format, "compression": matrix.compression,
            "study_id": matrix.study_id,
            "platforms": matrix.platforms, "sample_count": len(matrix.sample_ids),
            "expression": {"feature_count": features, "missing_cells": missing},
            "reviewed_profile_sha256": study_profile.get("sha256"),
            "field_present_counts": fields, "reviewed_alias_matches": approved,
            "outcome_codes": outcome_codes[:12], "code_counts": counts, "description": matrix.series,
            "unresolved_outcome_samples": unresolved_outcome,
            "fields_with_unresolved_codes": unresolved_fields,
            "source_processing": matrix.processing,
            "documented_sample_count": study_profile.get("documented_sample_count"),
            "unmapped_fields": sorted(set(fields) - set(approved.values()) - excluded_fields(study_profile)),
        }


def excluded_fields(study_profile):
    return set(study_profile.get("excluded", {})) | set(study_profile.get("raw_only", {}))


def download(study_id, path):
    url = profile(study_id).get("download_url")
    if not url:
        raise IntakeError(f"No official Series Matrix URL registered for {study_id}.")
    reused = path.exists()
    source = {"series_matrix": url}
    if reused:
        validate_download(path, study_id)
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as temp:
            staged = Path(temp) / path.name
            try:
                with urlopen(url, timeout=60) as response, staged.open("wb") as handle:
                    shutil.copyfileobj(response, handle)
            except HTTPError as exc:
                if study_id != "GSE20271" or exc.code not in {403, 404}:
                    raise
                from .geo_soft import fetch_soft_matrix
                source = fetch_soft_matrix(staged)
            validate_download(staged, study_id)
            # Exclusive publication. A concurrent download cannot replace an existing input.
            os.link(staged, path)
    return {"path": str(path), "official_url": url, "source": source if not reused else None, "sha256": digest(path), "reused": reused}


def validate_download(path, study_id):
    with open_source(path) as matrix:
        if matrix.study_id != study_id:
            raise IntakeError(f"The input accession does not match {study_id}. Choose the correct matrix path.")
        inspect_expression(matrix)


_OMITTED = object()


def select_mapping(approved, proposal):
    if proposal is _OMITTED:
        return approved, {}
    if not isinstance(proposal, dict) or any(not isinstance(key, str) for key in proposal):
        return {}, {"invalid_proposal": "Expected an object with string targets."}
    verified, rejected = {}, {}
    for target, field in proposal.items():
        if target and isinstance(field, str) and field and target in approved and approved[target] == field:
            verified[target] = field
        else:
            rejected[target] = field if isinstance(field, str) or field is None else "<invalid source type>"
    return verified, rejected


def mapping_columns(target):
    stem = "pcr" if target == "pcr_binary" else target.removesuffix("_status")
    return [f"{stem}_raw", target, f"{stem}_mapping_status"]


def export_samples(path, matrix, mapping, raw_fields, rules, raw_only):
    unresolved = []
    outcome_counts = Counter()
    columns = IDENTIFIERS.copy()
    for target in rules:
        columns.extend(mapping_columns(target))
    columns.extend(item["column"] for item in raw_only.values())
    if len(set(columns)) != len(columns):
        raise IntakeError("Duplicate output columns in the reviewed study profile. Correct its target names.")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, delimiter="\t", fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for gsm in matrix.sample_ids:
            row = {"sample_id": gsm, "study_id": matrix.study_id}
            for target, rule in rules.items():
                source_field = raw_fields.get(target)
                raw = matrix.characteristics.get(source_field, {}).get(gsm)
                token = raw.strip().casefold() if raw is not None else ""
                mapped = None
                if raw is None:
                    status = "review_field_absent"
                elif not token:
                    status = "review_blank"
                elif token not in rule["values"]:
                    status = "review_unrecognized_code"
                elif target not in mapping:
                    status = "review_unmapped_field"
                else:
                    status = "mapped"
                    mapped = rule["values"][token]
                row.update(zip(mapping_columns(target), (raw, mapped, status), strict=True))
                if status != "mapped":
                    unresolved.append({
                        "sample_id": gsm, "field": target, "source_field": source_field,
                        "raw": raw, "reason": status,
                    })
                if target == "pcr_binary":
                    outcome_counts["<field absent>" if raw is None else raw] += 1
            for field, item in raw_only.items():
                row[item["column"]] = matrix.characteristics.get(field, {}).get(gsm)
            writer.writerow(row)
    return unresolved, dict(outcome_counts)


def inspect_expression(matrix, write_row=None):
    seen = set()
    missing = 0
    for row in matrix.expression_rows:
        if len(row) != len(matrix.sample_ids) + 1 or not row[0].strip() or row[0] in seen:
            raise IntakeError("Invalid expression row width or empty/duplicate probe ID. Supply a corrected expression table.")
        seen.add(row[0])
        for value in row[1:]:
            if value.strip().casefold() in MISSING_EXPRESSION:
                missing += 1
                continue
            try:
                numeric = float(value)
            except ValueError as exc:
                raise IntakeError(f"Nonnumeric expression value for feature {row[0]}. Check the source table.") from exc
            if not math.isfinite(numeric):
                raise IntakeError(f"Nonfinite expression value for feature {row[0]}. Check the source table.")
        if write_row is not None:
            write_row(row)
    if not seen:
        raise IntakeError("Series Matrix has no expression rows.")
    return len(seen), missing


def export_expression(path, matrix):
    with gzip.GzipFile(str(path), "wb", compresslevel=1, mtime=0) as raw:
        with TextIOWrapper(raw, encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle, delimiter="\t", lineterminator="\n")
            writer.writerow(["feature_id", *matrix.sample_ids])
            return inspect_expression(matrix, writer.writerow)


def verify_alignment(folder, matrix):
    with (folder / "samples.tsv").open(encoding="utf-8", newline="") as handle:
        metadata_ids = [row["sample_id"] for row in csv.DictReader(handle, delimiter="\t")]
    with gzip.open(folder / "expression.tsv.gz", "rt", encoding="utf-8", newline="") as handle:
        header = next(csv.reader(handle, delimiter="\t"))
    expression_ids = header[1:]
    validate_ids(metadata_ids, "exported sample table")
    validate_ids(expression_ids, "exported expression header")
    if set(metadata_ids) != set(matrix.metadata_ids) or set(expression_ids) != set(matrix.sample_ids):
        raise IntakeError("Exported GSM sets differ from the source. Re-run intake and inspect the join.")
    if metadata_ids != expression_ids or expression_ids != matrix.sample_ids:
        raise IntakeError("Exported GSM order differs from the source expression order. Re-run intake.")


def write_audit(folder, report, name="audit.json"):
    (folder / name).write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def harmonize(path, out, *, proposal=_OMITTED, agent_record=None, expected_sha=None, expected_profile=None):
    if out.exists():
        raise IntakeError(f"Output already exists: {out}. Choose a new directory.")
    out.parent.mkdir(parents=True, exist_ok=True)
    initial_sha = digest(path)
    report = {
        "schema_version": "2.0", "producer": "TRACE-pCR Intake",
        "input": {"file": path.name, "sha256": initial_sha},
        "model_execution_authorized": False,
        "agent": agent_record,
    }
    with TemporaryDirectory(dir=out.parent) as temp:
        folder = Path(temp) / "result"
        folder.mkdir()
        try:
            if expected_sha is not None and initial_sha != expected_sha:
                raise IntakeError("Input changed since agent inspection. Re-run on a stable copy.")
            if agent_record and agent_record.get("stop_reason") == "source_blocked":
                raise IntakeError(agent_record["tool_log"][0]["result"].get("review") or "MCP inspection blocked.")
            build_outputs(path, folder, report, proposal, expected_profile)
            if digest(path) != initial_sha:
                raise IntakeError("Input changed during harmonization. Re-run on a stable copy.")
        except INPUT_ERRORS as exc:
            for artifact in folder.iterdir():
                artifact.unlink()
            report = {
                "schema_version": "2.0", "producer": "TRACE-pCR Intake",
                "input": {"file": path.name, "sha256": initial_sha},
                "status": "BLOCK", "model_execution_authorized": False,
                "agent": agent_record, "checks": {"exports_verified": False},
                "review_requests": [
                    str(exc) if isinstance(exc, IntakeError)
                    else f"{exc}. Check file encoding and integrity or obtain a fresh copy of the input."
                ],
            }

        checks = report["checks"]
        report["decision_summary"] = {
            "observed": {key: checks.get(key) for key in ("sample_count", "feature_count")},
            "applied": {
                target: {"source_field": rule["source_field"], "evidence_ids": rule["evidence"]}
                for target, rule in report.get("applied_mappings", {}).items()
            },
            "validation": {
                "exports_verified": checks["exports_verified"],
                "rejected_proposals": report.get("rejected_proposals", {}),
            },
            "handoff": report["status"],
            "unresolved_outcome_samples": sum(
                item["field"] == "pcr_binary" for item in report.get("unresolved_values", [])
            ) if "pcr_binary" in report.get("raw_columns_from", {}) else None,
            "open_questions": report["review_requests"],
        }
        from .handoff import IntakeManifest
        IntakeManifest.publish(folder, report)
        write_audit(folder, report)
        # Windows directory rename publishes the complete run without replacing an existing destination.
        if out.exists():
            raise IntakeError(f"Output already exists: {out}. Choose a new directory.")
        folder.rename(out)
    return report


def build_outputs(path, folder, report, proposal, expected_profile):
    with open_source(path) as matrix:
        study_profile = profile(matrix.study_id)
        if expected_profile is not None and study_profile.get("sha256") != expected_profile:
            raise IntakeError("The reviewed profile changed during the agent run. Re-run with a stable profile.")
        rules = authorized_rules(matrix.platforms, study_profile)
        if not rules:
            study_profile = {"sha256": study_profile.get("sha256")}
        raw_fields = default_mapping(matrix.characteristics, rules)
        mapping, rejected = select_mapping(raw_fields, proposal)
        raw_only = study_profile.get("raw_only", {}) if rules else {}
        unresolved, counts = export_samples(folder / "samples.tsv", matrix, mapping, raw_fields, rules, raw_only)
        features, missing = export_expression(folder / "expression.tsv.gz", matrix)
        verify_alignment(folder, matrix)
        sample_count = len(matrix.sample_ids)
        processing = matrix.processing
        sources = study_profile.get("sources", {})
        review = []
        if not rules:
            review.append(f"Which field in {matrix.study_id} is the outcome, how is it defined, and what do its codes mean on {matrix.platforms}? Supply a reviewed study/platform profile.")
        elif "pcr_binary" in rules and "pcr_binary" not in mapping:
            aliases = ", ".join(rules["pcr_binary"]["aliases"])
            review.append(f"Can the study dictionary confirm a single pCR source field ({aliases}) and should it be included in the handoff?")
        if rejected:
            review.append("Verify the proposed field mappings against study metadata.")
        unexpected = sorted(set(matrix.characteristics) - set(raw_fields.values()) - excluded_fields(study_profile))
        if unexpected:
            # Keep unreviewed values separate from model-ready columns.
            with (folder / "unmapped.jsonl").open("w", encoding="utf-8") as stream:
                for field in unexpected:
                    for gsm, raw in matrix.characteristics[field].items():
                        stream.write(json.dumps(dict(sample_id=gsm, field=field, raw=raw)) + "\n")
            report["local_review"] = {"file": "unmapped.jsonl", "sha256": digest(folder / "unmapped.jsonl")}
            review.append(f"What are the definitions and collection time points for these unmapped fields: {', '.join(unexpected)}?")
        if missing:
            review.append("Review source expression missing tokens. Their original values are retained.")
        questions = review_values(unresolved)
        review.extend(item["question"] for item in questions)
        documented_count = study_profile.get("documented_sample_count")
        if documented_count and documented_count != sample_count:
            review.append(
                f"Which GSM accessions belong to the documented {documented_count}-sample cohort in the "
                f"{sample_count}-sample matrix, and does the same endpoint definition apply to the other samples?"
            )
        agent_record = report["agent"] or {}
        review.extend(item["question"] for item in agent_record.get("evidence_requests", []))
        review.extend(agent_record.get("run_issues", []))
        report["input"].update(
            format=matrix.format, compression=matrix.compression,
            geo_series_last_update=matrix.series.get("last_update_date", []),
            geo_series_matrix_reference=study_profile.get("download_url"),
        )
        if matrix.series.get("source"):
            report["input"]["upstream_sources"] = matrix.series["source"]
        report.update(
            status="REVIEW" if review else "READY_FOR_AUDIT",
            study_id=matrix.study_id, platforms=matrix.platforms,
            study_description=matrix.series, endpoint_definition=study_profile.get("endpoint") if rules else None,
            source_processing=processing, profile_version=study_profile.get("version"),
            profile_sha256=study_profile.get("sha256"), documented_sample_count=documented_count,
            source_fields={field: {"present_samples": len(values)} for field, values in sorted(matrix.characteristics.items())},
            evidence=sources,
            applied_mappings={target: {"source_field": field, **rules[target]} for target, field in mapping.items()},
            rejected_proposals=rejected,
            intentionally_excluded=study_profile.get("excluded", {}),
            raw_only_fields=raw_only,
            baseline_predictor_candidates=[target for target in mapping if rules[target]["role"] == "baseline_candidate"],
            raw_columns_from=raw_fields,
            unmapped_fields=unexpected, unresolved_values=unresolved,
            review_questions=questions, review_requests=list(dict.fromkeys(review)),
            pcr_raw_counts=counts,
            checks={
                "sample_count": sample_count, "feature_count": features,
                "sample_ids_same_order_in_outputs": True,
                "sample_id_sets_match_source_and_outputs": True,
                "exports_verified": True,
                "input_metadata_reordered_by_gsm": matrix.metadata_ids != matrix.sample_ids,
                "unique_sample_ids": True, "unique_feature_ids": True,
                "expression_missing_cells": missing,
            },
            transformations=[
                {"action": "Join sample characteristics to expression columns by GSM accession", "source": "input: !Sample_geo_accession and ID_REF header"},
                {"action": "Extract characteristic tokens and preserve their original case and code", "source": "input: !Sample_characteristics_ch*"},
                {"action": "Trim and case-fold for evidence-backed lookups only", "source": "applied_mappings"},
                {"action": "Copy probe identifiers and expression values in original order into a gzip TSV", "source": "input: Series Matrix expression table"},
            ],
            deferred_until_after_split=["scaling", "learned imputation", "learned batch correction", "learned feature selection"],
            deferred_fit_scope="Fit on the training split only. Apply the fitted parameters to held-out data.",
            files={name: {"sha256": digest(folder / name)} for name in ("samples.tsv", "expression.tsv.gz")},
        )


def review_values(unresolved):
    groups = defaultdict(list)
    for item in unresolved:
        key = (item["field"], item["source_field"], item["raw"], item["reason"])
        groups[key].append(item["sample_id"])
    requests = []
    for (target, source, raw, reason), ids in groups.items():
        field = source or target
        if reason == "review_field_absent":
            question = f"Can the submitter supply {field} for these {len(ids)} GSMs with no field, or confirm why it is absent?"
        elif reason == "review_blank":
            question = f"Does a blank {field} mean unavailable, and are verified values available for these {len(ids)} GSMs?"
        elif reason == "review_unrecognized_code":
            question = f"What does {raw!r} mean for {field} in the submitter's codebook for these {len(ids)} GSMs?"
        else:
            question = f"Can the reviewed link from {field} to {target} be included in a verified mapping proposal?"
        requests.append({"field": target, "source_field": source, "code": raw, "reason": reason, "sample_ids": ids, "question": question})
    return requests
