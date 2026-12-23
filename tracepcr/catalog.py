"""Reviewed study profiles and evidence lookups."""

import hashlib
import json
from pathlib import Path

from .geo import IntakeError


PROFILE_DIR = Path(__file__).with_name("profiles")


def unique_keys(pairs):
    result = dict(pairs)
    if len(result) != len(pairs):
        raise IntakeError("Duplicate key in reviewed profile. Resolve conflicting definitions.")
    return result


def profile(study_id):
    path = PROFILE_DIR / f"{study_id}.json"
    if not path.is_file():
        return {}
    content = path.read_bytes()
    try:
        data = json.loads(content, object_pairs_hook=unique_keys)
        validate_profile(data, study_id)
    except (KeyError, TypeError, AttributeError, json.JSONDecodeError) as exc:
        raise IntakeError(f"Malformed profile for {study_id}. Check rules and evidence.") from exc
    return {**data, "sha256": hashlib.sha256(content).hexdigest()}


def validate_profile(data, study_id):
    for key in ("excluded", "raw_only", "rules", "sources"):
        if not isinstance(data.get(key, {}), dict):
            raise IntakeError(f"Invalid {key} in {study_id}. Expected an object.")
    for item in data.get("raw_only", {}).values():
        if not isinstance(item.get("column"), str) or not item["column"].strip():
            raise IntakeError("Raw field requires a column name.")
    used = set(data.get("excluded", {})) | set(data.get("raw_only", {}))
    if set(data.get("excluded", {})) & set(data.get("raw_only", {})):
        raise IntakeError("Conflicting raw and excluded fields.")
    for target, rule in data["rules"].items():
        aliases = rule["aliases"]
        values = rule["values"]
        if (
            rule["transform"] != "lookup"
            or rule["role"] not in {"outcome", "baseline_candidate"}
            or not aliases
            or not target.strip() or not isinstance(aliases, list)
            or any(not alias or alias != alias.strip().casefold() for alias in aliases)
            or len(set(aliases)) != len(aliases) or used.intersection(aliases)
            or not isinstance(values, dict) or not values
            or any(not code or code != code.strip().casefold() for code in values)
            or any(not isinstance(value, str) or not value for value in values.values())
            or not isinstance(rule["evidence"], list) or not rule["evidence"]
            or not set(rule["evidence"]) <= data["sources"].keys()
        ):
            raise IntakeError(f"Invalid reviewed rule for {target} in {study_id}. Validate the mapping profile.")
        if target == "pcr_binary" and (rule["role"] != "outcome" or set(values.values()) != {"0", "1"}):
            raise IntakeError(f"Invalid binary pCR endpoint in the {study_id} profile. Review its outcome rules.")
        used.update(aliases)


def authorized_rules(platforms, study_profile):
    return study_profile.get("rules", {}) if platforms and all(platforms) and platforms == study_profile.get("platforms") else {}


def default_mapping(fields, rules):
    mapping = {}
    for target, rule in rules.items():
        matches = sorted(set(fields).intersection(rule["aliases"]))
        if len(matches) == 1:
            mapping[target] = matches[0]
    return mapping


def field_evidence(field, code, platforms, study_profile):
    """Return reviewed evidence for an exact field and optional normalized code."""
    for target, rule in authorized_rules(platforms, study_profile).items():
        if field not in rule["aliases"]:
            continue
        normalized = code.strip().casefold() if code is not None else None
        value = rule["values"].get(normalized)
        return {
            "status": "reviewed" if code is None or value is not None else "code_unreviewed",
            "target": target,
            "rule": rule,
            "mapped_value": value,
            "references": {key: study_profile["sources"][key] for key in rule["evidence"]},
        }
    return {
        "status": "field_unreviewed",
        "review": f"Supply the submitter's field definition and codebook for {field} on this platform.",
    }
